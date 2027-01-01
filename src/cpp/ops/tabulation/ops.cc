// SPDX-License-Identifier: LGPL-3.0-or-later
#include <ATen/ATen.h>
#include <torch/csrc/autograd/custom_function.h>
#include <torch/library.h>

#include <utility>

#include "ops/registration/operators.h"
#include "tabulation/points.h"

#ifdef DEEPMD_TORCH_HAS_CUDA
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#endif

namespace {

using at::Tensor;
using at::TensorList;
using deepmd::spline::Grid;
using deepmd::spline::Pass;
using torch::autograd::AutogradContext;
using torch::autograd::Function;
using torch::autograd::variable_list;

// Bounds and coefficients are constants. The number of columns and rows
// are part of the original table contract even if a saved tensor hook
// substitutes a different view of its storage during backward.
struct Tabulation {
  Tensor table;
  Tensor info;
  Tensor points;
  bool angular;
  int64_t width;

  void save(AutogradContext* ctx) const {
    ctx->save_for_backward({table, info, points});
    ctx->saved_data["rows"] = table.size(0);
    ctx->saved_data["width"] = width;
    ctx->saved_data["angular"] = angular;
  }

  static Tabulation restore(AutogradContext* ctx) {
    const auto saved = ctx->get_saved_variables();
    const auto rows = ctx->saved_data.at("rows").toInt();
    TORCH_CHECK(saved[0].dim() == 2 && saved[0].size(0) == rows, "Expected ",
                rows, " table rows, got shape ", saved[0].sizes());
    return {saved[0], saved[1], saved[2],
            ctx->saved_data.at("angular").toBool(),
            ctx->saved_data.at("width").toInt()};
  }

  void check_storage(const Tensor& tensor, const char* name) const {
    TORCH_CHECK(tensor.device() == table.device(), name,
                " must be on the same device as table; table is on ",
                table.device(), " but ", name, " is on ", tensor.device());
    TORCH_CHECK(tensor.scalar_type() == table.scalar_type(), name,
                " must have the same dtype as table; table is ",
                table.scalar_type(), " but ", name, " is ",
                tensor.scalar_type(),
                " (cross-precision tabulation is not supported)");
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
  }

  void validate() const {
    TORCH_CHECK(table.is_contiguous(), "table must be contiguous");
#ifdef DEEPMD_TORCH_HAS_CUDA
    TORCH_CHECK(table.is_cpu() || table.is_cuda(),
                "Tabulation requires a CPU or CUDA table, got ",
                table.device());
    TORCH_CHECK(!table.is_cuda() || width > 0,
                "last_layer_size must be positive for CUDA tabulation, got ",
                width);
#else
    TORCH_CHECK(table.is_cpu(), "Tabulation requires a CPU table, got ",
                table.device());
#endif
    TORCH_CHECK(table.size(1) == 6 * width,
                "Each table row must contain six coefficients per output "
                "column, got ",
                table.size(1), " coefficients for width ", width);
    TORCH_CHECK(info.is_cpu(), "table_info must be on the CPU");
    TORCH_CHECK(
        info.numel() >= 5,
        "table_info must contain at least five interpolation parameters");
    TORCH_CHECK(info.is_contiguous(), "table_info must be contiguous");
    TORCH_CHECK(
        table.scalar_type() == at::kFloat || table.scalar_type() == at::kDouble,
        "Tabulation supports float32 and float64 tables, got ",
        table.scalar_type());
    TORCH_CHECK(info.scalar_type() == table.scalar_type(),
                "table_info must have the same dtype as table; table is ",
                table.scalar_type(), " but table_info is ", info.scalar_type(),
                " (cross-precision tabulation is not supported)");
    check_storage(points, "points");
    TORCH_CHECK_VALUE(points.dim() == 1, "Expected 1-D points, got shape ",
                      points.sizes());
  }

  template <Grid grid, typename T>
  Tensor evaluate(Pass pass, const Tensor& upstream) const {
    using deepmd::spline::Layout;
    using deepmd::spline::Lookup;
    const auto layout = Layout<grid, T>::from_info(info.data_ptr<T>(), width);
    const int64_t required = layout.required_rows();
    TORCH_CHECK(table.size(0) >= required, "table must contain at least ",
                required, " rows for table_info in ", table.scalar_type(),
                ", got ", table.size(0));
    const at::DimVector shape{points.numel(), width};
    const bool pullback = pass == Pass::Pullback;
    if (pass != Pass::Value) {
      check_storage(upstream, pullback ? "dy" : "gradient direction");
      const auto expected = pullback ? at::IntArrayRef(shape) : points.sizes();
      TORCH_CHECK(upstream.sizes() == expected, "Expected gradient shape ",
                  expected, ", got ", upstream.sizes());
    }
    auto output =
        pullback ? at::empty_like(points) : at::empty(shape, table.options());
    if (points.numel() == 0 || width == 0) {
      // Contracting a zero-width vector gives a zero scalar for every row.
      return pullback ? output.zero_() : output;
    }
    const Lookup<grid, T> lookup{
        layout,
        table.data_ptr<T>(),
        points.data_ptr<T>(),
        points.numel(),
        static_cast<int>(width),
        (pullback ? upstream : output).data_ptr<T>(),
        pass == Pass::Value ? nullptr
                            : (pullback ? output : upstream).data_ptr<T>()};
#ifdef DEEPMD_TORCH_HAS_CUDA
    if (table.is_cuda()) {
      const c10::cuda::CUDAGuard guard(table.device());
      evaluate_cuda(pass, lookup, c10::cuda::getCurrentCUDAStream().stream());
      return output;
    }
#endif
    evaluate_cpu(pass, lookup);
    return output;
  }

  Tensor run(Pass pass, const Tensor& upstream = {}) const {
    validate();
    return AT_DISPATCH_FLOATING_TYPES(
        table.scalar_type(), "tabulate_points", [&] {
          return angular ? evaluate<Grid::Angular, scalar_t>(pass, upstream)
                         : evaluate<Grid::Radial, scalar_t>(pass, upstream);
        });
  }
};

struct TabulateGrad : Function<TabulateGrad> {
  static Tensor forward(AutogradContext* ctx,
                        const Tensor& dy,
                        TensorList operands,
                        bool angular,
                        int64_t width) {
    const Tabulation op{operands[0], operands[1], operands[2], angular, width};
    auto dx = op.run(Pass::Pullback, dy);
    op.save(ctx);
    return dx;
  }

  static variable_list backward(AutogradContext* ctx,
                                const variable_list& directions) {
    const auto op = Tabulation::restore(ctx);
    // Only dy has a derivative here. The three operands retain their
    // autograd identities without advertising coordinate curvature.
    variable_list result(6);
    result[0] = op.run(Pass::Directional, directions[0].contiguous());
    return result;
  }
};

struct Tabulate : Function<Tabulate> {
  static Tensor forward(AutogradContext* ctx,
                        TensorList operands,
                        bool angular) {
    const auto& table = operands[0];
    const auto& info = operands[1];
    const auto& points = operands[2];
    TORCH_CHECK_VALUE(table.dim() == 2, "Expected a 2-D table, got shape ",
                      table.sizes());
    const Tabulation op{table, info, points, angular, table.size(1) / 6};
    auto values = op.run(Pass::Value);
    if (points.requires_grad() || table.requires_grad() ||
        info.requires_grad()) {
      op.save(ctx);
    }
    return values;
  }

  static variable_list backward(AutogradContext* ctx, const variable_list& dy) {
    const auto op = Tabulation::restore(ctx);
    auto dx = TabulateGrad::apply(dy[0].contiguous(),
                                  TensorList{op.table, op.info, op.points},
                                  op.angular, op.width);
    return {Tensor{}, Tensor{}, std::move(dx), Tensor{}};
  }
};

Tensor tabulate_points(const Tensor& table,
                       const Tensor& info,
                       const Tensor& points,
                       bool angular) {
  return Tabulate::apply(TensorList{table, info, points}, angular);
}

}  // namespace

void deepmd::register_tabulation(torch::Library& library) {
  // The implementation records its own autograd nodes. A composite
  // registration would make it visible on devices without a kernel.
  library.def("tabulate_points", torch::dispatch(c10::kCPU, tabulate_points));
#ifdef DEEPMD_TORCH_HAS_CUDA
  library.impl("tabulate_points", c10::kCUDA, tabulate_points);
#endif
  library.impl("tabulate_points",
               torch::dispatch(c10::DispatchKey::Autograd,
                               torch::CppFunction::makeFallthrough()));
}
