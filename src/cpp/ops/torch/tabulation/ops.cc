// SPDX-License-Identifier: LGPL-3.0-or-later
#include <ATen/ATen.h>
#include <torch/csrc/autograd/custom_function.h>
#include <torch/library.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <utility>

#include "tabulate.h"
#include "tabulation/spline.h"

#if defined(DEEPMD_TORCH_HAS_CUDA) || defined(DEEPMD_TORCH_HAS_ROCM)
#define DEEPMD_TABULATE_GPU
#include <ATen/DeviceAccelerator.h>
#include <c10/core/DeviceGuard.h>

#include <optional>

#include "tabulation/gpu/shared/tabulate_gpu.cuh"
#endif

namespace {

using at::Tensor;
using at::TensorList;
using torch::autograd::AutogradContext;
using torch::autograd::Function;
using torch::autograd::variable_list;

enum class Kernel { Radial, Angular, SeASorted, SeAUnsorted, SeT };
enum class Pass { Forward, Grad, GradGrad };

// The first two operands are the coefficients and the host interpolation
// bounds. The remaining operands follow the native kernel's argument order.
// Pointwise operators retain each scalar. Fused operators reduce over
// neighbors (SE-A) or neighbor pairs (SE-T) within each center.
struct Tabulation {
  Kernel kernel;
  const Tensor& table;
  const Tensor& info;
  TensorList features;
  int64_t width;

  Tabulation(Kernel kernel, TensorList inputs, int64_t width)
      : kernel(kernel),
        table(inputs[0]),
        info(inputs[1]),
        features(inputs.slice(2)),
        width(width) {}

  void save(AutogradContext* ctx) const {
    variable_list saved;
    saved.reserve(features.size() + 2);
    saved.push_back(table);
    saved.push_back(info);
    saved.insert(saved.end(), features.begin(), features.end());
    ctx->save_for_backward(std::move(saved));
    ctx->saved_data["kernel"] = static_cast<int64_t>(kernel);
    ctx->saved_data["width"] = width;
    ctx->saved_data["rows"] = table.size(0);
  }

  static variable_list saved_operands(AutogradContext* ctx) {
    auto saved = ctx->get_saved_variables();
    const auto& coefficients = saved[0];
    const auto rows = ctx->saved_data.at("rows").toInt();
    // Grid bounds address the original intervals. A shorter coefficient
    // tensor could otherwise expose memory outside its storage.
    TORCH_CHECK(coefficients.dim() == 2 && coefficients.size(0) == rows,
                "Expected ", rows, " table rows, got shape ",
                coefficients.sizes());
    return saved;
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

  void check_table() const {
    TORCH_CHECK_VALUE(table.dim() == 2, "Expected a 2-D table, got shape ",
                      table.sizes());
    TORCH_CHECK(table.is_contiguous(), "table must be contiguous");
#ifdef DEEPMD_TABULATE_GPU
    TORCH_CHECK(table.is_cpu() || table.is_cuda(),
                "Tabulation requires a CPU or GPU table, got ", table.device());
    if (table.is_cuda()) {
      // The angular point kernel loops over columns in fixed-size blocks.
      if (kernel == Kernel::Angular) {
        TORCH_CHECK(width > 0,
                    "last_layer_size must be positive for GPU tabulation, "
                    "but got ",
                    width);
      } else {
        TORCH_CHECK(width > 0 && width <= 1024,
                    "last_layer_size must be between 1 and 1024 for GPU "
                    "tabulation, but got ",
                    width);
      }
    }
#else
    TORCH_CHECK(table.is_cpu(), "Tabulation requires a CPU table, got ",
                table.device());
#endif
    TORCH_CHECK(table.size(1) % 6 == 0 && table.size(1) / 6 == width,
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
    const bool angular = kernel == Kernel::Angular || kernel == Kernel::SeT;
    AT_DISPATCH_FLOATING_TYPES(table.scalar_type(), "tabulate_fusion", [&] {
      const auto* bounds = info.data_ptr<scalar_t>();
      auto check_layout = [&](const auto& layout) {
        const int64_t required = layout.required_rows();
        TORCH_CHECK(table.size(0) >= required, "table must contain at least ",
                    required, " rows for table_info in ", table.scalar_type(),
                    ", got ", table.size(0));
      };
      if (angular) {
        check_layout(
            deepmd::spline::Layout<deepmd::spline::Grid::Angular,
                                   scalar_t>::from_info(bounds, width));
      } else {
        check_layout(
            deepmd::spline::Layout<deepmd::spline::Grid::Radial,
                                   scalar_t>::from_info(bounds, width));
      }
    });
  }

  static void check_extents(const Tensor& tensor) {
    for (int64_t extent : tensor.sizes()) {
      TORCH_CHECK(extent <= std::numeric_limits<int>::max(),
                  "Tabulation dimensions must fit 32-bit integers, got ",
                  tensor.sizes());
    }
  }

  // A saved tensor hook can change the device or layout between passes.
  // Check the operands before allocating outputs and borrowing raw pointers.
  at::DimVector descriptor_shape() const {
    check_table();
    const auto& x = features[0];
    if (kernel == Kernel::Radial || kernel == Kernel::Angular) {
      check_storage(x, "points");
      TORCH_CHECK_VALUE(x.dim() == 1, "Expected 1-D points, got shape ",
                        x.sizes());
      check_extents(x);
      return {x.size(0), width};
    }
    check_storage(x, "em_x");
    TORCH_CHECK_VALUE(x.dim() == 2, "Expected a 2-D em_x, got shape ",
                      x.sizes());
    const auto& em = features[1];
    check_storage(em, "em");
    TORCH_CHECK_VALUE(em.dim() == 3, "Expected a 3-D em, got shape ",
                      em.sizes());
    check_extents(em);
    if (kernel == Kernel::SeASorted || kernel == Kernel::SeAUnsorted) {
      deepmd::detail::check_se_a_basis_dimension(em.size(2));
      TORCH_CHECK(x.numel() == em.size(0) * em.size(1),
                  "SE-A requires one em_x value per neighbor");
      if (features.size() == 3) {
        const auto& two_embed = features[2];
        check_storage(two_embed, "two_embed");
        TORCH_CHECK(
            two_embed.dim() == 2 &&
                (width == 0 ? two_embed.numel() == 0
                            : two_embed.numel() % width == 0 &&
                                  two_embed.numel() / width == x.numel()),
            "two_embed must contain one value per neighbor and column");
      }
      return {em.size(0), em.size(2), width};
    }

    TORCH_CHECK(x.numel() == em.numel(),
                "SE-T requires one em_x value per neighbor pair");
    return {em.size(0), width};
  }

  void run(Pass pass, const Tensor& descriptor, TensorList gradients) const;
};

// For y = f(x), the three kernels compute y, J^T dy and J v. The last
// operation differentiates J^T dy with respect to dy only. The descriptor
// buffer holds y, dy or J v and the feature buffers hold J^T dy or v.
template <typename T>
struct Launch {
  const Tabulation& op;
  const T* table;
  const T* info;
  const T* x;
  T* y;
  T* dx;
  T* dem;
  T* dtwo;
#ifdef DEEPMD_TABULATE_GPU
  std::optional<c10::DeviceGuard> guard;
  deepmd::GpuStream stream{};
#endif

  Launch(const Tabulation& op, const Tensor& descriptor, TensorList gradients)
      : op(op),
        table(op.table.data_ptr<T>()),
        info(op.info.data_ptr<T>()),
        x(op.features[0].data_ptr<T>()),
        y(descriptor.data_ptr<T>()),
        dx(gradients.empty() ? nullptr : gradients[0].data_ptr<T>()),
        dem(gradients.size() < 2 ? nullptr : gradients[1].data_ptr<T>()),
        dtwo(gradients.size() < 3 ? nullptr : gradients[2].data_ptr<T>()) {
#ifdef DEEPMD_TABULATE_GPU
    if (op.table.is_cuda()) {
      guard.emplace(op.table.device());
      const auto current =
          at::accelerator::getCurrentStream(guard->current_device().index());
      stream = static_cast<deepmd::GpuStream>(current.native_handle());
    }
#endif
  }

  void points(Pass pass) const {
    const int count = op.features[0].size(0);
    const int width = op.width;
    // The SDK accepts grouped data. Each point is independent, and the
    // angular point kernels never read a pair weight.
    if (op.kernel == Kernel::Angular) {
#ifdef DEEPMD_TABULATE_GPU
      if (guard) {
        const deepmd::detail::TabulateSeTGpu<T> gpu{
            stream, table, info, x, nullptr, count, 1, 1, width};
        if (pass == Pass::Forward) {
          return gpu.forward_tebd(y);
        }
        if (pass == Pass::Grad) {
          return gpu.grad_tebd(dx, y);
        }
        return gpu.grad_grad_tebd(y, dx);
      }
#endif
      if (pass == Pass::Forward) {
        return deepmd::tabulate_fusion_se_t_tebd_cpu<T>(
            y, table, info, x, nullptr, count, 1, 1, width);
      }
      if (pass == Pass::Grad) {
        return deepmd::tabulate_fusion_se_t_tebd_grad_cpu<T>(
            dx, table, info, x, nullptr, y, count, 1, 1, width);
      }
      return deepmd::tabulate_fusion_se_t_tebd_grad_grad_cpu<T>(
          y, table, info, x, nullptr, dx, count, 1, 1, width);
    }
#ifdef DEEPMD_TABULATE_GPU
    if (guard) {
      const deepmd::detail::TabulateSeRGpu<T> gpu{stream, table, info, x,
                                                  count,  1,     width};
      if (pass == Pass::Forward) {
        return gpu.forward(y);
      }
      if (pass == Pass::Grad) {
        return gpu.grad(dx, y);
      }
      return gpu.grad_grad(y, dx);
    }
#endif
    if (pass == Pass::Forward) {
      return deepmd::tabulate_fusion_se_r_cpu(y, table, info, x, count, 1,
                                              width);
    }
    if (pass == Pass::Grad) {
      return deepmd::tabulate_fusion_se_r_grad_cpu(dx, table, info, x, y, count,
                                                   1, width);
    }
    deepmd::tabulate_fusion_se_r_grad_grad_cpu(y, table, info, x, dx, count, 1,
                                               width);
  }

  void moment(Pass pass) const {
    const bool is_sorted = op.kernel == Kernel::SeASorted;
    const auto& basis = op.features[1];
    const T* em = basis.template data_ptr<T>();
    const T* two = op.features.size() == 3
                       ? op.features[2].template data_ptr<T>()
                       : nullptr;
    const int nloc = basis.size(0);
    const int nnei = basis.size(1);
    const int components = basis.size(2);
    const int width = op.width;
#ifdef DEEPMD_TABULATE_GPU
    if (guard) {
      const deepmd::detail::TabulateSeAGpu<T> gpu{
          stream, table, info,  x,         em,        two,
          nloc,   nnei,  width, is_sorted, components};
      if (pass == Pass::Forward) {
        return gpu.forward(y);
      }
      if (pass == Pass::Grad) {
        return gpu.grad(dx, dem, dtwo, y);
      }
      return gpu.grad_grad(y, dx, dem, dtwo);
    }
#endif
    if (pass == Pass::Forward) {
      return deepmd::tabulate_fusion_se_a_cpu(
          y, table, info, x, em, two, nloc, nnei, width, is_sorted, components);
    }
    if (pass == Pass::Grad) {
      return deepmd::tabulate_fusion_se_a_grad_cpu(
          dx, dem, dtwo, table, info, x, em, two, y, nloc, nnei, width,
          is_sorted, components);
    }
    deepmd::tabulate_fusion_se_a_grad_grad_cpu(y, table, info, x, em, two, dx,
                                               dem, dtwo, nloc, nnei, width,
                                               is_sorted, components);
  }

  void angular(Pass pass) const {
    const auto& pairs = op.features[1];
    const T* em = pairs.template data_ptr<T>();
    const int nloc = pairs.size(0);
    const int ni = pairs.size(1);
    const int nj = pairs.size(2);
    const int width = op.width;
#ifdef DEEPMD_TABULATE_GPU
    if (guard) {
      const deepmd::detail::TabulateSeTGpu<T> gpu{stream, table, info, x,    em,
                                                  nloc,   ni,    nj,   width};
      if (pass == Pass::Forward) {
        return gpu.forward(y);
      }
      if (pass == Pass::Grad) {
        return gpu.grad(dx, dem, y);
      }
      return gpu.grad_grad(y, dx, dem);
    }
#endif
    if (pass == Pass::Forward) {
      return deepmd::tabulate_fusion_se_t_cpu(y, table, info, x, em, nloc, ni,
                                              nj, width);
    }
    if (pass == Pass::Grad) {
      return deepmd::tabulate_fusion_se_t_grad_cpu(dx, dem, table, info, x, em,
                                                   y, nloc, ni, nj, width);
    }
    deepmd::tabulate_fusion_se_t_grad_grad_cpu(y, table, info, x, em, dx, dem,
                                               nloc, ni, nj, width);
  }
};

void Tabulation::run(Pass pass,
                     const Tensor& descriptor,
                     TensorList gradients) const {
  AT_DISPATCH_FLOATING_TYPES(table.scalar_type(), "tabulate_fusion", [&] {
    const Launch<scalar_t> launch(*this, descriptor, gradients);
    switch (kernel) {
      case Kernel::Radial:
      case Kernel::Angular:
        return launch.points(pass);
      case Kernel::SeASorted:
      case Kernel::SeAUnsorted:
        return launch.moment(pass);
      case Kernel::SeT:
        return launch.angular(pass);
    }
  });
}

// Both nodes retain only the operands needed for differentiation.
// TensorList lets autograd track each operand independently, including the
// optional attention weights. The table and its bounds are constants.
struct TabulateGrad : Function<TabulateGrad> {
  static variable_list forward(AutogradContext* ctx,
                               const Tensor& dy,
                               Kernel kernel,
                               int64_t width,
                               TensorList saved) {
    const Tabulation op(kernel, saved, width);
    const auto shape = op.descriptor_shape();
    op.check_storage(dy, "dy");
    TORCH_CHECK(dy.sizes() == shape, "Expected dy to have shape ", shape,
                ", got ", dy.sizes());

    variable_list gradients;
    gradients.reserve(op.features.size());
    for (const auto& feature : op.features) {
      gradients.push_back(at::empty_like(feature));
    }
    op.run(Pass::Grad, dy, gradients);
    op.save(ctx);
    return gradients;
  }

  static variable_list backward(AutogradContext* ctx,
                                variable_list directions) {
    const auto saved = Tabulation::saved_operands(ctx);
    const auto kernel =
        static_cast<Kernel>(ctx->saved_data.at("kernel").toInt());
    const Tabulation op(kernel, saved, ctx->saved_data.at("width").toInt());
    const auto shape = op.descriptor_shape();
    // Autograd materializes zeros for unused feature gradients.
    for (size_t i = 0; i < op.features.size(); ++i) {
      directions[i] = directions[i].contiguous();
      op.check_storage(directions[i], "gradient direction");
      TORCH_CHECK(directions[i].sizes() == op.features[i].sizes(),
                  "Expected gradient direction ", i, " to have shape ",
                  op.features[i].sizes(), ", got ", directions[i].sizes());
    }
    auto ddy = at::empty(shape, op.table.options());
    op.run(Pass::GradGrad, ddy, directions);

    variable_list result(3 + saved.size());
    result[0] = std::move(ddy);
    return result;
  }
};

struct Tabulate : Function<Tabulate> {
  static Tensor forward(AutogradContext* ctx,
                        TensorList inputs,
                        int64_t width,
                        Kernel kernel) {
    const Tabulation op(kernel, inputs, width);
    auto y = at::empty(op.descriptor_shape(), op.table.options());
    op.run(Pass::Forward, y, {});
    if (std::any_of(inputs.begin(), inputs.end(),
                    [](const Tensor& t) { return t.requires_grad(); })) {
      op.save(ctx);
    }
    return y;
  }

  static variable_list backward(AutogradContext* ctx, const variable_list& dy) {
    const auto saved = Tabulation::saved_operands(ctx);
    const auto kernel =
        static_cast<Kernel>(ctx->saved_data.at("kernel").toInt());
    const auto width = ctx->saved_data.at("width").toInt();
    auto gradients = TabulateGrad::apply(dy[0].contiguous(), kernel, width,
                                         TensorList(saved));
    // The first feature follows table and table_info in the input list.
    variable_list result(saved.size() + 2);
    for (size_t i = 0; i < gradients.size(); ++i) {
      result[i + 2] = std::move(gradients[i]);
    }
    return result;
  }
};

Tensor tabulate_points(const Tensor& table,
                       const Tensor& info,
                       const Tensor& points,
                       bool angular) {
  TORCH_CHECK_VALUE(table.dim() == 2, "Expected a 2-D table, got shape ",
                    table.sizes());
  return Tabulate::apply(TensorList{table, info, points}, table.size(1) / 6,
                         angular ? Kernel::Angular : Kernel::Radial);
}

// The fused operators accept a flattened 2-D coordinate array and a
// 3-D basis or pair weight. Each center yields a basis-by-width matrix
// (SE-A, with optional attention) or a single width-vector (SE-T).
variable_list tabulate_fusion_se_a(const Tensor& table,
                                   const Tensor& info,
                                   const Tensor& x,
                                   const Tensor& em,
                                   int64_t width) {
  // SE-A groups neighbors by type pair with uniform exclusions. Sorted
  // padding allows the kernel to fold the tail at the first sentinel.
  return {Tabulate::apply(TensorList{table, info, x, em}, width,
                          Kernel::SeASorted)};
}

variable_list tabulate_fusion_se_atten(const Tensor& table,
                                       const Tensor& info,
                                       const Tensor& x,
                                       const Tensor& em,
                                       const Tensor& two_embed,
                                       int64_t width,
                                       bool is_sorted) {
  const auto kernel = is_sorted ? Kernel::SeASorted : Kernel::SeAUnsorted;
  return {Tabulate::apply(TensorList{table, info, x, em, two_embed}, width,
                          kernel)};
}

variable_list tabulate_fusion_se_t(const Tensor& table,
                                   const Tensor& info,
                                   const Tensor& x,
                                   const Tensor& em,
                                   int64_t width) {
  return {Tabulate::apply(TensorList{table, info, x, em}, width, Kernel::SeT)};
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(deepmd, m) {
  // Each implementation records its own autograd function. A composite
  // registration would advertise tabulation on devices without a kernel.
  auto bind = [&](const char* name, auto kernel) {
    m.def(name, torch::dispatch(c10::kCPU, kernel));
#ifdef DEEPMD_TABULATE_GPU
    m.impl(name, torch::dispatch(c10::kCUDA, kernel));
#endif
    m.impl(name, torch::dispatch(c10::DispatchKey::Autograd,
                                 torch::CppFunction::makeFallthrough()));
  };
  bind("tabulate_fusion_se_a", tabulate_fusion_se_a);
  bind("tabulate_fusion_se_atten", tabulate_fusion_se_atten);
  bind("tabulate_fusion_se_t", tabulate_fusion_se_t);
  bind("tabulate_points", tabulate_points);
}
