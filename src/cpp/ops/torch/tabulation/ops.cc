// SPDX-License-Identifier: LGPL-3.0-or-later
#include <ATen/ATen.h>
#include <torch/csrc/autograd/custom_function.h>
#include <torch/library.h>
#include <torch/version.h>

#include <algorithm>
#include <cstdint>
#include <utility>

#include "tabulate.h"

#if defined(DEEPMD_TORCH_HAS_CUDA) || defined(DEEPMD_TORCH_HAS_ROCM)
#include <c10/core/DeviceGuard.h>

#include "tabulation/gpu/shared/tabulate_gpu.cuh"

// PyTorch exposes the current accelerator stream through a common API
// from 2.11 onward. Earlier versions require a backend-specific accessor.
#if TORCH_VERSION_MAJOR > 2 || \
    (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 11)
#define DEEPMD_TABULATE_GPU
#include <ATen/DeviceAccelerator.h>

static deepmd::GpuStream CurrentTabulateStream(const c10::DeviceGuard& guard) {
  const auto stream =
      at::accelerator::getCurrentStream(guard.current_device().index());
  return static_cast<deepmd::GpuStream>(stream.native_handle());
}
#elif defined(DEEPMD_TORCH_HAS_CUDA)
#define DEEPMD_TABULATE_GPU
#include <c10/cuda/CUDAStream.h>

static deepmd::GpuStream CurrentTabulateStream(const c10::DeviceGuard& guard) {
  return c10::cuda::getCurrentCUDAStream(guard.current_device().index())
      .stream();
}
#elif __has_include(<c10/hip/HIPStream.h>)
#define DEEPMD_TABULATE_GPU
#include <c10/hip/HIPStream.h>

static deepmd::GpuStream CurrentTabulateStream(const c10::DeviceGuard& guard) {
  return c10::hip::getCurrentHIPStream(guard.current_device().index()).stream();
}
#endif
#endif

namespace {

using at::Tensor;
using at::TensorList;
using torch::autograd::AutogradContext;
using torch::autograd::Function;
using torch::autograd::variable_list;

enum class Kernel { SeR, SeASorted, SeAUnsorted, SeT, SeTTebd };
enum class Pass { Forward, Grad, GradGrad };

// The first two operands are the coefficients and the host interpolation
// bounds. The remaining operands follow the native kernel's argument order.
// Only SE-T-TEBD uses an operand (em) solely for the pair dimensions.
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

  Tabulation(Kernel kernel, TensorList saved)
      : Tabulation(
            kernel, saved.slice(0, saved.size() - 1), saved.back().size(-1)) {
    const auto& descriptor = saved.back();
    const auto shape = descriptor_shape();
    check_storage(descriptor, "descriptor");
    TORCH_CHECK(descriptor.sizes() == shape,
                "Expected tabulated descriptor shape ", shape, ", got ",
                descriptor.sizes());
  }

  void save(AutogradContext* ctx, const Tensor& descriptor) const {
    variable_list saved;
    saved.reserve(features.size() + 3);
    saved.push_back(table);
    saved.push_back(info);
    saved.insert(saved.end(), features.begin(), features.end());
    saved.push_back(descriptor);
    ctx->save_for_backward(std::move(saved));
    ctx->saved_data["kernel"] = static_cast<int64_t>(kernel);
  }

  TensorList differentiable_features() const {
    return kernel == Kernel::SeTTebd ? features.slice(0, 1) : features;
  }

  void check_storage(const Tensor& tensor, const char* name) const {
    TORCH_CHECK(tensor.device() == table.device(), name,
                " must be on the same device as table; table is on ",
                table.device(), " but ", name, " is on ", tensor.device());
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
  }

  void check_table() const {
#ifdef DEEPMD_TABULATE_GPU
    TORCH_CHECK(table.is_cpu() || table.is_cuda(),
                "Tabulation requires a CPU or GPU table, got ", table.device());
    if (table.is_cuda()) {
      // SE-T-TEBD loops over columns in fixed-size blocks.
      if (kernel == Kernel::SeTTebd) {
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
    TORCH_CHECK_VALUE(table.dim() == 2, "Dim of table should be 2");
    TORCH_CHECK(table.is_contiguous(), "table must be contiguous");
    TORCH_CHECK(table.size(1) % 6 == 0 && table.size(1) / 6 == width,
                "Each table row must contain six coefficients per output "
                "column, got ",
                table.size(1), " coefficients for width ", width);
    TORCH_CHECK(info.is_cpu(), "table_info must be on the CPU");
    TORCH_CHECK(info.numel() >= 5,
                "table_info must contain five interpolation parameters");
    TORCH_CHECK(info.is_contiguous(), "table_info must be contiguous");
  }

  // A saved tensor hook can change the device or layout between passes.
  // Check the operands before allocating outputs and borrowing raw pointers.
  at::DimVector descriptor_shape() const {
    check_table();
    const auto& x = features[0];
    check_storage(x, kernel == Kernel::SeR ? "em" : "em_x");
    TORCH_CHECK_VALUE(x.dim() == 2, "Dim of tabulation points should be 2");
    if (kernel == Kernel::SeR) {
      return {x.size(0), x.size(1), width};
    }

    const auto& em = features[1];
    check_storage(em, "em");
    TORCH_CHECK_VALUE(em.dim() == 3, "Dim of em should be 3");
    if (kernel == Kernel::SeASorted || kernel == Kernel::SeAUnsorted) {
      deepmd::detail::check_se_a_basis_dimension(em.size(2));
      TORCH_CHECK(x.numel() == em.size(0) * em.size(1),
                  "SE-A requires one em_x value per neighbor");
      if (features.size() == 3) {
        const auto& two_embed = features[2];
        check_storage(two_embed, "two_embed");
        TORCH_CHECK(
            two_embed.dim() == 2 && two_embed.numel() == x.numel() * width,
            "two_embed must contain one value per neighbor and column");
      }
      return {em.size(0), em.size(2), width};
    }

    TORCH_CHECK(x.numel() == em.numel(),
                "SE-T requires one em_x value per neighbor pair");
    if (kernel == Kernel::SeTTebd) {
      return {em.size(0), em.size(1), em.size(2), width};
    }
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

  Launch(const Tabulation& op, const Tensor& descriptor, TensorList gradients)
      : op(op),
        table(op.table.data_ptr<T>()),
        info(op.info.data_ptr<T>()),
        x(op.features[0].data_ptr<T>()),
        y(descriptor.data_ptr<T>()),
        dx(gradients.empty() ? nullptr : gradients[0].data_ptr<T>()),
        dem(gradients.size() < 2 ? nullptr : gradients[1].data_ptr<T>()),
        dtwo(gradients.size() < 3 ? nullptr : gradients[2].data_ptr<T>()) {}

  void radial(Pass pass) const {
    const int nloc = op.features[0].size(0);
    const int nnei = op.features[0].size(1);
    const int width = op.width;
#ifdef DEEPMD_TABULATE_GPU
    if (op.table.is_cuda()) {
      const c10::DeviceGuard guard(op.table.device());
      const deepmd::detail::TabulateSeRGpu<T> gpu{
          CurrentTabulateStream(guard), table, info, x, nloc, nnei, width};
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
      return deepmd::tabulate_fusion_se_r_cpu(y, table, info, x, nloc, nnei,
                                              width);
    }
    if (pass == Pass::Grad) {
      return deepmd::tabulate_fusion_se_r_grad_cpu(dx, table, info, x, y, nloc,
                                                   nnei, width);
    }
    deepmd::tabulate_fusion_se_r_grad_grad_cpu(y, table, info, x, dx, nloc,
                                               nnei, width);
  }

  void moment(Pass pass) const {
    const bool is_sorted = op.kernel == Kernel::SeASorted;
    const Tensor& basis = op.features[1];
    const T* em = basis.data_ptr<T>();
    const T* two = op.features.size() == 3
                       ? op.features[2].template data_ptr<T>()
                       : nullptr;
    const int nloc = basis.size(0);
    const int nnei = basis.size(1);
    const int components = basis.size(2);
    const int width = op.width;
#ifdef DEEPMD_TABULATE_GPU
    if (op.table.is_cuda()) {
      const c10::DeviceGuard guard(op.table.device());
      const deepmd::detail::TabulateSeAGpu<T> gpu{CurrentTabulateStream(guard),
                                                  table,
                                                  info,
                                                  x,
                                                  em,
                                                  two,
                                                  nloc,
                                                  nnei,
                                                  width,
                                                  is_sorted,
                                                  components};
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
    const Tensor& pairs = op.features[1];
    const T* em = pairs.data_ptr<T>();
    const int nloc = pairs.size(0);
    const int ni = pairs.size(1);
    const int nj = pairs.size(2);
    const int width = op.width;
    const bool tebd = op.kernel == Kernel::SeTTebd;
#ifdef DEEPMD_TABULATE_GPU
    if (op.table.is_cuda()) {
      const c10::DeviceGuard guard(op.table.device());
      const deepmd::detail::TabulateSeTGpu<T> gpu{CurrentTabulateStream(guard),
                                                  table,
                                                  info,
                                                  x,
                                                  em,
                                                  nloc,
                                                  ni,
                                                  nj,
                                                  width};
      if (pass == Pass::Forward) {
        return tebd ? gpu.forward_tebd(y) : gpu.forward(y);
      }
      if (pass == Pass::Grad) {
        return tebd ? gpu.grad_tebd(dx, y) : gpu.grad(dx, dem, y);
      }
      return tebd ? gpu.grad_grad_tebd(y, dx) : gpu.grad_grad(y, dx, dem);
    }
#endif
    if (tebd) {
      if (pass == Pass::Forward) {
        return deepmd::tabulate_fusion_se_t_tebd_cpu(y, table, info, x, em,
                                                     nloc, ni, nj, width);
      }
      if (pass == Pass::Grad) {
        return deepmd::tabulate_fusion_se_t_tebd_grad_cpu(
            dx, table, info, x, em, y, nloc, ni, nj, width);
      }
      return deepmd::tabulate_fusion_se_t_tebd_grad_grad_cpu(
          y, table, info, x, em, dx, nloc, ni, nj, width);
    }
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
      case Kernel::SeR:
        return launch.radial(pass);
      case Kernel::SeASorted:
      case Kernel::SeAUnsorted:
        return launch.moment(pass);
      case Kernel::SeT:
      case Kernel::SeTTebd:
        return launch.angular(pass);
    }
  });
}

// Both autograd nodes retain the operands followed by the descriptor.
// TensorList lets autograd track each operand independently, including the
// optional attention weights. The table and its bounds are constants.
struct TabulateGrad : Function<TabulateGrad> {
  static variable_list forward(AutogradContext* ctx,
                               const Tensor& dy,
                               Kernel kernel,
                               TensorList saved) {
    const auto& descriptor = saved.back();
    const Tabulation op(kernel, saved);
    op.check_storage(dy, "dy");
    TORCH_CHECK(dy.sizes() == descriptor.sizes(), "Expected dy to have shape ",
                descriptor.sizes(), ", got ", dy.sizes());

    const auto features = op.differentiable_features();
    variable_list gradients;
    gradients.reserve(features.size());
    for (const auto& feature : features) {
      gradients.push_back(at::empty_like(feature));
    }
    op.run(Pass::Grad, dy, gradients);
    op.save(ctx, descriptor);
    return gradients;
  }

  static variable_list backward(AutogradContext* ctx,
                                variable_list directions) {
    const auto saved = ctx->get_saved_variables();
    const auto& descriptor = saved.back();
    const auto kernel =
        static_cast<Kernel>(ctx->saved_data.at("kernel").toInt());
    const Tabulation op(kernel, saved);
    // Autograd materializes zeros for unused feature gradients.
    const auto features = op.differentiable_features();
    for (size_t i = 0; i < features.size(); ++i) {
      directions[i] = directions[i].contiguous();
      op.check_storage(directions[i], "gradient direction");
      TORCH_CHECK(directions[i].sizes() == features[i].sizes(),
                  "Expected gradient direction ", i, " to have shape ",
                  features[i].sizes(), ", got ", directions[i].sizes());
    }
    auto ddy = at::empty_like(descriptor);
    op.run(Pass::GradGrad, ddy, directions);

    variable_list result(2 + saved.size());
    result[0] = std::move(ddy);
    return result;
  }
};

struct Tabulate : Function<Tabulate> {
  static variable_list forward(AutogradContext* ctx,
                               TensorList inputs,
                               int64_t width,
                               Kernel kernel) {
    const Tabulation op(kernel, inputs, width);
    auto y = at::empty(op.descriptor_shape(), op.table.options());
    op.run(Pass::Forward, y, {});
    if (std::any_of(inputs.begin(), inputs.end(),
                    [](const Tensor& t) { return t.requires_grad(); })) {
      op.save(ctx, y);
    }
    return {y};
  }

  static variable_list backward(AutogradContext* ctx, const variable_list& dy) {
    const auto saved = ctx->get_saved_variables();
    const auto kernel =
        static_cast<Kernel>(ctx->saved_data.at("kernel").toInt());
    auto gradients =
        TabulateGrad::apply(dy[0].contiguous(), kernel, TensorList(saved));
    // The first feature follows table and table_info in the input list.
    const size_t num_inputs = saved.size() - 1;
    variable_list result(num_inputs + 2);
    for (size_t i = 0; i < gradients.size(); ++i) {
      result[i + 2] = std::move(gradients[i]);
    }
    return result;
  }
};

variable_list tabulate_fusion_se_a(const Tensor& table,
                                   const Tensor& info,
                                   const Tensor& x,
                                   const Tensor& em,
                                   int64_t width) {
  // SE-A groups neighbors by type pair with uniform exclusions. Sorted
  // padding allows the kernel to fold the tail at the first sentinel.
  return Tabulate::apply(TensorList{table, info, x, em}, width,
                         Kernel::SeASorted);
}

variable_list tabulate_fusion_se_atten(const Tensor& table,
                                       const Tensor& info,
                                       const Tensor& x,
                                       const Tensor& em,
                                       const Tensor& two_embed,
                                       int64_t width,
                                       bool is_sorted) {
  const auto kernel = is_sorted ? Kernel::SeASorted : Kernel::SeAUnsorted;
  return Tabulate::apply(TensorList{table, info, x, em, two_embed}, width,
                         kernel);
}

variable_list tabulate_fusion_se_t(const Tensor& table,
                                   const Tensor& info,
                                   const Tensor& x,
                                   const Tensor& em,
                                   int64_t width) {
  return Tabulate::apply(TensorList{table, info, x, em}, width, Kernel::SeT);
}

variable_list tabulate_fusion_se_t_tebd(const Tensor& table,
                                        const Tensor& info,
                                        const Tensor& x,
                                        const Tensor& em,
                                        int64_t width) {
  return Tabulate::apply(TensorList{table, info, x, em}, width,
                         Kernel::SeTTebd);
}

variable_list tabulate_fusion_se_r(const Tensor& table,
                                   const Tensor& info,
                                   const Tensor& em,
                                   int64_t width) {
  return Tabulate::apply(TensorList{table, info, em}, width, Kernel::SeR);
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
  bind("tabulate_fusion_se_t_tebd", tabulate_fusion_se_t_tebd);
  bind("tabulate_fusion_se_r", tabulate_fusion_se_r);
}
