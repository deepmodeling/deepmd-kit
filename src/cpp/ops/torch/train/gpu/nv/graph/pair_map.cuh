// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include "math/gpu/nv/dual.cuh"
#include "train/gpu/nv/tensors.cuh"

namespace deepmd::training {

template <class T>
__device__ T component(T x) {
  return x;
}

template <class T>
__device__ T component(Dual<T> x) {
  return x.d;
}

// Forward-over-reverse evaluates D(J^T g)[h] and Jh together. The seed g
// is constant along the input tangent h.
template <class T, int Order>
struct Map {
  using Scalar = std::conditional_t<Order == 2, Dual<T>, T>;
  const T* x;
  const T* w;
  const T* grad;
  const T* dx;
  const T* dw;
  T* y;
  T* gx;
  T* gw;

  __device__ Scalar input(int64_t i) const {
    if constexpr (Order == 2) {
      return {x[i], dx[i]};
    } else {
      return x[i];
    }
  }

  __device__ Scalar weight(int64_t i) const {
    if constexpr (Order == 2) {
      return {w[i], dw[i]};
    } else {
      return w[i];
    }
  }
};

// A map clears only the adjoints that it accumulates across rows.
struct GradientLayout {
  static constexpr bool zero_input = false;
  static constexpr bool zero_weight = true;
};

template <class Op, bool AllowDouble, class... Indices>
struct TrainingMap {
  using Tensor = at::Tensor;

  template <int Order>
  static auto run(const Tensor& x,
                  const Tensor& w,
                  int64_t width,
                  const Tensor& grad,
                  const Tensor& dx,
                  const Tensor& dw,
                  const Indices&... indices) {
    const c10::cuda::CUDAGuard guard(x.device());
    const auto stream = at::cuda::getCurrentCUDAStream();
    const auto check = [&](const Tensor& t, const char* name) {
      check_same_dev_dtype(t, x.device(), x.scalar_type(), name);
      TORCH_CHECK(t.dim() == 2 && t.is_contiguous(), name,
                  " must be a contiguous matrix");
    };
    check(x, "input");
    check(w, "weights");
    Tensor y, gx, gw;
    if constexpr (Order != 0) {
      check(grad, "grad");
      check_shape2(grad, x.size(0), width, "grad");
      gx = empty_cuda_t(x.sizes(), x.options());
      gw = empty_cuda_t(w.sizes(), w.options());
      if constexpr (Op::zero_input) {
        zero_tensor_async(gx, stream);
      }
      if constexpr (Op::zero_weight) {
        zero_tensor_async(gw, stream);
      }
    }
    if constexpr (Order == 2) {
      check(dx, "input tangent");
      check(dw, "weight tangent");
      check_shape2(dx, x.size(0), x.size(1), "input tangent");
      check_shape2(dw, w.size(0), w.size(1), "weight tangent");
    }
    if constexpr (Order != 1) {
      TORCH_CHECK(width > 0, "Expected positive output width");
      y = empty_cuda_t({x.size(0), width}, x.options());
    }
    const auto launch = [&](auto dtype) {
      using scalar_t = decltype(dtype);
      const Map<scalar_t, Order> map{
          x.data_ptr<scalar_t>(),
          w.data_ptr<scalar_t>(),
          Order ? grad.data_ptr<scalar_t>() : nullptr,
          Order == 2 ? dx.data_ptr<scalar_t>() : nullptr,
          Order == 2 ? dw.data_ptr<scalar_t>() : nullptr,
          Order != 1 ? y.data_ptr<scalar_t>() : nullptr,
          Order ? gx.data_ptr<scalar_t>() : nullptr,
          Order ? gw.data_ptr<scalar_t>() : nullptr};
      Op::launch(map, stream, x, w, width, indices...);
    };
    if constexpr (AllowDouble && DEEPMD_ENABLE_DPA4_FP64) {
      AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "pair_map",
                                 [&] { launch(scalar_t{}); });
    } else {
      TORCH_CHECK(x.scalar_type() == at::kFloat, "Expected float32 input");
      launch(float{});
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if constexpr (Order == 0) {
      return y;
    } else if constexpr (Order == 1) {
      return std::make_tuple(gx, gw);
    } else {
      return std::make_tuple(y, gx, gw);
    }
  }

  static Tensor forward(const Tensor& x,
                        const Tensor& w,
                        const Indices&... indices,
                        int64_t width) {
    return run<0>(x, w, width, {}, {}, {}, indices...);
  }

  static auto backward(const Tensor& grad,
                       const Tensor& x,
                       const Tensor& w,
                       const Indices&... indices) {
    return run<1>(x, w, grad.size(1), grad, {}, {}, indices...);
  }

  static auto double_backward(const Tensor& dx,
                              const Tensor& dw,
                              const Tensor& grad,
                              const Tensor& x,
                              const Tensor& w,
                              const Indices&... indices) {
    return run<2>(x, w, grad.size(1), grad, dx, dw, indices...);
  }
};

}  // namespace deepmd::training
