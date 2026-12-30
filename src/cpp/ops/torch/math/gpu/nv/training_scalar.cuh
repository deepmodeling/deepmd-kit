// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <type_traits>

#include "dual.cuh"

namespace deepmd::training {

using D = Dual<float>;

#ifdef __CUDACC__
template <class S>
__device__ inline S scalar(float x) {
  if constexpr (std::is_same_v<S, D>) {
    return {x, 0.f};
  } else {
    return x;
  }
}

__device__ inline float primal(float x) { return x; }
__device__ inline float primal(D x) { return x.v; }
__device__ inline float tangent(float) { return 0; }
__device__ inline float tangent(D x) { return x.d; }

__device__ inline float exp_s(float x) { return expf(x); }
__device__ inline D exp_s(D x) { return deepmd::exp(x); }
__device__ inline float log_s(float x) { return logf(x); }
__device__ inline D log_s(D x) { return {logf(x.v), x.d / x.v}; }
__device__ inline float tanh_s(float x) { return tanhf(x); }
__device__ inline D tanh_s(D x) { return deepmd::tanh(x); }
__device__ inline float sqrt_s(float x) { return sqrtf(x); }
__device__ inline D sqrt_s(D x) {
  float y = sqrtf(x.v);
  return {y, x.d / (2.f * y)};
}
__device__ inline float rsqrt_s(float x) { return rsqrtf(x); }
__device__ inline D rsqrt_s(D x) {
  // Apply the direction before the repeated inverse factors.
  float y = rsqrtf(x.v);
  return {y, -0.5f * x.d * y * y * y};
}
__device__ inline float sigmoid_s(float x) { return 1.f / (1.f + expf(-x)); }
__device__ inline D sigmoid_s(D x) {
  float y = sigmoid_s(x.v);
  return {y, x.d * (1.f - y) * y};
}
template <class S>
__device__ S log1p_s(S x) {
  if constexpr (std::is_same_v<S, D>) {
    return {log1pf(x.v), x.d / (1.f + x.v)};
  } else {
    return log1pf(x);
  }
}

template <class S>
__device__ inline S softplus_s(S x) {
  return primal(x) > 0.f ? x + log1p_s(exp_s(-x)) : log1p_s(exp_s(x));
}

template <class S>
__device__ inline S silu_s(S x) {
  return x * sigmoid_s(x);
}
#endif

}  // namespace deepmd::training
