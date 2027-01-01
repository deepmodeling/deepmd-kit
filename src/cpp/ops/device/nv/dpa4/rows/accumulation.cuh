// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Scalar types of the SeZM training kernels.
//
// The training operators work in float32 and in bfloat16, the latter under
// automatic mixed precision. Their float64 instantiations serve only the
// numerical validation of the fused operators and are compiled when the build
// enables DEEPMD_ENABLE_DPA4_FP64. The header is free of ATen, so the generated
// instantiation shards compile without the framework headers.

#pragma once

#ifndef DEEPMD_ENABLE_DPA4_FP64
#define DEEPMD_ENABLE_DPA4_FP64 0
#endif

// Accumulator precision of the SeZM training kernels: the reduced-precision
// working types accumulate in float, and float64 keeps its own width.
template <typename scalar_t>
struct acc_type {
  using type = float;
};
template <>
struct acc_type<double> {
  using type = double;
};

namespace dpa4_sezm_kernels {

template <typename acc_t>
__device__ __forceinline__ acc_t exp_a(acc_t x) {
  return exp(x);
}
template <>
__device__ __forceinline__ float exp_a<float>(float x) {
  return __expf(x);
}

template <typename acc_t>
__device__ __forceinline__ acc_t sigmoid_a(acc_t x) {
  return acc_t(1) / (acc_t(1) + exp_a(-x));
}

// Backward consumes the original probability. Label smoothing is applied
// only where the competition weight multiplies a feature or cotangent.
template <typename T>
__device__ __forceinline__ T competition_weight(T probability,
                                                T smoothing,
                                                int focuses) {
  return probability * (T(1) - smoothing) + smoothing / T(focuses);
}

}  // namespace dpa4_sezm_kernels
