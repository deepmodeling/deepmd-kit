// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cstdint>
#include <type_traits>

#include "dual.cuh"

namespace deepmd {

template <int Width>
__device__ __forceinline__ unsigned group_mask() {
  static_assert(Width > 0 && Width <= 32 && !(Width & (Width - 1)));
  return (0xffffffffu >> (32 - Width)) << ((threadIdx.x & 31) / Width * Width);
}

// Within each group, lanes with equal indices modulo Stride share a sum.
// A differentiated collective also sums the tangent in the same lane order.
template <int Width = 32, int Stride = 1, class S>
__device__ __forceinline__ S warp_reduce(S value) {
  constexpr int lanes = Width / Stride;
  static_assert(lanes > 0 && !(lanes & (lanes - 1)) && Width % Stride == 0);
  const auto mask = group_mask<Width>();
#pragma unroll
  for (int step = Width / 2; step >= Stride; step >>= 1) {
    if constexpr (std::is_same_v<S, Dual<float>>) {
      value.v += __shfl_xor_sync(mask, value.v, step, Width);
      value.d += __shfl_xor_sync(mask, value.d, step, Width);
    } else {
      value += __shfl_xor_sync(mask, value, step, Width);
    }
  }
  return value;
}

// Within each group, lanes with equal indices modulo Stride share a maximum.
template <int Width = 32, int Stride = 1>
__device__ __forceinline__ float warp_reduce_max(float value) {
  constexpr int lanes = Width / Stride;
  static_assert(lanes > 0 && !(lanes & (lanes - 1)) && Width % Stride == 0);
  const auto mask = group_mask<Width>();
#pragma unroll
  for (int step = Width / 2; step >= Stride; step >>= 1) {
    value = fmaxf(value, __shfl_xor_sync(mask, value, step, Width));
  }
  return value;
}

template <class S>
__device__ __forceinline__ S block_sum(S value) {
  __shared__ S sums[32];
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  value = warp_reduce(value);
  if (blockDim.x == 32) {
    return value;
  }
  if (lane == 0) {
    sums[warp] = value;
  }
  __syncthreads();
  if (!warp) {
    value = warp_reduce(lane < blockDim.x / 32 ? sums[lane] : S{});
    if (lane == 0) {
      sums[0] = value;
    }
  }
  __syncthreads();
  value = sums[0];
  __syncthreads();
  return value;
}

}  // namespace deepmd
