// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cstdint>
#include <type_traits>

#include "dual.cuh"

namespace deepmd {

// Every participating lane receives the sum, including the tangent when
// the caller differentiates a collective operation.
template <class S>
__device__ __forceinline__ S warp_reduce(S value) {
#pragma unroll
  for (int step = 16; step; step >>= 1) {
    if constexpr (std::is_same_v<S, Dual<float>>) {
      value.v += __shfl_xor_sync(0xffffffff, value.v, step);
      value.d += __shfl_xor_sync(0xffffffff, value.d, step);
    } else {
      value += __shfl_xor_sync(0xffffffff, value, step);
    }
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
