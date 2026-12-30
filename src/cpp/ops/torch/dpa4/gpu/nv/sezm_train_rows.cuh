// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cuda_runtime.h>

#include "sezm_types.cuh"

namespace dpa4_sezm_kernels {

constexpr int kMaxFocus = 4;
constexpr int kWideDegree = 6;
constexpr int kNarrowChannelLanes = 256;
constexpr int kWideChannelLanes = 384;
constexpr int kPairedChannelLanes = 128;
constexpr int kMediumChannelLanes = 192;

// Maximum channel width handled by a direct dual-endpoint gather for a given
// spherical-harmonic degree. Wider operands pre-gather into a single table so
// the paired rotation kernels preserve their launch-bound occupancy.
constexpr int paired_max_channels(int degree) {
  return degree >= 4 ? kMediumChannelLanes : kPairedChannelLanes;
}

template <typename T>
struct NodeRows {
  static constexpr bool paired = false;
  const T* data;
  const long* index;
  long node_stride, degree_stride;

  struct Channel {
    const T* data;
    long stride;

    __device__ __forceinline__ T operator[](int q) const {
      return data[q * stride];
    }
  };

  __device__ __forceinline__ Channel channel(long edge, int c) const {
    return {data + index[edge] * node_stride + c, degree_stride};
  }
};

// The dual-source sum rounds in working precision before rotation, for
// both the node field and its cotangent.
template <typename T>
struct RotationRows {
  static constexpr bool paired = true;
  NodeRows<T> source, destination;

  struct Channel {
    typename NodeRows<T>::Channel source, destination;

    __device__ __forceinline__ T operator[](int q) const {
      using acc_t = typename acc_type<T>::type;
      return T(acc_t(source[q]) + acc_t(destination[q]));
    }
  };

  __device__ __forceinline__ Channel channel(long edge, int c) const {
    return {source.channel(edge, c), destination.channel(edge, c)};
  }
};

// ---------------------------------------------------------------------------
// Rotation of one channel lane over the packed structural rows:
// xl[m-major reduced rows] from the gathered feature rows xr. The run stores
// every m = 0 row first, followed by the m = -1 and m = +1 rows. Within each
// group the degree-l row starts at l^2, so the three bases are ``l^2``,
// ``DIM + l^2 - 1`` and ``2 * DIM + l^2 - 2``.
// ---------------------------------------------------------------------------
template <typename scalar_t,
          int L,
          typename acc_t = typename acc_type<scalar_t>::type>
__device__ __forceinline__ void rotate_lane(const acc_t* __restrict__ xr,
                                            const scalar_t* __restrict__ runs,
                                            acc_t* __restrict__ xl) {
  constexpr int NS0 = L + 1;
  constexpr int DIM = (L + 1) * (L + 1);
#pragma unroll
  for (int l = 0; l <= L; ++l) {
    const int base = l * l;
    acc_t a0 = acc_t(0), am = acc_t(0), ap = acc_t(0);
#pragma unroll
    for (int j = 0; j < 2 * l + 1; ++j) {
      const acc_t xv = xr[base + j];
      a0 += (acc_t)runs[base + j] * xv;
      if (l >= 1) {
        am += (acc_t)runs[DIM + base - 1 + j] * xv;
        ap += (acc_t)runs[2 * DIM + base - 2 + j] * xv;
      }
    }
    xl[l] = a0;
    if (l >= 1) {
      xl[NS0 + l - 1] = am;
      xl[NS0 + L + l - 1] = ap;
    }
  }
}

}  // namespace dpa4_sezm_kernels
