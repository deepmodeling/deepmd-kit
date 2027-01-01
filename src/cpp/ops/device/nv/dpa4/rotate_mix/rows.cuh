// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cuda_runtime.h>

#include "device/nv/dpa4/rows/accumulation.cuh"
#include "device/nv/math/angular/rotation.cuh"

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
  const int64_t* index;
  int64_t node_stride, degree_stride;

  struct Channel {
    const T* data;
    int64_t stride;

    __device__ __forceinline__ T operator[](int q) const {
      return data[q * stride];
    }
  };

  __device__ __forceinline__ Channel channel(int64_t edge, int c) const {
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

  __device__ __forceinline__ Channel channel(int64_t edge, int c) const {
    return {source.channel(edge, c), destination.channel(edge, c)};
  }
};

using deepmd::rotate_lane;
using deepmd::wigner_slot;

}  // namespace dpa4_sezm_kernels
