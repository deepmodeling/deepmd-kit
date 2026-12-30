// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

#include "graph/canonical_frame.h"

namespace deepmd::long_range {
namespace {

// Index of the frame holding ``node``, or -1 for a padding node past every
// frame. ``frame_ptr`` holds ``frame_count + 1`` offsets.
__device__ __forceinline__ int frame_of(const int64_t* frame_ptr,
                                        int frame_count,
                                        int64_t node) {
  if (node >= frame_ptr[frame_count]) {
    return -1;
  }
  return static_cast<int>(
      deepmd::resolve_node_frame<int64_t>(node, frame_count, frame_ptr));
}

// Per-frame sums. The nodes of a frame are split into ``gridDim.y``
// contiguous slices, one block of kFrameThreads each, and a finalizing kernel
// adds the float64 sums of the slices in slice order.
constexpr int kFrameThreads = 256;
// Nodes per slice of a frame that a slice pass aims for.
constexpr int kSliceNodes = 2048;
constexpr int kMaxSlices = 256;

// The slices of every frame of a pass over ``nodes`` nodes of ``frame_count``
// frames, from their average count per frame.
inline int frame_slices(int64_t nodes,
                        int64_t frame_count,
                        int slice_nodes = kSliceNodes) {
  const int64_t average = (nodes + frame_count - 1) / frame_count;
  return static_cast<int>(std::min<int64_t>(
      kMaxSlices,
      std::max<int64_t>(1, (average + slice_nodes - 1) / slice_nodes)));
}

struct NodeRange {
  int64_t begin;
  int64_t end;
};

// The nodes of the slice of the frame that this block sums.
__device__ __forceinline__ NodeRange slice_of_frame(int64_t frame_begin,
                                                    int64_t frame_end) {
  const int64_t length = (frame_end - frame_begin + gridDim.y - 1) / gridDim.y;
  const int64_t begin = frame_begin + blockIdx.y * length;
  return {begin, min(frame_end, begin + length)};
}

__device__ __forceinline__ NodeRange
slice_of_frame(const int64_t* __restrict__ frame_ptr) {
  return slice_of_frame(frame_ptr[blockIdx.x], frame_ptr[blockIdx.x + 1]);
}

// Adds ``value`` over the threads of the block in a fixed order and writes the
// totals to the entry of this slice in ``slice_sum``.
template <int kComponents>
__device__ __forceinline__ void write_slice_sum(
    const double (&value)[kComponents], double* __restrict__ slice_sum) {
  constexpr int warps = kFrameThreads / 32;
  static_assert(kComponents <= 32);
  __shared__ double partial[kComponents][warps];
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
#pragma unroll
  for (int k = 0; k < kComponents; ++k) {
    double sum = value[k];
#pragma unroll
    for (int step = 16; step; step >>= 1) {
      sum += __shfl_down_sync(0xffffffff, sum, step);
    }
    if (lane == 0) {
      partial[k][warp] = sum;
    }
  }
  __syncthreads();
  // One group of lanes consumes the partial sums of each component.
  const int component = threadIdx.x / warps;
  const int index = threadIdx.x % warps;
  double sum = component < kComponents ? partial[component][index] : 0.;
#pragma unroll
  for (int step = warps / 2; step; step >>= 1) {
    sum += __shfl_down_sync(0xffffffff, sum, step, warps);
  }
  if (component < kComponents && index == 0) {
    slice_sum[(static_cast<int64_t>(blockIdx.x) * gridDim.y + blockIdx.y) *
                  kComponents +
              component] = sum;
  }
}

template <int Width>
__global__ void collect_slices(const double* slices,
                               int count,
                               double* totals) {
  if (threadIdx.x < Width) {
    const auto* row = slices + int64_t{blockIdx.x} * count * Width;
    double value = 0.0;
    for (int i = 0; i < count; ++i) {
      value += row[i * Width + threadIdx.x];
    }
    totals[blockIdx.x * Width + threadIdx.x] = value;
  }
}

}  // namespace
}  // namespace deepmd::long_range
