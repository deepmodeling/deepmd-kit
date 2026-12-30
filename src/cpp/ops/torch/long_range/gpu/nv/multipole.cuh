// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "frame_sums.cuh"
#include "multipole.h"

namespace deepmd::long_range {
namespace {

struct MultipoleRows {
  int64_t size;
  int frames;
  const int64_t* offsets;
  const bool* mask;

  MultipoleRows(const MultipoleSystem& sys, const at::Tensor& valid)
      : size(valid.numel()),
        frames(static_cast<int>(sys.frames)),
        offsets(sys.offsets.defined() ? sys.offsets.data_ptr<int64_t>()
                                      : nullptr),
        mask(valid.data_ptr<bool>()) {}

  __device__ int frame(int64_t node) const {
    return offsets ? frame_of(offsets, frames, node) : 0;
  }

  __device__ NodeRange slice() const {
    // Include the masked tail in the last frame's launch so that kernels
    // also overwrite the outputs of every padding row.
    const int64_t first = offsets ? offsets[blockIdx.x] : 0;
    const int64_t end =
        offsets && blockIdx.x + 1 < gridDim.x ? offsets[blockIdx.x + 1] : size;
    const int64_t length = (end - first + gridDim.y - 1) / gridDim.y;
    const int64_t start = first + length * blockIdx.y;
    return {start, min(end, start + length)};
  }
};

inline double* output_data(const at::Tensor& output) {
  return output.defined() ? output.data_ptr<double>() : nullptr;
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
