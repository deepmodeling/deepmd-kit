// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "device/nv/long_range/frames/frame_sums.cuh"
#include "field.h"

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
    return slice_of_frame(first, end);
  }
};

}  // namespace
}  // namespace deepmd::long_range
