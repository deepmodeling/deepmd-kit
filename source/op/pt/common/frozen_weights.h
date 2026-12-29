// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

#include "device/compensated_fp32.h"

namespace deepmd {

// Borrowed contiguous row-major weights on the submitting device.
struct FrozenMatrix {
  const float* data;
  std::int64_t rows, cols;
};

// Multiply left by the first left.cols rows of right. The destination
// has left.rows rows with right.cols live entries and a stride in entries.
// Entry is float for dense projections or fp32::Compensated for tables
// retaining the rounding residual. The inputs and output do not overlap.
template <class Entry>
void compose_weights(cudaStream_t stream,
                     FrozenMatrix left,
                     FrozenMatrix right,
                     Entry* output,
                     std::int64_t stride);

}  // namespace deepmd
