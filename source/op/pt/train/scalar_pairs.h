// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace deepmd::training {

// A paired row represents up to two entries whose two scalar inputs match
// bit for bit. The number of pairs remains device-resident.
struct ScalarPairs {
  const int2* rows = nullptr;
  const int* count = nullptr;

  static constexpr int64_t workspace(int64_t count) { return 6 * count + 1; }
};

bool use_scalar_pairs(int64_t count);

ScalarPairs group_scalar_pairs(const float* first,
                               const float* second,
                               int64_t count,
                               int* workspace,
                               float* packed,
                               cudaStream_t stream);

}  // namespace deepmd::training
