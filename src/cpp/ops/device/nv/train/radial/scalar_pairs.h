// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace deepmd::training {

// A paired row represents up to two entries whose two scalar inputs match
// bit for bit. Each packed tile has a device-resident row count.
struct ScalarPairs {
  const int2* rows = nullptr;
  const int* count = nullptr;

  // Two packed input planes, the hash table, partners, owners, the total
  // number of packed rows and one count per tile, in 32-bit words.
  static constexpr int64_t workspace(int64_t count, int64_t tile) {
    return 6 * count + 1 + (count + tile - 1) / tile;
  }

  // first must be a multiple of the tile size used by group_scalar_pairs.
  ScalarPairs slice(int64_t first, int64_t tile) const {
    return rows ? ScalarPairs{rows + first, count + first / tile}
                : ScalarPairs{};
  }
};

bool use_scalar_pairs(int64_t count);

ScalarPairs group_scalar_pairs(const float* first,
                               const float* second,
                               int64_t count,
                               int64_t tile,
                               float* packed,
                               cudaStream_t stream);

}  // namespace deepmd::training
