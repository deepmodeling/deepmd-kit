// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "device_profile.h"

namespace deepmd {

// Each nonempty branch receives at least one block. Cap the total by
// the requested waves whenever there are enough slots for all branches.
inline int persistent_grid_per_branch(int resident,
                                      int64_t tiles,
                                      int branches,
                                      int waves) {
  if (tiles <= 0 || resident == 0) {
    return 0;
  }
  const int64_t budget = static_cast<int64_t>(resident) * waves / branches;
  return static_cast<int>(std::min(tiles, std::max<int64_t>(budget, 1)));
}

template <typename Kernel>
inline int adaptive_persistent_blocks(Kernel kernel,
                                      int threads,
                                      size_t dynamic_smem_bytes,
                                      int64_t work_tiles,
                                      int waves = 2) {
  if (work_tiles <= 0) {
    return 0;
  }
  const int resident = resident_blocks(kernel, threads, dynamic_smem_bytes);
  if (!resident) {
    throw std::runtime_error(
        "No resident CUDA blocks for the requested kernel.");
  }
  return persistent_grid_per_branch(resident, work_tiles, 1, waves);
}

}  // namespace deepmd
