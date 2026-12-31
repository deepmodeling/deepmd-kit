// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <array>
#include <limits>

#include "SimulationRegion.h"
#include "errors.h"

namespace deepmd {
namespace geometry {

#if defined(__CUDACC__) || defined(__HIPCC__)
#define DEEPMD_GRID_INLINE __host__ __device__ inline
#else
#define DEEPMD_GRID_INLINE inline
#endif

DEEPMD_GRID_INLINE int collapse_index(const int* index, const int* size) {
  return (index[0] * size[1] + index[1]) * size[2] + index[2];
}

DEEPMD_GRID_INLINE void expand_index(int* index, int flat, const int* size) {
  index[2] = flat % size[2];
  flat /= size[2];
  index[1] = flat % size[1];
  index[0] = flat / size[1];
}

// Add this many lattice periods to put the index in [0, cells).
DEEPMD_GRID_INLINE int compute_pbc_shift(int index, int cells) {
  if (index < 0) {
    return 1 + (-1 - index) / cells;
  }
  return index < cells ? 0 : -(index / cells);
}

#undef DEEPMD_GRID_INLINE

inline int search_radius(double cutoff, double cell_size) {
  int count = static_cast<int>(cutoff / cell_size);
  return count + (count * cell_size < cutoff);
}

struct CellGrid {
  std::array<int, 3> cells;
  std::array<int, 3> halo;
  int local_count = 1;
  int total_count = 1;

  CellGrid(const SimulationRegion<double>& region, double cutoff) {
    double height[3];
    region.toFaceDistance(height);
    // Both grids use flat int indices. Bound each extent before converting
    // to int or multiplying the accumulated cell count.
    constexpr int limit = std::numeric_limits<int>::max();
    for (int d = 0; d < 3; ++d) {
      const double extent = height[d] / cutoff;
      if (!(extent > 0 && extent <= limit)) {
        throw deepmd_exception(
            "Cell height and cutoff must define a finite, positive grid "
            "dimension within the integer index range.");
      }
      cells[d] = std::max(1, static_cast<int>(extent));
      const double cell_size = height[d] / cells[d];
      // The two independently projected endpoints can round to opposite
      // sides of cell faces. Include the next layer within roundoff of an
      // integral depth. The physical pair test still uses the exact cutoff.
      const double depth =
          cutoff / cell_size + 16 * std::numeric_limits<double>::epsilon() *
                                   (cells[d] + cutoff / cell_size);
      const int max_halo = (limit / total_count - cells[d]) / 2;
      if (!(depth < max_halo)) {
        throw deepmd_exception(
            "The neighbor grid including periodic images exceeds the integer "
            "index range.");
      }
      halo[d] = static_cast<int>(depth) + 1;
      total_count *= 2 * halo[d] + cells[d];
      local_count *= cells[d];
    }
  }
};

}  // namespace geometry
}  // namespace deepmd
