// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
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

// A point inside the primary cell is a linear combination of the three
// lattice rows with coefficients in [0, 1]. An image within cutoff can add
// up to 1 + cutoff / height[k] periods along direction k. Bound dot-product
// roundoff by the sum of absolute products before cancellation, including
// both endpoints, image translation and scaling into cell units. The
// residual of B R^T - I accounts for the stored inverse of a skew lattice.
inline std::array<int, 3> search_radius(const SimulationRegion<double>& region,
                                        double cutoff,
                                        const std::array<int, 3>& cells) {
  double height[3];
  region.toFaceDistance(height);
  constexpr double eps = std::numeric_limits<double>::epsilon();
  std::array<int, 3> radius;
  for (int d = 0; d < 3; ++d) {
    const double* reciprocal = region.getRecBoxTensor() + 3 * d;
    double depth = cutoff / height[d];
    for (int k = 0; k < 3; ++k) {
      const double* row = region.getBoxTensor() + 3 * k;
      double scale = 0.;
      for (int j = 0; j < 3; ++j) {
        scale += std::abs(reciprocal[j] * row[j]);
      }
      const double residual = std::abs(dot3(reciprocal, row) - (k == d));
      depth += (1 + cutoff / height[k]) * (residual + 16 * eps * scale);
    }
    depth *= cells[d];
    if (!(depth >= 0 && depth < std::numeric_limits<int>::max())) {
      throw deepmd_exception(
          "Neighbor search radius exceeds the integer index range.");
    }
    radius[d] = static_cast<int>(depth) + 1;
  }
  return radius;
}

// Coarsening only changes candidate bins. Pairs are tested on the original
// Cartesian displacements.
template <class Counts>
void limit_cells(Counts& cells, int limit) {
  while (cells[0] > limit / cells[1] / cells[2]) {
    auto longest = std::max_element(cells.begin(), cells.end());
    int available = limit;
    for (auto axis = cells.begin(); axis != cells.end(); ++axis) {
      if (axis != longest) {
        available /= *axis;
      }
    }
    *longest = std::max(available, 1 + (*longest - 1) / 2);
  }
}

struct CellGrid {
  std::array<int, 3> cells;
  std::array<int, 3> halo;
  int local_count = 1;
  int total_count = 1;

  CellGrid(const SimulationRegion<double>& region,
           double cutoff,
           int max_cells = 0) {
    double height[3];
    region.toFaceDistance(height);
    constexpr int limit = std::numeric_limits<int>::max();
    for (int d = 0; d < 3; ++d) {
      const double extent = height[d] / cutoff;
      if (!(extent > 0 && std::isfinite(extent)) ||
          (!max_cells && extent > limit)) {
        throw deepmd_exception(
            "Cell height and cutoff must define a finite, positive grid "
            "dimension within the integer index range.");
      }
      const double count =
          max_cells ? std::min<double>(extent, max_cells) : extent;
      cells[d] = std::max(1, static_cast<int>(count));
    }
    if (max_cells) {
      limit_cells(cells, max_cells);
    }
    halo = search_radius(region, cutoff, cells);
    // Both grids use flat int indices. Bound each extent before multiplying.
    for (int d = 0; d < 3; ++d) {
      if (halo[d] > (limit / total_count - cells[d]) / 2) {
        throw deepmd_exception(
            "The neighbor grid including periodic images exceeds the integer "
            "index range.");
      }
      total_count *= 2 * halo[d] + cells[d];
      local_count *= cells[d];
    }
  }
};

}  // namespace geometry
}  // namespace deepmd
