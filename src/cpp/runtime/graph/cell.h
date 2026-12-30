// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cmath>
#include <string>
#include <vector>

#include "errors.h"
#include "region.h"
#include "utilities.h"

namespace deepmd::runtime {

inline void check_frame_box(std::size_t size) {
  if (size && size != 9) {
    throw deepmd_exception("box has " + std::to_string(size) +
                           " values. Expected nine values for a periodic "
                           "cell or none for a non-periodic frame.");
  }
}

// Normalize by the product of the lattice lengths to test independence
// without imposing a length scale.
inline void checked_cell_volume(const std::vector<double>& cell) {
  const double volume = std::abs(deepmd::detail::cell_determinant(cell.data()));
  double lengths = 1.;
  for (int axis = 0; axis < 3; ++axis) {
    const double* vector = cell.data() + 3 * axis;
    lengths *= std::sqrt(dot3(vector, vector));
  }
  if (!std::isfinite(volume) || !(volume > 1e-6 * lengths)) {
    throw deepmd_exception(
        "A periodic cell requires three finite, independent lattice vectors. "
        "Pass no cell for a non-periodic system.");
  }
}

inline void check_long_range_box(const std::vector<double>& box,
                                 bool periodic) {
  check_frame_box(box.size());
  if (!box.empty() && !periodic) {
    throw deepmd::deepmd_exception(
        "This long-range model supports only non-periodic systems. Omit "
        "the cell. In LAMMPS, use f, s or m in every dimension. For periodic "
        "systems, train the module with periodic set to true.");
  }
  if (!box.empty()) {
    checked_cell_volume(box);
  }
}

}  // namespace deepmd::runtime
