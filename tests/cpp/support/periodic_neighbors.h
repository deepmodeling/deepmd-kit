// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <numeric>
#include <vector>

#include "SimulationRegion.h"
#include "neighbor_list.h"

namespace deepmd_test {

inline const std::vector<double>& deeppot_coord() {
  static const std::vector<double> coord = {
      12.83, 2.56, 2.18, 12.09, 2.87, 2.74, 0.25, 3.32, 1.68,
      3.36,  3.00, 1.81, 3.51,  2.51, 2.60, 4.27, 3.22, 1.56};
  return coord;
}

inline const std::vector<int>& deeppot_atype() {
  static const std::vector<int> atype = {0, 1, 1, 0, 1, 1};
  return atype;
}

inline const std::vector<double>& deeppot_box() {
  static const std::vector<double> box = {13., 0., 0., 0., 13.,
                                          0.,  0., 0., 13.};
  return box;
}

inline std::vector<std::vector<int>> full_neighbors(int count) {
  std::vector<std::vector<int>> rows(count);
  for (int i = 0; i < count; ++i) {
    for (int j = 0; j < count; ++j) {
      if (i != j) {
        rows[i].push_back(j);
      }
    }
  }
  return rows;
}

// Build the periodic images and candidate rows in double precision before
// converting coordinates to the precision used by the caller.
template <typename T>
struct PeriodicNeighbors {
  int nloc, nall;
  std::vector<T> coord;
  std::vector<int> types, mapping;
  std::vector<std::vector<int>> neighbors;

  explicit PeriodicNeighbors(double cutoff)
      : PeriodicNeighbors(
            std::vector<T>(deeppot_coord().begin(), deeppot_coord().end()),
            deeppot_atype(),
            std::vector<T>(deeppot_box().begin(), deeppot_box().end()),
            cutoff) {}

  PeriodicNeighbors(const std::vector<T>& xyz,
                    const std::vector<int>& species,
                    const std::vector<T>& box,
                    double cutoff)
      : nloc(species.size()) {
    if (box.empty()) {
      nall = nloc;
      coord = xyz;
      types = species;
      mapping.resize(nloc);
      std::iota(mapping.begin(), mapping.end(), 0);
      neighbors = full_neighbors(nloc);
      return;
    }
    std::vector<double> cell(box.begin(), box.end()), extended;
    SimulationRegion<double> region;
    region.reinitBox(cell.data());
    std::vector<int> cells, ghosts, begin(3), end(3);
    copy_coord(extended, types, mapping, cells, ghosts,
               std::vector<double>(xyz.begin(), xyz.end()), species, cutoff,
               region);
    nall = types.size();
    for (int d = 0; d < 3; ++d) {
      begin[d] = -ghosts[d];
      end[d] = cells[d] + ghosts[d];
    }
    std::vector<std::vector<int>> outer;
    build_nlist(neighbors, outer, extended, nloc, cutoff, cutoff,
                std::vector<int>(3), cells, begin, end, region, cells);
    coord.assign(extended.begin(), extended.end());
  }
};

}  // namespace deepmd_test
