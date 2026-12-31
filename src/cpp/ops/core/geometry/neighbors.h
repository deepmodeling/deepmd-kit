// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <limits>
#include <vector>

#include "SimulationRegion.h"
#include "errors.h"

namespace deepmd {

// Row counts must fit InputNlist::inum even when the flattened workspace
// requires wider offsets.
inline int neighbor_row_count(int frames, int nloc) {
  if (frames < 0 || nloc < 0 ||
      (frames > 0 && nloc > std::numeric_limits<int>::max() / frames)) {
    throw deepmd_exception_nlist_capacity(
        "The number of neighbor rows must fit a nonnegative int, got " +
        std::to_string(frames) + " frames of " + std::to_string(nloc) +
        " centers");
  }
  return frames * nloc;
}

// Nonempty open frames have no image rows. Only cell assignment uses an offset.
void build_open_neighbors(std::vector<std::vector<int>>& neighbors,
                          const std::vector<double>& coord,
                          double cutoff);

// Local atoms precede their explicit images. Each returned neighbor indexes
// this extended coordinate array, before mapping images to their owners.
// forward[k] is true for a lexicographically positive Cartesian translation
// of the image at row nloc + k.
void build_periodic_neighbors(std::vector<std::vector<int>>& neighbors,
                              std::vector<double>& coord,
                              std::vector<int>& types,
                              std::vector<int>& mapping,
                              std::vector<bool>& forward,
                              const std::vector<double>& positions,
                              const std::vector<int>& species,
                              double cutoff,
                              const SimulationRegion<double>& region);

}  // namespace deepmd
