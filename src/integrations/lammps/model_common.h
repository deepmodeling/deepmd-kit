// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <array>
#include <limits>
#include <string>

#include "domain.h"
#include "error.h"
#ifdef DP_USE_CXX_API
#include "deepmd/common.h"
namespace deepmd_compat = deepmd;
#else
#include "deepmd/deepmd.hpp"
namespace deepmd_compat = deepmd::hpp;
#endif

namespace LAMMPS_NS {

int deepmd_node_rank(MPI_Comm world);
void cite_deepmd(CiteMe* citeme, const std::string& key);

// LAMMPS and MPI count scalars in each reverse message with an int.
// A source or destination row can start beyond that range in a wider array.
inline int reverse_message_size(Error* error, int n, int width) {
  if (width && n > std::numeric_limits<int>::max() / width) {
    error->one(FLERR, "Reverse message exceeds the MPI count range");
  }
  return n * width;
}

// LAMMPS stores the tilt factors in yz, xz, xy order. The model reads
// lattice vectors as rows and positions relative to the cell origin.
inline std::array<double, 9> model_cell(const Domain& domain, double length) {
  const auto* h = domain.h;
  return {h[0] / length,
          0.,
          0.,
          h[5] / length,
          h[1] / length,
          0.,
          h[4] / length,
          h[3] / length,
          h[2] / length};
}

// The first six centroid components also define the global virial order.
constexpr int kModelVirial[9] = {0, 4, 8, 3, 6, 7, 1, 2, 5};

inline void add_model_virial(double* target,
                             const double* values,
                             double scale,
                             double energy_unit,
                             int count) {
  for (int k = 0; k < count; ++k) {
    target[k] += scale * values[kModelVirial[k]] * energy_unit;
  }
}

}  // namespace LAMMPS_NS
