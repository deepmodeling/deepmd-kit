// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
#include <vector>

namespace deepmd {

// natoms stores nloc, nall and the local count for each type. Group local
// atoms by type. Each row of nlist holds the angular then radial slots, each
// grouped by type according to sel_a and sel_r. Negative indices pad rows.
// Each rij vector points from the center to its neighbor. scale[i] weights
// the force and virial contributions of center i. Atomic energies are unscaled.
// Allocate energy[nloc], force[nall,3] and per-atom virial[nall,9].
// table_info stores the initial distance, spacing, spline count and type
// count. table_data stores four cubic coefficients in descending powers for
// each ordered type pair and distance interval.
template <typename FPTYPE>
void pair_tab_cpu(FPTYPE* energy,
                  FPTYPE* force,
                  FPTYPE* virial,
                  const double* table_info,
                  const double* table_data,
                  const FPTYPE* rij,
                  const FPTYPE* scale,
                  const int* type,
                  const int* nlist,
                  const int* natoms,
                  const std::vector<int>& sel_a,
                  const std::vector<int>& sel_r);

}  // namespace deepmd
