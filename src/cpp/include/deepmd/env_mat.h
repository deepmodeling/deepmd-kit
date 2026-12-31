// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <vector>

#include "SimulationRegion.h"

namespace deepmd {

// Evaluate one center with explicit neighbor images. For K = sec.back(),
// values[K,C] has C = 4 components per angular slot and C = 1 per radial
// slot. deriv[K,C,3] differentiates values with respect to the center.
// rij[K,3] stores the neighbor position minus the center position.

template <typename FPTYPE>
void env_mat_a_cpu(std::vector<FPTYPE>& values,
                   std::vector<FPTYPE>& deriv,
                   std::vector<FPTYPE>& rij,
                   const std::vector<FPTYPE>& posi,
                   const std::vector<int>& type,
                   const int& i_idx,
                   const std::vector<int>& neighbors,
                   const std::vector<int>& sec,
                   const float& rmin,
                   const float& rmax);

template <typename FPTYPE>
void env_mat_r_cpu(std::vector<FPTYPE>& values,
                   std::vector<FPTYPE>& deriv,
                   std::vector<FPTYPE>& rij,
                   const std::vector<FPTYPE>& posi,
                   const std::vector<int>& type,
                   const int& i_idx,
                   const std::vector<int>& neighbors,
                   const std::vector<int>& sec,
                   const float& rmin,
                   const float& rmax);

}  // namespace deepmd

// With b_pbc, wrap each fractional displacement component by at most one
// period. Supply explicit images for a general triclinic cutoff search.
// Within each type segment negative indices follow all valid neighbors.
void env_mat_a(std::vector<double>& values,
               std::vector<double>& deriv,
               std::vector<double>& rij,
               const std::vector<double>& posi,
               const int& ntypes,
               const std::vector<int>& type,
               const SimulationRegion<double>& region,
               const bool& b_pbc,
               const int& i_idx,
               const std::vector<int>& neighbors,
               const std::vector<int>& sec,
               const double& rmin,
               const double& rmax);

void env_mat_r(std::vector<double>& values,
               std::vector<double>& deriv,
               std::vector<double>& rij,
               const std::vector<double>& posi,
               const int& ntypes,
               const std::vector<int>& type,
               const SimulationRegion<double>& region,
               const bool& b_pbc,
               const int& i_idx,
               const std::vector<int>& neighbors,
               const std::vector<int>& sec,
               const double& rmin,
               const double& rmax);
