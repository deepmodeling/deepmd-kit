// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <cassert>

#include "region.h"
#include "utilities.h"

namespace deepmd {

// Coulomb constant in eV angstroms per squared elementary charge.
const double ElectrostaticConvertion = 14.39964535475696995031;

template <typename VALUETYPE>
struct EwaldParameters {
  VALUETYPE rcut = 6.0;
  VALUETYPE beta = 2;
  VALUETYPE spacing = 4;
};

// Compute the reciprocal Ewald sum for coord[N,3] in angstroms and charge[N]
// in elementary charges. beta is in inverse angstroms and spacing is in
// angstroms. The real-space cutoff rcut does not enter this sum. Return
// energy and a 3 x 3 virial in eV, and force[N,3] in eV per angstrom.
// The outputs must be distinct. Force and virial may reuse the input vectors.
template <typename VALUETYPE>
void ewald_recp(VALUETYPE& ener,
                std::vector<VALUETYPE>& force,
                std::vector<VALUETYPE>& virial,
                const std::vector<VALUETYPE>& coord,
                const std::vector<VALUETYPE>& charge,
                const deepmd::Region<VALUETYPE>& region,
                const EwaldParameters<VALUETYPE>& param);

}  // namespace deepmd
