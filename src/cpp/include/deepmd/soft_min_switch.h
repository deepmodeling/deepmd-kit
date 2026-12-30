// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

namespace deepmd {

// For one frame, nlist[nloc,nnei] identifies neighbors. Negative indices
// mark padding. Each rij[nloc,nnei,3] vector points from center to neighbor.
// sw_value[nloc] is the switch at the mean distance weighted by exp(-r/alpha).
// sw_deriv[nloc,nnei,3] differentiates it with respect to each displacement.
// Rows without neighbors have zero values and derivatives.
//
// The force and virial contractions take du[nloc], the energy derivative
// with respect to sw_value. They produce force[nall,3] or a 3 x 3 frame
// virial and atom_virial[nall,3,3], including ghosts. Both reverse passes
// return grad_net[nloc], the gradient with respect to du. The force pass
// reads grad[nloc,3] with image j mapped to j % nloc. The virial pass reads
// only the 3 x 3 frame gradient.
template <typename FPTYPE>
void soft_min_switch_cpu(FPTYPE* sw_value,
                         FPTYPE* sw_deriv,
                         const FPTYPE* rij,
                         const int* nlist,
                         const int& nloc,
                         const int& nnei,
                         const FPTYPE& alpha,
                         const FPTYPE& rmin,
                         const FPTYPE& rmax);

}  // namespace deepmd
