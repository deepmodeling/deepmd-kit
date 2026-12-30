// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

namespace deepmd {

// See soft_min_switch.h for the frame layout and derivative conventions.
template <typename FPTYPE>
void soft_min_switch_force_cpu(FPTYPE* force,
                               const FPTYPE* du,
                               const FPTYPE* sw_deriv,
                               const int* nlist,
                               const int nloc,
                               const int nall,
                               const int nnei);

}  // namespace deepmd
