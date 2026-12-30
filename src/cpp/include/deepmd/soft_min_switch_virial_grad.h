// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

namespace deepmd {

// See soft_min_switch.h for the frame layout and derivative conventions.
template <typename FPTYPE>
void soft_min_switch_virial_grad_cpu(FPTYPE* grad_net,
                                     const FPTYPE* grad,
                                     const FPTYPE* sw_deriv,
                                     const FPTYPE* rij,
                                     const int* nlist,
                                     const int nloc,
                                     const int nnei);

}  // namespace deepmd
