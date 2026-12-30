// SPDX-License-Identifier: LGPL-3.0-or-later
#include "soft_min_switch_force_grad.h"

#include <algorithm>

template <typename FPTYPE>
void deepmd::soft_min_switch_force_grad_cpu(FPTYPE* grad_net,
                                            const FPTYPE* grad,
                                            const FPTYPE* sw_deriv,
                                            const int* nlist,
                                            const int nloc,
                                            const int nnei) {
  std::fill_n(grad_net, nloc, FPTYPE(0));
  for (int i = 0; i < nloc; ++i) {
    for (int slot = i * nnei; slot < (i + 1) * nnei; ++slot) {
      const int j = nlist[slot];
      if (j < 0) {
        continue;
      }
      const FPTYPE* deriv = sw_deriv + 3 * slot;
      const int owner = j >= nloc ? j % nloc : j;
      for (int d = 0; d < 3; ++d) {
        grad_net[i] += grad[3 * i + d] * deriv[d];
      }
      for (int d = 0; d < 3; ++d) {
        grad_net[i] -= grad[3 * owner + d] * deriv[d];
      }
    }
  }
}

template void deepmd::soft_min_switch_force_grad_cpu<double>(
    double* grad_net,
    const double* grad,
    const double* sw_deriv,
    const int* nlist,
    const int nloc,
    const int nnei);

template void deepmd::soft_min_switch_force_grad_cpu<float>(
    float* grad_net,
    const float* grad,
    const float* sw_deriv,
    const int* nlist,
    const int nloc,
    const int nnei);
