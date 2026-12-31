// SPDX-License-Identifier: LGPL-3.0-or-later
#include "soft_min_switch_virial_grad.h"

#include <algorithm>
#include <cstddef>

template <typename FPTYPE>
void deepmd::soft_min_switch_virial_grad_cpu(FPTYPE* grad_net,
                                             const FPTYPE* grad,
                                             const FPTYPE* sw_deriv,
                                             const FPTYPE* rij,
                                             const int* nlist,
                                             const int nloc,
                                             const int nnei) {
  std::fill_n(grad_net, nloc, FPTYPE(0));
  for (int i = 0; i < nloc; ++i) {
    const std::size_t end = std::size_t(i + 1) * nnei;
    for (std::size_t slot = end - nnei; slot < end; ++slot) {
      const int j = nlist[slot];
      if (j < 0) {
        continue;
      }
      const FPTYPE* deriv = sw_deriv + 3 * slot;
      for (int d = 0; d < 3; ++d) {
        for (int k = 0; k < 3; ++k) {
          grad_net[i] -= grad[3 * d + k] * deriv[d] * rij[3 * slot + k];
        }
      }
    }
  }
}

template void deepmd::soft_min_switch_virial_grad_cpu<double>(
    double* grad_net,
    const double* grad,
    const double* sw_deriv,
    const double* rij,
    const int* nlist,
    const int nloc,
    const int nnei);

template void deepmd::soft_min_switch_virial_grad_cpu<float>(
    float* grad_net,
    const float* grad,
    const float* sw_deriv,
    const float* rij,
    const int* nlist,
    const int nloc,
    const int nnei);
