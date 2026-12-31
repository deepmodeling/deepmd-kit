// SPDX-License-Identifier: LGPL-3.0-or-later
#include "soft_min_switch_force.h"

#include <algorithm>
#include <cstddef>

template <typename FPTYPE>
void deepmd::soft_min_switch_force_cpu(FPTYPE* force,
                                       const FPTYPE* du,
                                       const FPTYPE* sw_deriv,
                                       const int* nlist,
                                       const int nloc,
                                       const int nall,
                                       const int nnei) {
  std::fill_n(force, 3 * std::size_t(nall), FPTYPE(0));
  for (int i = 0; i < nloc; ++i) {
    const std::size_t end = std::size_t(i + 1) * nnei;
    for (std::size_t slot = end - nnei; slot < end; ++slot) {
      const int j = nlist[slot];
      if (j < 0) {
        continue;
      }
      const FPTYPE* deriv = sw_deriv + 3 * slot;
      for (int d = 0; d < 3; ++d) {
        const FPTYPE contribution = du[i] * deriv[d];
        force[3 * std::size_t(i) + d] += contribution;
        force[3 * std::size_t(j) + d] -= contribution;
      }
    }
  }
}

template void deepmd::soft_min_switch_force_cpu<double>(double* force,
                                                        const double* du,
                                                        const double* sw_deriv,
                                                        const int* nlist,
                                                        const int nloc,
                                                        const int nall,
                                                        const int nnei);

template void deepmd::soft_min_switch_force_cpu<float>(float* force,
                                                       const float* du,
                                                       const float* sw_deriv,
                                                       const int* nlist,
                                                       const int nloc,
                                                       const int nall,
                                                       const int nnei);
