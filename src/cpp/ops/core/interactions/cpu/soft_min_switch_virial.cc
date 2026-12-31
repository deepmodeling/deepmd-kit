// SPDX-License-Identifier: LGPL-3.0-or-later
#include "soft_min_switch_virial.h"

#include <algorithm>
#include <cstddef>

template <typename FPTYPE>
void deepmd::soft_min_switch_virial_cpu(FPTYPE* virial,
                                        FPTYPE* atom_virial,
                                        const FPTYPE* du,
                                        const FPTYPE* sw_deriv,
                                        const FPTYPE* rij,
                                        const int* nlist,
                                        const int nloc,
                                        const int nall,
                                        const int nnei) {
  std::fill_n(virial, 9, FPTYPE(0));
  std::fill_n(atom_virial, 9 * std::size_t(nall), FPTYPE(0));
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
          const FPTYPE contribution = du[i] * deriv[d] * rij[3 * slot + k];
          virial[3 * d + k] -= contribution;
          atom_virial[9 * std::size_t(j) + 3 * d + k] -= contribution;
        }
      }
    }
  }
}

template void deepmd::soft_min_switch_virial_cpu<double>(double* virial,
                                                         double* atom_virial,
                                                         const double* du,
                                                         const double* sw_deriv,
                                                         const double* rij,
                                                         const int* nlist,
                                                         const int nloc,
                                                         const int nall,
                                                         const int nnei);

template void deepmd::soft_min_switch_virial_cpu<float>(float* virial,
                                                        float* atom_virial,
                                                        const float* du,
                                                        const float* sw_deriv,
                                                        const float* rij,
                                                        const int* nlist,
                                                        const int nloc,
                                                        const int nall,
                                                        const int nnei);
