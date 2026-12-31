// SPDX-License-Identifier: LGPL-3.0-or-later
#include "prod_virial.h"

#include <algorithm>
#include <cstddef>

namespace {

template <int Components, typename T>
void assemble_virial(T* virial,
                     T* atom_virial,
                     const T* net_deriv,
                     const T* env_deriv,
                     const T* rij,
                     const int* nlist,
                     int nloc,
                     int nall,
                     int nnei) {
  std::fill_n(virial, 9, T(0));
  std::fill_n(atom_virial, std::size_t(nall) * 9, T(0));
#pragma omp parallel for
  for (int i = 0; i < nloc; ++i) {
    for (int k = 0; k < nnei; ++k) {
      const std::size_t slot = std::size_t(i) * nnei + k;
      const int j = nlist[slot];
      if (j < 0) {
        continue;
      }
      // Accumulate one outer product per edge before writing shared atoms.
      for (int d = 0; d < 9; ++d) {
        T value = 0;
        for (int c = 0; c < Components; ++c) {
          const std::size_t a = slot * Components + c;
          value +=
              net_deriv[a] * rij[slot * 3 + d % 3] * env_deriv[a * 3 + d / 3];
        }
#pragma omp atomic
        atom_virial[std::size_t(j) * 9 + d] += value;
      }
    }
  }
  for (int j = 0; j < nall; ++j) {
    for (int d = 0; d < 9; ++d) {
      virial[d] += atom_virial[std::size_t(j) * 9 + d];
    }
  }
}

}  // namespace

template <typename FPTYPE>
void deepmd::prod_virial_a_cpu(FPTYPE* virial,
                               FPTYPE* atom_virial,
                               const FPTYPE* net_deriv,
                               const FPTYPE* env_deriv,
                               const FPTYPE* rij,
                               const int* nlist,
                               const int nloc,
                               const int nall,
                               const int nnei) {
  assemble_virial<4>(virial, atom_virial, net_deriv, env_deriv, rij, nlist,
                     nloc, nall, nnei);
}

template <typename FPTYPE>
void deepmd::prod_virial_r_cpu(FPTYPE* virial,
                               FPTYPE* atom_virial,
                               const FPTYPE* net_deriv,
                               const FPTYPE* env_deriv,
                               const FPTYPE* rij,
                               const int* nlist,
                               const int nloc,
                               const int nall,
                               const int nnei) {
  assemble_virial<1>(virial, atom_virial, net_deriv, env_deriv, rij, nlist,
                     nloc, nall, nnei);
}

template void deepmd::prod_virial_a_cpu<double>(double* virial,
                                                double* atom_virial,
                                                const double* net_deriv,
                                                const double* env_deriv,
                                                const double* rij,
                                                const int* nlist,
                                                const int nloc,
                                                const int nall,
                                                const int nnei);

template void deepmd::prod_virial_a_cpu<float>(float* virial,
                                               float* atom_virial,
                                               const float* net_deriv,
                                               const float* env_deriv,
                                               const float* rij,
                                               const int* nlist,
                                               const int nloc,
                                               const int nall,
                                               const int nnei);

template void deepmd::prod_virial_r_cpu<double>(double* virial,
                                                double* atom_virial,
                                                const double* net_deriv,
                                                const double* env_deriv,
                                                const double* rij,
                                                const int* nlist,
                                                const int nloc,
                                                const int nall,
                                                const int nnei);

template void deepmd::prod_virial_r_cpu<float>(float* virial,
                                               float* atom_virial,
                                               const float* net_deriv,
                                               const float* env_deriv,
                                               const float* rij,
                                               const int* nlist,
                                               const int nloc,
                                               const int nall,
                                               const int nnei);
