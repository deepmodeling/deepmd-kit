// SPDX-License-Identifier: LGPL-3.0-or-later
#include "prod_virial_grad.h"

#include <algorithm>
#include <cstddef>

namespace {

template <int Components, typename T>
void assemble_virial_grad(T* grad_net,
                          const T* grad,
                          const T* env_deriv,
                          const T* rij,
                          const int* nlist,
                          int nloc,
                          int nnei) {
#pragma omp parallel for
  for (int i = 0; i < nloc; ++i) {
    for (int k = 0; k < nnei; ++k) {
      const std::size_t slot = std::size_t(i) * nnei + k;
      if (nlist[slot] < 0) {
        std::fill_n(grad_net + slot * Components, Components, T(0));
        continue;
      }
      for (int c = 0; c < Components; ++c) {
        const std::size_t a = slot * Components + c;
        T value = 0;
        // The contraction uses double products with a result in the input
        // precision.
        for (int d = 0; d < 9; ++d) {
          value += static_cast<double>(grad[d]) * rij[slot * 3 + d % 3] *
                   env_deriv[a * 3 + d / 3];
        }
        grad_net[a] = value;
      }
    }
  }
}

}  // namespace

template <typename FPTYPE>
void deepmd::prod_virial_grad_a_cpu(FPTYPE* grad_net,
                                    const FPTYPE* grad,
                                    const FPTYPE* env_deriv,
                                    const FPTYPE* rij,
                                    const int* nlist,
                                    const int nloc,
                                    const int nnei) {
  assemble_virial_grad<4>(grad_net, grad, env_deriv, rij, nlist, nloc, nnei);
}

template <typename FPTYPE>
void deepmd::prod_virial_grad_r_cpu(FPTYPE* grad_net,
                                    const FPTYPE* grad,
                                    const FPTYPE* env_deriv,
                                    const FPTYPE* rij,
                                    const int* nlist,
                                    const int nloc,
                                    const int nnei) {
  assemble_virial_grad<1>(grad_net, grad, env_deriv, rij, nlist, nloc, nnei);
}

template void deepmd::prod_virial_grad_a_cpu<double>(double* grad_net,
                                                     const double* grad,
                                                     const double* env_deriv,
                                                     const double* rij,
                                                     const int* nlist,
                                                     const int nloc,
                                                     const int nnei);

template void deepmd::prod_virial_grad_a_cpu<float>(float* grad_net,
                                                    const float* grad,
                                                    const float* env_deriv,
                                                    const float* rij,
                                                    const int* nlist,
                                                    const int nloc,
                                                    const int nnei);

template void deepmd::prod_virial_grad_r_cpu<double>(double* grad_net,
                                                     const double* grad,
                                                     const double* env_deriv,
                                                     const double* rij,
                                                     const int* nlist,
                                                     const int nloc,
                                                     const int nnei);

template void deepmd::prod_virial_grad_r_cpu<float>(float* grad_net,
                                                    const float* grad,
                                                    const float* env_deriv,
                                                    const float* rij,
                                                    const int* nlist,
                                                    const int nloc,
                                                    const int nnei);
