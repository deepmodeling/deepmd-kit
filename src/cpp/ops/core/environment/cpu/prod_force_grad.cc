// SPDX-License-Identifier: LGPL-3.0-or-later
#include "prod_force_grad.h"

#include <cstddef>
#include <cstdint>

#include "utilities.h"

namespace {

template <int Components, typename T>
void assemble_force_grad(T* grad_net,
                         const T* grad,
                         const T* env_deriv,
                         const int* nlist,
                         int nloc,
                         int nnei,
                         int nframes) {
  const std::int64_t rows = std::int64_t(nframes) * nloc;
#pragma omp parallel for
  for (std::int64_t row = 0; row < rows; ++row) {
    // Periodic copies repeat the local order. Subtract before contracting
    // so a site's own image contributes exactly zero in every component.
    const T* frame = grad + (row / nloc) * nloc * 3;
    for (int k = 0; k < nnei; ++k) {
      const std::size_t slot = row * nnei + k;
      const int j = nlist[slot];
      const int owner = j < nloc ? j : j % nloc;
      T delta[3];
      for (int d = 0; d < 3; ++d) {
        const T other = j < 0 ? T(0) : frame[std::size_t(owner) * 3 + d];
        delta[d] = other - grad[row * 3 + d];
      }
      for (int c = 0; c < Components; ++c) {
        const std::size_t a = slot * Components + c;
        grad_net[a] = deepmd::dot3(delta, env_deriv + a * 3);
      }
    }
  }
}

}  // namespace

template <typename FPTYPE>
void deepmd::prod_force_grad_a_cpu(FPTYPE* grad_net,
                                   const FPTYPE* grad,
                                   const FPTYPE* env_deriv,
                                   const int* nlist,
                                   const int nloc,
                                   const int nnei,
                                   const int nframes) {
  assemble_force_grad<4>(grad_net, grad, env_deriv, nlist, nloc, nnei, nframes);
}

template <typename FPTYPE>
void deepmd::prod_force_grad_r_cpu(FPTYPE* grad_net,
                                   const FPTYPE* grad,
                                   const FPTYPE* env_deriv,
                                   const int* nlist,
                                   const int nloc,
                                   const int nnei,
                                   const int nframes) {
  assemble_force_grad<1>(grad_net, grad, env_deriv, nlist, nloc, nnei, nframes);
}

template void deepmd::prod_force_grad_a_cpu<double>(double* grad_net,
                                                    const double* grad,
                                                    const double* env_deriv,
                                                    const int* nlist,
                                                    const int nloc,
                                                    const int nnei,
                                                    const int nframes);

template void deepmd::prod_force_grad_a_cpu<float>(float* grad_net,
                                                   const float* grad,
                                                   const float* env_deriv,
                                                   const int* nlist,
                                                   const int nloc,
                                                   const int nnei,
                                                   const int nframes);

template void deepmd::prod_force_grad_r_cpu<double>(double* grad_net,
                                                    const double* grad,
                                                    const double* env_deriv,
                                                    const int* nlist,
                                                    const int nloc,
                                                    const int nnei,
                                                    const int nframes);

template void deepmd::prod_force_grad_r_cpu<float>(float* grad_net,
                                                   const float* grad,
                                                   const float* env_deriv,
                                                   const int* nlist,
                                                   const int nloc,
                                                   const int nnei,
                                                   const int nframes);
