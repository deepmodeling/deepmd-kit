// SPDX-License-Identifier: LGPL-3.0-or-later
#include "prod_force_grad.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace {

template <int Components, typename T>
void assemble_force_grad(T* grad_net,
                         const T* grad,
                         const T* env_deriv,
                         const int* nlist,
                         int nloc,
                         int nnei,
                         int nframes) {
  const std::size_t width = std::size_t(nnei) * Components;
  const std::int64_t rows = std::int64_t(nframes) * nloc;
#pragma omp parallel for
  for (std::int64_t row = 0; row < rows; ++row) {
    const std::size_t offset = row * width;
    for (std::size_t a = offset; a < offset + width; ++a) {
      T value = 0;
      for (int d = 0; d < 3; ++d) {
        value -= grad[row * 3 + d] * env_deriv[a * 3 + d];
      }
      grad_net[a] = value;
    }

    // The incoming force gradient contains only local atoms. Periodic
    // copies repeat the local atom order within each frame.
    const T* frame = grad + (row / nloc) * nloc * 3;
    for (int k = 0; k < nnei; ++k) {
      const std::size_t slot = row * nnei + k;
      int j = nlist[slot];
      if (j < 0) {
        continue;
      }
      if (j >= nloc) {
        j %= nloc;
      }
      for (int c = 0; c < Components; ++c) {
        const std::size_t a = slot * Components + c;
        for (int d = 0; d < 3; ++d) {
          grad_net[a] += frame[std::size_t(j) * 3 + d] * env_deriv[a * 3 + d];
        }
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
