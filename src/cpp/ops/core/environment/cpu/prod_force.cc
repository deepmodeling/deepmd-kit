// SPDX-License-Identifier: LGPL-3.0-or-later
#include "prod_force.h"

#include <algorithm>
#include <cstddef>

namespace {

template <int Components, typename T>
void assemble_force(T* force,
                    const T* net_deriv,
                    const T* env_deriv,
                    const int* nlist,
                    int nloc,
                    int nall,
                    int nnei,
                    int nframes,
                    int thread_nloc,
                    int thread_start_index) {
  const std::size_t width = std::size_t(nnei) * Components;
  std::fill_n(force, std::size_t(nframes) * nall * 3, T(0));
  const std::size_t start = std::size_t(nframes) * thread_start_index;
  const std::size_t end = start + std::size_t(nframes) * thread_nloc;
  for (std::size_t row = start; row < end; ++row) {
    T* frame = force + (row / nloc) * nall * 3;
    T* center = frame + (row % nloc) * 3;
    // The center and neighbor derivatives have opposite signs. Ghost
    // contributions stay on their own atoms until the caller reduces them.
    for (std::size_t a = row * width; a < (row + 1) * width; ++a) {
      for (int d = 0; d < 3; ++d) {
        center[d] -= net_deriv[a] * env_deriv[a * 3 + d];
      }
    }
    for (int k = 0; k < nnei; ++k) {
      const std::size_t slot = row * nnei + k;
      const int j = nlist[slot];
      if (j < 0) {
        continue;
      }
      for (int c = 0; c < Components; ++c) {
        const std::size_t a = slot * Components + c;
        for (int d = 0; d < 3; ++d) {
          frame[std::size_t(j) * 3 + d] += net_deriv[a] * env_deriv[a * 3 + d];
        }
      }
    }
  }
}

}  // namespace

template <typename FPTYPE>
void deepmd::prod_force_a_cpu(FPTYPE* force,
                              const FPTYPE* net_deriv,
                              const FPTYPE* env_deriv,
                              const int* nlist,
                              const int nloc,
                              const int nall,
                              const int nnei,
                              const int nframes,
                              const int thread_nloc,
                              const int thread_start_index) {
  assemble_force<4>(force, net_deriv, env_deriv, nlist, nloc, nall, nnei,
                    nframes, thread_nloc, thread_start_index);
}

template <typename FPTYPE>
void deepmd::prod_force_a_cpu(FPTYPE* force,
                              const FPTYPE* net_deriv,
                              const FPTYPE* env_deriv,
                              const int* nlist,
                              const int nloc,
                              const int nall,
                              const int nnei,
                              const int nframes) {
  assemble_force<4>(force, net_deriv, env_deriv, nlist, nloc, nall, nnei,
                    nframes, nloc, 0);
}

template <typename FPTYPE>
void deepmd::prod_force_r_cpu(FPTYPE* force,
                              const FPTYPE* net_deriv,
                              const FPTYPE* env_deriv,
                              const int* nlist,
                              const int nloc,
                              const int nall,
                              const int nnei,
                              const int nframes) {
  assemble_force<1>(force, net_deriv, env_deriv, nlist, nloc, nall, nnei,
                    nframes, nloc, 0);
}

template void deepmd::prod_force_a_cpu<double>(double* force,
                                               const double* net_deriv,
                                               const double* env_deriv,
                                               const int* nlist,
                                               const int nloc,
                                               const int nall,
                                               const int nnei,
                                               const int nframes,
                                               const int thread_nloc,
                                               const int thread_start_index);

template void deepmd::prod_force_a_cpu<float>(float* force,
                                              const float* net_deriv,
                                              const float* env_deriv,
                                              const int* nlist,
                                              const int nloc,
                                              const int nall,
                                              const int nnei,
                                              const int nframes,
                                              const int thread_nloc,
                                              const int thread_start_index);

template void deepmd::prod_force_a_cpu<double>(double* force,
                                               const double* net_deriv,
                                               const double* env_deriv,
                                               const int* nlist,
                                               const int nloc,
                                               const int nall,
                                               const int nnei,
                                               const int nframes);

template void deepmd::prod_force_a_cpu<float>(float* force,
                                              const float* net_deriv,
                                              const float* env_deriv,
                                              const int* nlist,
                                              const int nloc,
                                              const int nall,
                                              const int nnei,
                                              const int nframes);

template void deepmd::prod_force_r_cpu<double>(double* force,
                                               const double* net_deriv,
                                               const double* env_deriv,
                                               const int* nlist,
                                               const int nloc,
                                               const int nall,
                                               const int nnei,
                                               const int nframes);

template void deepmd::prod_force_r_cpu<float>(float* force,
                                              const float* net_deriv,
                                              const float* env_deriv,
                                              const int* nlist,
                                              const int nloc,
                                              const int nall,
                                              const int nnei,
                                              const int nframes);
