// SPDX-License-Identifier: LGPL-3.0-or-later
#include "gelu.h"

#include "activation/gelu_math.h"

template <typename FPTYPE>
void deepmd::gelu_cpu(FPTYPE* out, const FPTYPE* xx, const int_64 size) {
#pragma omp parallel for
  for (int_64 ii = 0; ii < size; ii++) {
    out[ii] = deepmd::activation::gelu(xx[ii]);
  }
}

template <typename FPTYPE>
void deepmd::gelu_grad_cpu(FPTYPE* out,
                           const FPTYPE* xx,
                           const FPTYPE* dy,
                           const int_64 size) {
#pragma omp parallel for
  for (int_64 ii = 0; ii < size; ii++) {
    out[ii] = deepmd::activation::gelu_grad(xx[ii], dy[ii]);
  }
}

template <typename FPTYPE>
void deepmd::gelu_grad_grad_cpu(FPTYPE* out,
                                const FPTYPE* xx,
                                const FPTYPE* dy,
                                const FPTYPE* dy_2,
                                const int_64 size) {
#pragma omp parallel for
  for (int_64 ii = 0; ii < size; ii++) {
    out[ii] = deepmd::activation::gelu_grad_grad(xx[ii], dy[ii], dy_2[ii]);
  }
}

template void deepmd::gelu_cpu<float>(float* out,
                                      const float* x,
                                      const int_64 size);
template void deepmd::gelu_cpu<double>(double* out,
                                       const double* x,
                                       const int_64 size);
template void deepmd::gelu_grad_cpu<float>(float* out,
                                           const float* x,
                                           const float* dy,
                                           const int_64 size);
template void deepmd::gelu_grad_cpu<double>(double* out,
                                            const double* x,
                                            const double* dy,
                                            const int_64 size);
template void deepmd::gelu_grad_grad_cpu<float>(float* out,
                                                const float* x,
                                                const float* dy,
                                                const float* dy_2,
                                                const int_64 size);
template void deepmd::gelu_grad_grad_cpu<double>(double* out,
                                                 const double* x,
                                                 const double* dy,
                                                 const double* dy_2,
                                                 const int_64 size);
