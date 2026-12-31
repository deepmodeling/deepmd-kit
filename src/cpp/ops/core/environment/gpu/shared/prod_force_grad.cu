// SPDX-License-Identifier: LGPL-3.0-or-later
#include "device.h"
#include "prod_force_grad.h"
#include "utilities.h"

namespace {

template <int Components, typename T>
__global__ void force_grad(T* grad_net,
                           const T* grad,
                           const T* env_deriv,
                           const int* nlist,
                           int nloc,
                           int nnei,
                           int_64 count) {
  const int_64 a = int_64(blockIdx.x) * blockDim.x + threadIdx.x;
  if (a >= count) {
    return;
  }
  const int_64 slot = a / Components;
  const int_64 row = slot / nnei;
  const int j = nlist[slot];
  const int_64 owner = row / nloc * nloc + (j < nloc ? j : j % nloc);
  // The two endpoints of a periodic self edge have the same gradient.
  T delta[3];
#pragma unroll
  for (int d = 0; d < 3; ++d) {
    const T other = j < 0 ? T(0) : grad[owner * 3 + d];
    delta[d] = other - grad[row * 3 + d];
  }
  grad_net[a] = deepmd::dot3(delta, env_deriv + a * 3);
}

template <int Components, typename FPTYPE>
void assemble_force_grad(FPTYPE* grad_net,
                         const FPTYPE* grad,
                         const FPTYPE* env_deriv,
                         const int* nlist,
                         const int nloc,
                         const int nnei,
                         const int nframes) {
  DPErrcheck(gpuGetLastError());
  DPErrcheck(gpuDeviceSynchronize());
  const int_64 count = int_64(nframes) * nloc * nnei * Components;
  if (count == 0) {
    return;
  }
  force_grad<Components><<<(count + TPB - 1) / TPB, TPB>>>(
      grad_net, grad, env_deriv, nlist, nloc, nnei, count);
  DPErrcheck(gpuGetLastError());
  DPErrcheck(gpuDeviceSynchronize());
}

}  // namespace

namespace deepmd {

template <typename FPTYPE>
void prod_force_grad_a_gpu(FPTYPE* grad_net,
                           const FPTYPE* grad,
                           const FPTYPE* env_deriv,
                           const int* nlist,
                           const int nloc,
                           const int nnei,
                           const int nframes) {
  assemble_force_grad<4>(grad_net, grad, env_deriv, nlist, nloc, nnei, nframes);
}

template <typename FPTYPE>
void prod_force_grad_r_gpu(FPTYPE* grad_net,
                           const FPTYPE* grad,
                           const FPTYPE* env_deriv,
                           const int* nlist,
                           const int nloc,
                           const int nnei,
                           const int nframes) {
  assemble_force_grad<1>(grad_net, grad, env_deriv, nlist, nloc, nnei, nframes);
}

template void prod_force_grad_a_gpu<float>(float* grad_net,
                                           const float* grad,
                                           const float* env_deriv,
                                           const int* nlist,
                                           const int nloc,
                                           const int nnei,
                                           const int nframes);
template void prod_force_grad_a_gpu<double>(double* grad_net,
                                            const double* grad,
                                            const double* env_deriv,
                                            const int* nlist,
                                            const int nloc,
                                            const int nnei,
                                            const int nframes);
template void prod_force_grad_r_gpu<float>(float* grad_net,
                                           const float* grad,
                                           const float* env_deriv,
                                           const int* nlist,
                                           const int nloc,
                                           const int nnei,
                                           const int nframes);
template void prod_force_grad_r_gpu<double>(double* grad_net,
                                            const double* grad,
                                            const double* env_deriv,
                                            const int* nlist,
                                            const int nloc,
                                            const int nnei,
                                            const int nframes);
}  // namespace deepmd
