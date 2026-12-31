// SPDX-License-Identifier: LGPL-3.0-or-later
#include "device.h"
#include "prod_virial_grad.h"

namespace {

template <int Components, typename T>
__global__ void virial_grad_wrt_neighbors(T* grad_net,
                                          const T* grad,
                                          const T* env_deriv,
                                          const T* rij,
                                          const int* nlist,
                                          int_64 count) {
  __shared__ T frame_grad[9];
  if (threadIdx.x < 9) {
    frame_grad[threadIdx.x] = grad[threadIdx.x];
  }
  __syncthreads();
  const int_64 a = int_64(blockIdx.x) * blockDim.x + threadIdx.x;
  if (a >= count) {
    return;
  }
  const int_64 slot = a / Components;
  if (nlist[slot] < 0) {
    grad_net[a] = 0;
    return;
  }
  T value = 0;
  for (int d = 0; d < 9; ++d) {
    const T product = rij[slot * 3 + d % 3] * env_deriv[a * 3 + d / 3];
    value += frame_grad[d] * product;
  }
  grad_net[a] = value;
}

template <int Components, typename FPTYPE>
void assemble_virial_grad(FPTYPE* grad_net,
                          const FPTYPE* grad,
                          const FPTYPE* env_deriv,
                          const FPTYPE* rij,
                          const int* nlist,
                          const int nloc,
                          const int nnei) {
  DPErrcheck(gpuGetLastError());
  DPErrcheck(gpuDeviceSynchronize());
  const int_64 count = int_64(nloc) * nnei * Components;
  if (count == 0) {
    return;
  }
  virial_grad_wrt_neighbors<Components><<<(count + TPB - 1) / TPB, TPB>>>(
      grad_net, grad, env_deriv, rij, nlist, count);
  DPErrcheck(gpuGetLastError());
  DPErrcheck(gpuDeviceSynchronize());
}

}  // namespace

namespace deepmd {

template <typename FPTYPE>
void prod_virial_grad_a_gpu(FPTYPE* grad_net,
                            const FPTYPE* grad,
                            const FPTYPE* env_deriv,
                            const FPTYPE* rij,
                            const int* nlist,
                            const int nloc,
                            const int nnei) {
  assemble_virial_grad<4>(grad_net, grad, env_deriv, rij, nlist, nloc, nnei);
}

template <typename FPTYPE>
void prod_virial_grad_r_gpu(FPTYPE* grad_net,
                            const FPTYPE* grad,
                            const FPTYPE* env_deriv,
                            const FPTYPE* rij,
                            const int* nlist,
                            const int nloc,
                            const int nnei) {
  assemble_virial_grad<1>(grad_net, grad, env_deriv, rij, nlist, nloc, nnei);
}

template void prod_virial_grad_a_gpu<float>(float* grad_net,
                                            const float* grad,
                                            const float* env_deriv,
                                            const float* rij,
                                            const int* nlist,
                                            const int nloc,
                                            const int nnei);
template void prod_virial_grad_a_gpu<double>(double* grad_net,
                                             const double* grad,
                                             const double* env_deriv,
                                             const double* rij,
                                             const int* nlist,
                                             const int nloc,
                                             const int nnei);
template void prod_virial_grad_r_gpu<float>(float* grad_net,
                                            const float* grad,
                                            const float* env_deriv,
                                            const float* rij,
                                            const int* nlist,
                                            const int nloc,
                                            const int nnei);
template void prod_virial_grad_r_gpu<double>(double* grad_net,
                                             const double* grad,
                                             const double* env_deriv,
                                             const double* rij,
                                             const int* nlist,
                                             const int nloc,
                                             const int nnei);
}  // namespace deepmd
