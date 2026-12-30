// SPDX-License-Identifier: LGPL-3.0-or-later
#include "device.h"
#include "prod_force_grad.h"

namespace {

template <typename FPTYPE>
__device__ inline FPTYPE dev_dot(const FPTYPE* arr1, const FPTYPE* arr2) {
  return arr1[0] * arr2[0] + arr1[1] * arr2[1] + arr1[2] * arr2[2];
}

template <typename FPTYPE>
__global__ void force_grad_wrt_center_atom(FPTYPE* grad_net,
                                           const FPTYPE* grad,
                                           const FPTYPE* env_deriv,
                                           const int ndescrpt) {
  __shared__ FPTYPE grad_one[3];
  int_64 center_idx = blockIdx.x;
  unsigned int tid = threadIdx.x;
  if (tid < 3) {
    grad_one[tid] = grad[center_idx * 3 + tid];
  }
  __syncthreads();
  unsigned int descrpt_idx = blockIdx.y * blockDim.x + tid;
  if (descrpt_idx < ndescrpt) {
    grad_net[center_idx * ndescrpt + descrpt_idx] -= dev_dot(
        grad_one, env_deriv + center_idx * ndescrpt * 3 + descrpt_idx * 3);
  }
}

template <int Components, typename T>
__global__ void force_grad_wrt_neighbors(T* grad_net,
                                         const T* grad,
                                         const T* env_deriv,
                                         const int* nlist,
                                         int nloc,
                                         int nnei,
                                         int nframes) {
  const int_64 row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= int_64(nframes) * nloc) {
    return;
  }
  const int_64 slot = row * nnei + blockIdx.y;
  int j = nlist[slot];
  if (j < 0) {
    return;
  }
  if (j >= nloc) {
    j %= nloc;
  }
  const int_64 a = slot * Components + threadIdx.y;
  const int_64 neighbor = row / nloc * nloc + j;
  grad_net[a] += dev_dot(grad + neighbor * 3, env_deriv + a * 3);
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
  const int ndescrpt = nnei * Components;
  const size_t output_size =
      sizeof(FPTYPE) * static_cast<size_t>(nframes) * nloc * ndescrpt;
  if (output_size == 0) {
    return;
  }
  DPErrcheck(gpuMemset(grad_net, 0, output_size));
  const int nblock = (ndescrpt + TPB - 1) / TPB;
  dim3 block_grid(nframes * nloc, nblock);
  dim3 thread_grid(TPB, 1);
  force_grad_wrt_center_atom<<<block_grid, thread_grid>>>(grad_net, grad,
                                                          env_deriv, ndescrpt);
  DPErrcheck(gpuGetLastError());
  DPErrcheck(gpuDeviceSynchronize());

  constexpr int threads = 128;
  const dim3 grid((nframes * nloc + threads - 1) / threads, nnei);
  const dim3 block(threads, Components);
  force_grad_wrt_neighbors<Components>
      <<<grid, block>>>(grad_net, grad, env_deriv, nlist, nloc, nnei, nframes);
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
