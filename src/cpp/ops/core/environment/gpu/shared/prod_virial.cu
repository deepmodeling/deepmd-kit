// SPDX-License-Identifier: LGPL-3.0-or-later
#include "device.h"
#include "prod_virial.h"

namespace {

template <typename FPTYPE, int THREADS_PER_BLOCK>
__global__ void atom_virial_reduction(FPTYPE* virial,
                                      const FPTYPE* atom_virial,
                                      const int nall) {
  unsigned int bid = blockIdx.x;
  unsigned int tid = threadIdx.x;
  __shared__ FPTYPE data[THREADS_PER_BLOCK];
  data[tid] = (FPTYPE)0.;
  for (int_64 ii = tid; ii < nall; ii += THREADS_PER_BLOCK) {
    data[tid] += atom_virial[ii * 9 + bid];
  }
  __syncthreads();
  // Reduce the block partial sums in shared memory.
  for (int ii = THREADS_PER_BLOCK >> 1; ii > 0; ii >>= 1) {
    if (tid < ii) {
      data[tid] += data[tid + ii];
    }
    __syncthreads();
  }
  if (tid == 0) {
    virial[bid] = data[0];
  }
}

template <int Components, typename T>
__global__ void virial_deriv_wrt_neighbors(T* atom_virial,
                                           const T* net_deriv,
                                           const T* in_deriv,
                                           const T* rij,
                                           const int* nlist,
                                           int nnei) {
  const int k = blockIdx.y * blockDim.x + threadIdx.x;
  if (k >= nnei) {
    return;
  }
  const int_64 slot = int_64(blockIdx.x) * nnei + k;
  const int j = nlist[slot];
  if (j < 0) {
    return;
  }
  // The row and column of each virial component select the force and
  // displacement directions, respectively.
  const int d = threadIdx.y;
  T contribution = 0;
  for (int c = 0; c < Components; ++c) {
    const int_64 a = slot * Components + c;
    contribution +=
        net_deriv[a] * rij[slot * 3 + d % 3] * in_deriv[a * 3 + d / 3];
  }
  atomicAdd(atom_virial + int_64(j) * 9 + d, contribution);
}

template <int Components, typename FPTYPE>
void assemble_virial(FPTYPE* virial,
                     FPTYPE* atom_virial,
                     const FPTYPE* net_deriv,
                     const FPTYPE* in_deriv,
                     const FPTYPE* rij,
                     const int* nlist,
                     const int nloc,
                     const int nall,
                     const int nnei) {
  DPErrcheck(gpuGetLastError());
  DPErrcheck(gpuDeviceSynchronize());
  DPErrcheck(gpuMemset(virial, 0, sizeof(FPTYPE) * 9));
  if (nall > 0) {
    DPErrcheck(gpuMemset(atom_virial, 0, sizeof(FPTYPE) * 9 * nall));
  }
  if (nloc == 0 || nnei == 0) {
    return;
  }

  constexpr int LEN = 16;
  int nblock = (nnei + LEN - 1) / LEN;
  dim3 block_grid(nloc, nblock);
  dim3 thread_grid(LEN, 9);
  virial_deriv_wrt_neighbors<Components><<<block_grid, thread_grid>>>(
      atom_virial, net_deriv, in_deriv, rij, nlist, nnei);
  DPErrcheck(gpuGetLastError());
  DPErrcheck(gpuDeviceSynchronize());
  atom_virial_reduction<FPTYPE, TPB><<<9, TPB>>>(virial, atom_virial, nall);
  DPErrcheck(gpuGetLastError());
  DPErrcheck(gpuDeviceSynchronize());
}

}  // namespace

namespace deepmd {

template <typename FPTYPE>
void prod_virial_a_gpu(FPTYPE* virial,
                       FPTYPE* atom_virial,
                       const FPTYPE* net_deriv,
                       const FPTYPE* in_deriv,
                       const FPTYPE* rij,
                       const int* nlist,
                       const int nloc,
                       const int nall,
                       const int nnei) {
  assemble_virial<4>(virial, atom_virial, net_deriv, in_deriv, rij, nlist, nloc,
                     nall, nnei);
}

template <typename FPTYPE>
void prod_virial_r_gpu(FPTYPE* virial,
                       FPTYPE* atom_virial,
                       const FPTYPE* net_deriv,
                       const FPTYPE* in_deriv,
                       const FPTYPE* rij,
                       const int* nlist,
                       const int nloc,
                       const int nall,
                       const int nnei) {
  assemble_virial<1>(virial, atom_virial, net_deriv, in_deriv, rij, nlist, nloc,
                     nall, nnei);
}

template void prod_virial_a_gpu<float>(float* virial,
                                       float* atom_virial,
                                       const float* net_deriv,
                                       const float* in_deriv,
                                       const float* rij,
                                       const int* nlist,
                                       const int nloc,
                                       const int nall,
                                       const int nnei);
template void prod_virial_a_gpu<double>(double* virial,
                                        double* atom_virial,
                                        const double* net_deriv,
                                        const double* in_deriv,
                                        const double* rij,
                                        const int* nlist,
                                        const int nloc,
                                        const int nall,
                                        const int nnei);
template void prod_virial_r_gpu<float>(float* virial,
                                       float* atom_virial,
                                       const float* net_deriv,
                                       const float* in_deriv,
                                       const float* rij,
                                       const int* nlist,
                                       const int nloc,
                                       const int nall,
                                       const int nnei);
template void prod_virial_r_gpu<double>(double* virial,
                                        double* atom_virial,
                                        const double* net_deriv,
                                        const double* in_deriv,
                                        const double* rij,
                                        const int* nlist,
                                        const int nloc,
                                        const int nall,
                                        const int nnei);
}  // namespace deepmd
