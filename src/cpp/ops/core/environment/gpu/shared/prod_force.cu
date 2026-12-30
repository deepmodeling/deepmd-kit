// SPDX-License-Identifier: LGPL-3.0-or-later
#include "device.h"
#include "prod_force.h"

namespace {

template <typename FPTYPE, int THREADS_PER_BLOCK>
__global__ void force_deriv_wrt_center_atom(FPTYPE* force,
                                            const FPTYPE* net_deriv,
                                            const FPTYPE* in_deriv,
                                            const int ndescrpt,
                                            const int nloc,
                                            const int nall) {
  __shared__ FPTYPE data[THREADS_PER_BLOCK * 3];
  int_64 bid = blockIdx.x;
  unsigned int tid = threadIdx.x;
  for (int ii = tid; ii < THREADS_PER_BLOCK * 3; ii += THREADS_PER_BLOCK) {
    data[ii] = (FPTYPE)0.;
  }
  for (int ii = tid; ii < ndescrpt; ii += THREADS_PER_BLOCK) {
    for (int jj = 0; jj < 3; jj++) {
      data[jj * THREADS_PER_BLOCK + tid] +=
          net_deriv[bid * ndescrpt + ii] *
          in_deriv[bid * ndescrpt * 3 + ii * 3 + jj];
    }
  }
  __syncthreads();
  // Reduce the block partial sums in shared memory.
  for (int ii = THREADS_PER_BLOCK >> 1; ii > 0; ii >>= 1) {
    if (tid < ii) {
      for (int jj = 0; jj < 3; jj++) {
        data[jj * THREADS_PER_BLOCK + tid] +=
            data[jj * THREADS_PER_BLOCK + tid + ii];
      }
    }
    __syncthreads();
  }
  const int_64 kk = bid / nloc;  // frame index
  const int_64 ll = bid % nloc;  // atom index
  const int_64 i_idx_nall = kk * nall + ll;
  if (tid == 0) {
    force[i_idx_nall * 3 + 0] -= data[THREADS_PER_BLOCK * 0];
    force[i_idx_nall * 3 + 1] -= data[THREADS_PER_BLOCK * 1];
    force[i_idx_nall * 3 + 2] -= data[THREADS_PER_BLOCK * 2];
  }
}

template <int Components, typename T>
__global__ void force_deriv_wrt_neighbors(T* force,
                                          const T* net_deriv,
                                          const T* in_deriv,
                                          const int* nlist,
                                          int nloc,
                                          int nall,
                                          int nnei) {
  const int_64 row = blockIdx.x;
  const int k = blockIdx.y * blockDim.x + threadIdx.x;
  const int d = threadIdx.y;
  if (k >= nnei) {
    return;
  }
  const int_64 slot = row * nnei + k;
  const int j = nlist[slot];
  if (j < 0) {
    return;
  }
  T contribution = 0;
  for (int c = 0; c < Components; ++c) {
    const int_64 a = slot * Components + c;
    contribution += net_deriv[a] * in_deriv[a * 3 + d];
  }
  atomicAdd(force + ((row / nloc) * nall + j) * 3 + d, contribution);
}

template <int Components, typename FPTYPE>
void assemble_force(FPTYPE* force,
                    const FPTYPE* net_deriv,
                    const FPTYPE* in_deriv,
                    const int* nlist,
                    const int nloc,
                    const int nall,
                    const int nnei,
                    const int nframes) {
  DPErrcheck(gpuGetLastError());
  DPErrcheck(gpuDeviceSynchronize());
  const int ndescrpt = nnei * Components;
  const size_t output_size =
      sizeof(FPTYPE) * static_cast<size_t>(nframes) * nall * 3;
  if (output_size > 0) {
    DPErrcheck(gpuMemset(force, 0, output_size));
  }
  if (nframes == 0 || nloc == 0 || nnei == 0) {
    return;
  }

  force_deriv_wrt_center_atom<FPTYPE, TPB><<<nframes * nloc, TPB>>>(
      force, net_deriv, in_deriv, ndescrpt, nloc, nall);
  DPErrcheck(gpuGetLastError());
  DPErrcheck(gpuDeviceSynchronize());

  constexpr int LEN = 64;
  const int nblock = (nnei + LEN - 1) / LEN;
  dim3 block_grid(nframes * nloc, nblock);
  dim3 thread_grid(LEN, 3);
  force_deriv_wrt_neighbors<Components><<<block_grid, thread_grid>>>(
      force, net_deriv, in_deriv, nlist, nloc, nall, nnei);
  DPErrcheck(gpuGetLastError());
  DPErrcheck(gpuDeviceSynchronize());
}

}  // namespace

namespace deepmd {

template <typename FPTYPE>
void prod_force_a_gpu(FPTYPE* force,
                      const FPTYPE* net_deriv,
                      const FPTYPE* in_deriv,
                      const int* nlist,
                      const int nloc,
                      const int nall,
                      const int nnei,
                      const int nframes) {
  assemble_force<4>(force, net_deriv, in_deriv, nlist, nloc, nall, nnei,
                    nframes);
}

template <typename FPTYPE>
void prod_force_r_gpu(FPTYPE* force,
                      const FPTYPE* net_deriv,
                      const FPTYPE* in_deriv,
                      const int* nlist,
                      const int nloc,
                      const int nall,
                      const int nnei,
                      const int nframes) {
  assemble_force<1>(force, net_deriv, in_deriv, nlist, nloc, nall, nnei,
                    nframes);
}

template void prod_force_a_gpu<float>(float* force,
                                      const float* net_deriv,
                                      const float* in_deriv,
                                      const int* nlist,
                                      const int nloc,
                                      const int nall,
                                      const int nnei,
                                      const int nframes);
template void prod_force_a_gpu<double>(double* force,
                                       const double* net_deriv,
                                       const double* in_deriv,
                                       const int* nlist,
                                       const int nloc,
                                       const int nall,
                                       const int nnei,
                                       const int nframes);
template void prod_force_r_gpu<float>(float* force,
                                      const float* net_deriv,
                                      const float* in_deriv,
                                      const int* nlist,
                                      const int nloc,
                                      const int nall,
                                      const int nnei,
                                      const int nframes);
template void prod_force_r_gpu<double>(double* force,
                                       const double* net_deriv,
                                       const double* in_deriv,
                                       const int* nlist,
                                       const int nloc,
                                       const int nall,
                                       const int nnei,
                                       const int nframes);
}  // namespace deepmd
