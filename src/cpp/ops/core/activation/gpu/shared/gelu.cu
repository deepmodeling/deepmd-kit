// SPDX-License-Identifier: LGPL-3.0-or-later
#include "activation/gelu_math.h"
#include "gelu.h"

template <typename FPTYPE>
__global__ void gelu(FPTYPE* out, const FPTYPE* xx, const int_64 size) {
  const int_64 idx = int_64(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= size) {
    return;
  }
  out[idx] = deepmd::activation::gelu(xx[idx]);
}

template <typename FPTYPE>
__global__ void gelu_grad(FPTYPE* out,
                          const FPTYPE* xx,
                          const FPTYPE* dy,
                          const int_64 size) {
  const int_64 idx = int_64(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= size) {
    return;
  }
  out[idx] = deepmd::activation::gelu_grad(xx[idx], dy[idx]);
}

template <typename FPTYPE>
__global__ void gelu_grad_grad(FPTYPE* out,
                               const FPTYPE* xx,
                               const FPTYPE* dy,
                               const FPTYPE* dy_2,
                               const int_64 size) {
  const int_64 idx = int_64(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= size) {
    return;
  }
  out[idx] = deepmd::activation::gelu_grad_grad(xx[idx], dy[idx], dy_2[idx]);
}

namespace deepmd {
template <typename FPTYPE>
void gelu_gpu(FPTYPE* out, const FPTYPE* xx, const int_64 size) {
  if (size <= 0) {
    return;
  }
  DPErrcheck(gpuGetLastError());
  DPErrcheck(gpuDeviceSynchronize());
  const int THREAD_ITEMS = 1024;
  const int BLOCK_NUMS = (size + THREAD_ITEMS - 1) / THREAD_ITEMS;

  gelu<<<BLOCK_NUMS, THREAD_ITEMS>>>(out, xx, size);
  DPErrcheck(gpuGetLastError());
  DPErrcheck(gpuDeviceSynchronize());
}

template <typename FPTYPE>
void gelu_grad_gpu(FPTYPE* out,
                   const FPTYPE* xx,
                   const FPTYPE* dy,
                   const int_64 size) {
  if (size <= 0) {
    return;
  }
  DPErrcheck(gpuGetLastError());
  DPErrcheck(gpuDeviceSynchronize());
  const int THREAD_ITEMS = 1024;
  const int BLOCK_NUMS = (size + THREAD_ITEMS - 1) / THREAD_ITEMS;

  gelu_grad<<<BLOCK_NUMS, THREAD_ITEMS>>>(out, xx, dy, size);
  DPErrcheck(gpuGetLastError());
  DPErrcheck(gpuDeviceSynchronize());
}

template <typename FPTYPE>
void gelu_grad_grad_gpu(FPTYPE* out,
                        const FPTYPE* xx,
                        const FPTYPE* dy,
                        const FPTYPE* dy_2,
                        const int_64 size) {
  if (size <= 0) {
    return;
  }
  DPErrcheck(gpuGetLastError());
  DPErrcheck(gpuDeviceSynchronize());
  const int THREAD_ITEMS = 1024;
  const int BLOCK_NUMS = (size + THREAD_ITEMS - 1) / THREAD_ITEMS;

  gelu_grad_grad<<<BLOCK_NUMS, THREAD_ITEMS>>>(out, xx, dy, dy_2, size);
  DPErrcheck(gpuGetLastError());
  DPErrcheck(gpuDeviceSynchronize());
}

template void gelu_gpu<float>(float* out, const float* x, const int_64 size);
template void gelu_gpu<double>(double* out, const double* x, const int_64 size);
template void gelu_grad_gpu<float>(float* out,
                                   const float* x,
                                   const float* dy,
                                   const int_64 size);
template void gelu_grad_gpu<double>(double* out,
                                    const double* x,
                                    const double* dy,
                                    const int_64 size);
template void gelu_grad_grad_gpu<float>(float* out,
                                        const float* x,
                                        const float* dy,
                                        const float* dy_2,
                                        const int_64 size);
template void gelu_grad_grad_gpu<double>(double* out,
                                         const double* x,
                                         const double* dy,
                                         const double* dy_2,
                                         const int_64 size);
}  // namespace deepmd
