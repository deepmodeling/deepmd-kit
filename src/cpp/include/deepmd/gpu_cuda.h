// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cuda_runtime.h>

#define gpuGetLastError cudaGetLastError
#define gpuGetErrorString cudaGetErrorString
#define gpuDeviceSynchronize cudaDeviceSynchronize
#define gpuGetDeviceCount cudaGetDeviceCount
#define gpuSetDevice cudaSetDevice
#define gpuMalloc cudaMalloc
#define gpuFree cudaFree
#define gpuMemcpy cudaMemcpy
#define gpuMemcpyDeviceToHost cudaMemcpyDeviceToHost
#define gpuMemcpyHostToDevice cudaMemcpyHostToDevice
#define gpuMemcpyDeviceToDevice cudaMemcpyDeviceToDevice
#define gpuMemset cudaMemset
#define gpuMemsetAsync cudaMemsetAsync

namespace deepmd {
using GpuStream = cudaStream_t;

namespace detail {
using GpuError = cudaError_t;
constexpr auto kGpuSuccess = cudaSuccess;
constexpr auto kGpuOutOfMemory = cudaErrorMemoryAllocation;
constexpr auto kGpuRuntime = "CUDA";
}  // namespace detail
}  // namespace deepmd

#include "gpu_common.h"

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 600
static __inline__ __device__ double atomicAdd(double* address, double val) {
  auto* bits = reinterpret_cast<unsigned long long*>(address);
  unsigned long long old = *bits, assumed;
  do {
    assumed = old;
    old = atomicCAS(bits, assumed,
                    __double_as_longlong(val + __longlong_as_double(assumed)));
    // Integer comparison ensures termination even for a NaN accumulator.
  } while (assumed != old);
  return __longlong_as_double(old);
}
#endif
