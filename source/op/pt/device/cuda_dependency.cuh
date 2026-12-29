// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "cuda_device_profile.h"
#include "runtime/cuda_workspace.h"

namespace deepmd {

__device__ __forceinline__ void release_consumer() {
#if CUDART_VERSION >= 12030 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__device__ __forceinline__ void await_producer() {
#if CUDART_VERSION >= 12030 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
}

// The secondary must contain the acquire instruction. A newer device
// can still run a PTX image compiled for an earlier virtual architecture.
template <auto Kernel, class... Args>
void launch_dependent(
    dim3 grid, int threads, size_t shared, cudaStream_t stream, Args... args) {
#if CUDART_VERSION >= 12030
  const auto& hw = current_device_caps();
  if (hw.cc_major >= 9) {
    static thread_local const DeviceCaps* device = nullptr;
    static thread_local bool supported = false;
    if (device != &hw) {
      cudaFuncAttributes attributes{};
      workspace::check_cuda(cudaFuncGetAttributes(&attributes, Kernel));
      supported = attributes.ptxVersion >= 90;
      device = &hw;
    }
    if (supported) {
      cudaLaunchAttribute attribute{};
      attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
      attribute.val.programmaticStreamSerializationAllowed = 1;
      cudaLaunchConfig_t config{};
      config.gridDim = grid;
      config.blockDim = dim3(threads);
      config.stream = stream;
      config.dynamicSmemBytes = shared;
      config.attrs = &attribute;
      config.numAttrs = 1;
      workspace::check_cuda(cudaLaunchKernelEx(&config, Kernel, args...));
      return;
    }
  }
#endif
  Kernel<<<grid, threads, shared, stream>>>(args...);
}

}  // namespace deepmd
