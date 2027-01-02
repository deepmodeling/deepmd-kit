// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <c10/core/Event.h>
#include <c10/core/StreamGuard.h>

#ifdef DEEPMD_TORCH_HAS_CUDA
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
#endif

#include <optional>

#include "runtime/validation/error.h"

namespace deepmd::runtime {

inline c10::Stream device_stream(c10::Device device, const DP_Stream* stream) {
#ifdef DEEPMD_TORCH_HAS_CUDA
  const auto index = device.index();
  if (!stream) {
    return c10::cuda::getCurrentCUDAStream(index);
  }
  require(stream->device.kind == DP_CUDA && stream->device.index == index,
          "Expected a stream on the session device.");
  if (!stream->handle) {
    return c10::cuda::getDefaultCUDAStream(index);
  }
  const auto handle = static_cast<cudaStream_t>(stream->handle);
  c10::DeviceGuard guard(device);
#if CUDART_VERSION >= 12080
  int actual;
  require(
      cudaStreamGetDevice(handle, &actual) == cudaSuccess && actual == index,
      "Expected a valid CUDA stream on the session device.");
#else
  // Before CUDA 12.8 the runtime can validate the handle but cannot
  // report its owning device. The caller supplies that association.
  unsigned int flags;
  require(cudaStreamGetFlags(handle, &flags) == cudaSuccess,
          "Expected a valid CUDA stream on the session device.");
#endif
  return c10::cuda::getStreamFromExternal(handle, index);
#else
  throw Failure(DP_UNSUPPORTED, "CUDA streams require a CUDA build.");
#endif
}

inline void* native_stream(const std::optional<c10::Stream>& stream) {
#ifdef DEEPMD_TORCH_HAS_CUDA
  if (stream) {
    return c10::cuda::CUDAStream(*stream).stream();
  }
#endif
  return nullptr;
}

}  // namespace deepmd::runtime
