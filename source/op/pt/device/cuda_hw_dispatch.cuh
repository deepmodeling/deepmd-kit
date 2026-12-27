// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <tuple>

#include "cuda_device_profile.h"

namespace deepmd {

/// Compute a hardware-adaptive persistent grid size for `work_tiles` units of
/// work, never exceeding `work_tiles` (keeping small batches compact) and
/// scaling cleanly with the active device's SM count and occupancy. Uses a
/// lock-free thread-local cache keyed on (dev, kptr, threads, smem_bytes).
template <typename KernelT>
inline int adaptive_persistent_blocks(KernelT kernel,
                                      int threads,
                                      size_t dynamic_smem_bytes,
                                      int64_t work_tiles,
                                      int waves_cap = 2) {
  if (work_tiles <= 0) {
    return 0;
  }
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    cudaGetLastError();
    return static_cast<int>(std::min<int64_t>(work_tiles, 1));
  }
  const void* kptr = reinterpret_cast<const void*>(kernel);
  const auto key = std::make_tuple(dev, kptr, threads, dynamic_smem_bytes);
  thread_local std::map<std::tuple<int, const void*, int, size_t>, int64_t>
      tl_per_wave;
  int64_t per_wave = 0;
  const auto it = tl_per_wave.find(key);
  if (it != tl_per_wave.end()) {
    per_wave = it->second;
  } else {
    const DeviceCaps& caps = current_device_caps();
    int active = configure_kernel_smem_and_occupancy(kernel, threads,
                                                     dynamic_smem_bytes);
    active = std::max(active, 1);
    per_wave = static_cast<int64_t>(caps.sm_count) * active;
    tl_per_wave.emplace(key, per_wave);
  }
  const int64_t cap = per_wave * std::max(waves_cap, 1);
  return static_cast<int>(
      std::min<int64_t>(work_tiles, std::max<int64_t>(cap, 1)));
}

// === Compile-time architecture-specialized device primitives ===

__device__ __forceinline__ void atomic_add_float4(float* dst, float4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && \
    CUDART_VERSION >= 12000 && !defined(__HIP_PLATFORM_AMD__)
  atomicAdd(reinterpret_cast<float4*>(dst), v);
#else
  atomicAdd(dst + 0, v.x);
  atomicAdd(dst + 1, v.y);
  atomicAdd(dst + 2, v.z);
  atomicAdd(dst + 3, v.w);
#endif
}

template <typename T>
__device__ __forceinline__ void t_atomic_add4(T* dst, T v0, T v1, T v2, T v3) {
  atomicAdd(dst + 0, v0);
  atomicAdd(dst + 1, v1);
  atomicAdd(dst + 2, v2);
  atomicAdd(dst + 3, v3);
}

template <>
__device__ __forceinline__ void t_atomic_add4<float>(
    float* dst, float v0, float v1, float v2, float v3) {
  if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
    atomic_add_float4(dst, make_float4(v0, v1, v2, v3));
  } else {
    atomicAdd(dst + 0, v0);
    atomicAdd(dst + 1, v1);
    atomicAdd(dst + 2, v2);
    atomicAdd(dst + 3, v3);
  }
}

}  // namespace deepmd
