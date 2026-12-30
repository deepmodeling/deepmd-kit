// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <map>
#include <mutex>
#include <tuple>

#include "workspace/gpu/nv/workspace.h"

namespace deepmd {

// The fitting fingerprint requires every raw attribute. Kernel planners that
// need only the SM count or shared memory limit check those individual queries.
struct DeviceAttributes {
  cudaError_t status = cudaSuccess;
  cudaError_t sm_count_status = cudaSuccess;
  cudaError_t smem_optin_status = cudaSuccess;
  int sm_count = 0;
  int smem_optin = 0;
  int smem_per_sm = 0;
  int l2_bytes = 0;
  int regs_per_sm = 0;
  int max_threads_per_sm = 0;
  int max_blocks_per_sm = 0;
  int cc_major = 0;
  int cc_minor = 0;
  int clock_khz = 0;
  int mem_clock_khz = 0;
  int bus_width = 0;
};

// Dispatch uses conservative defaults when a limit is unavailable.
struct DeviceCaps {
  DeviceAttributes raw;
  int sm_count = 1;
  int max_smem_optin = 49152;
  int l2_bytes = 0;
  int cc_major = 8;
  int cc_minor = 0;
  double fp32_ridge = 0.0;
  int persisting_l2_bytes = 0;
  int access_window_bytes = 0;
};

/// Unsupported launch configurations exclude a candidate. Other failures
/// must reach the caller before the occupancy result is cached.
inline bool cuda_query_supported(cudaError_t error) {
  if (error == cudaSuccess) {
    return true;
  }
  if (error != cudaErrorInvalidValue && error != cudaErrorNotSupported &&
      error != cudaErrorInvalidConfiguration &&
      error != cudaErrorInvalidDeviceFunction &&
      error != cudaErrorNoKernelImageForDevice) {
    workspace::check_cuda(error);
  }
  const auto pending = cudaGetLastError();
  if (pending != error) {
    workspace::check_cuda(pending);
  }
  return false;
}

/// Query and cache hardware capabilities for the active CUDA device.
inline const DeviceCaps& current_device_caps() {
  static std::mutex mutex;
  thread_local int last_device = -1;
  thread_local const DeviceCaps* last = nullptr;
  static std::map<int, DeviceCaps> cache;
  int dev = 0;
  workspace::check_cuda(cudaGetDevice(&dev));
  if (last && last_device == dev) {
    return *last;
  }
  const std::lock_guard<std::mutex> lock(mutex);
  const auto it = cache.find(dev);
  if (it != cache.end()) {
    last_device = dev;
    last = &it->second;
    return *last;
  }
  DeviceCaps caps{};
  auto& raw = caps.raw;
  const auto query = [&](int& value, cudaDeviceAttr attribute) {
    const auto result = cudaDeviceGetAttribute(&value, attribute, dev);
    if (!cuda_query_supported(result)) {
      value = 0;
      if (raw.status == cudaSuccess) {
        raw.status = result;
      }
    }
    return result;
  };
  query(raw.cc_major, cudaDevAttrComputeCapabilityMajor);
  query(raw.cc_minor, cudaDevAttrComputeCapabilityMinor);
  raw.sm_count_status = query(raw.sm_count, cudaDevAttrMultiProcessorCount);
  query(raw.l2_bytes, cudaDevAttrL2CacheSize);
  query(raw.regs_per_sm, cudaDevAttrMaxRegistersPerMultiprocessor);
  query(raw.smem_per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor);
  raw.smem_optin_status =
      query(raw.smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin);
  query(raw.max_threads_per_sm, cudaDevAttrMaxThreadsPerMultiProcessor);
  query(raw.max_blocks_per_sm, cudaDevAttrMaxBlocksPerMultiprocessor);
  query(raw.bus_width, cudaDevAttrGlobalMemoryBusWidth);
  query(raw.mem_clock_khz, cudaDevAttrMemoryClockRate);
  query(raw.clock_khz, cudaDevAttrClockRate);
  caps.sm_count = std::max(raw.sm_count, 1);
  caps.max_smem_optin = std::max(raw.smem_optin, 49152);
  caps.l2_bytes = raw.l2_bytes;
  if (raw.cc_major > 0) {
    caps.cc_major = raw.cc_major;
    caps.cc_minor = raw.cc_minor;
  }
  const int lanes =
      (caps.cc_major < 8 || (caps.cc_major == 8 && caps.cc_minor == 0)) ? 64
                                                                        : 128;
  const double flops = 2.0 * lanes * caps.sm_count * (raw.clock_khz * 1e3);
  const double bytes = (raw.mem_clock_khz * 1e3) * (raw.bus_width / 8.0) * 2.0;
  caps.fp32_ridge = bytes > 0.0 ? flops / bytes : 0.0;
  cudaDeviceProp properties{};
  if (cuda_query_supported(cudaGetDeviceProperties(&properties, dev))) {
    caps.persisting_l2_bytes = properties.persistingL2CacheMaxSize;
    caps.access_window_bytes = properties.accessPolicyMaxWindowSize;
    caps.max_smem_optin = std::max(
        caps.max_smem_optin, static_cast<int>(properties.sharedMemPerBlock));
  }
  last_device = dev;
  last = &cache.emplace(dev, caps).first->second;
  return *last;
}

/// Configure dynamic shared memory (if supported by device opt-in limit) and
/// return cached active blocks per SM (0 if dynamic SMEM exceeds device limit
/// or cannot be configured).
template <typename KernelT>
inline int configure_kernel_smem_and_occupancy(KernelT kernel,
                                               int threads,
                                               size_t dynamic_smem_bytes) {
  static std::mutex mutex;
  static std::map<std::tuple<int, const void*, int, size_t>, int> cache;
  static std::map<std::pair<int, const void*>, size_t> configured_smem;
  int dev = 0;
  workspace::check_cuda(cudaGetDevice(&dev));
  const void* kptr = reinterpret_cast<const void*>(kernel);
  const auto key = std::make_tuple(dev, kptr, threads, dynamic_smem_bytes);
  const std::lock_guard<std::mutex> lock(mutex);
  const auto it = cache.find(key);
  if (it != cache.end()) {
    return it->second;
  }
  const DeviceCaps& caps = current_device_caps();
  cudaFuncAttributes attrs{};
  if (!cuda_query_supported(cudaFuncGetAttributes(&attrs, kptr))) {
    cache.emplace(key, 0);
    return 0;
  }
  if (attrs.sharedSizeBytes + dynamic_smem_bytes >
      static_cast<size_t>(caps.max_smem_optin)) {
    cache.emplace(key, 0);
    return 0;
  }
  // Only increase MaxDynamicSharedMemorySize monotonically per (device, kptr)
  // so calling the same kernel with a smaller dynamic SMEM request never lowers
  // the driver limit below a cached larger configuration.
  const auto smem_key = std::make_pair(dev, kptr);
  if (dynamic_smem_bytes > 0 &&
      attrs.sharedSizeBytes + dynamic_smem_bytes > 49152 &&
      dynamic_smem_bytes > configured_smem[smem_key]) {
    if (!cuda_query_supported(cudaFuncSetAttribute(
            kptr, cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(dynamic_smem_bytes)))) {
      cache.emplace(key, 0);
      return 0;
    }
    cuda_query_supported(cudaFuncSetAttribute(
        kptr, cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared));
    configured_smem[smem_key] = dynamic_smem_bytes;
  }
  int active_blocks = 0;
  if (!cuda_query_supported(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &active_blocks, kptr, threads, dynamic_smem_bytes))) {
    cache.emplace(key, 0);
    return 0;
  }
  cache.emplace(key, active_blocks);
  return active_blocks;
}

inline double fp32_ridge() { return current_device_caps().fp32_ridge; }

}  // namespace deepmd
