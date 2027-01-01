// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <map>
#include <mutex>
#include <tuple>

#include "device/nv/workspace/workspace.h"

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

// A concurrent launch may already rely on any limit requested for this
// kernel on this device. Only increase the limit and its carveout.
inline cudaError_t configure_kernel_smem(
    const void* kernel,
    size_t bytes,
    int carveout = cudaSharedmemCarveoutDefault) {
  static std::mutex mutex;
  static std::map<std::pair<int, const void*>, size_t> limits;
  int device;
  cudaError_t status = cudaGetDevice(&device);
  if (status != cudaSuccess) {
    return status;
  }
  const std::lock_guard<std::mutex> lock(mutex);
  auto& limit = limits[{device, kernel}];
  if (bytes <= limit) {
    return cudaSuccess;
  }
  status =
      cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           static_cast<int>(bytes));
  if (status == cudaSuccess && carveout != cudaSharedmemCarveoutDefault) {
    status = cudaFuncSetAttribute(
        kernel, cudaFuncAttributePreferredSharedMemoryCarveout, carveout);
  }
  if (status == cudaSuccess) {
    limit = bytes;
  }
  return status;
}

// A zero result indicates an unsupported launch configuration.
inline int query_resident_blocks(const void* kptr,
                                 int threads,
                                 size_t dynamic_smem_bytes) {
  const DeviceCaps& caps = current_device_caps();
  cudaFuncAttributes attrs{};
  if (!cuda_query_supported(cudaFuncGetAttributes(&attrs, kptr))) {
    return 0;
  }
  if (attrs.sharedSizeBytes + dynamic_smem_bytes >
      static_cast<size_t>(caps.max_smem_optin)) {
    return 0;
  }
  if (dynamic_smem_bytes > 0 &&
      attrs.sharedSizeBytes + dynamic_smem_bytes > 49152 &&
      !cuda_query_supported(configure_kernel_smem(
          kptr, dynamic_smem_bytes, cudaSharedmemCarveoutMaxShared))) {
    return 0;
  }
  int active_blocks = 0;
  if (!cuda_query_supported(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &active_blocks, kptr, threads, dynamic_smem_bytes))) {
    return 0;
  }
  return caps.sm_count * active_blocks;
}

// Device-wide block capacity for one wave. Preserve zero occupancy so that
// each launcher can reject an unavailable kernel before computing its grid.
template <typename Kernel>
inline int resident_blocks(Kernel kernel,
                           int threads,
                           size_t dynamic_smem_bytes) {
  using Key = std::tuple<int, const void*, int, size_t>;
  static std::mutex mutex;
  static std::map<Key, int> cache;
  thread_local std::map<Key, int> local;
  int device = 0;
  workspace::check_cuda(cudaGetDevice(&device));
  const void* kptr = reinterpret_cast<const void*>(kernel);
  const Key key{device, kptr, threads, dynamic_smem_bytes};
  if (const auto hit = local.find(key); hit != local.end()) {
    return hit->second;
  }
  const std::lock_guard<std::mutex> lock(mutex);
  auto it = cache.find(key);
  if (it == cache.end()) {
    const int blocks = query_resident_blocks(kptr, threads, dynamic_smem_bytes);
    it = cache.emplace(key, blocks).first;
  }
  local.emplace(*it);
  return it->second;
}

inline double fp32_ridge() { return current_device_caps().fp32_ridge; }

}  // namespace deepmd
