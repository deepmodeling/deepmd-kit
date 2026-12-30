// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <map>
#include <mutex>
#include <tuple>

namespace deepmd {

struct DeviceCaps {
  int sm_count = 1;
  int max_smem_optin = 49152;
  int smem_per_sm = 0;
  int reserved_smem_per_block = 0;
  int l2_bytes = 0;
  int regs_per_sm = 0;
  int regs_per_block = 0;
  int max_threads_per_sm = 0;
  int max_blocks_per_sm = 0;
  int cc_major = 8;
  int cc_minor = 0;
  double fp32_ridge = 0.0;
  size_t total_global_mem = 0;
  int persisting_l2_bytes = 0;
  int access_window_bytes = 0;

  // The per-block opt-in limit already excludes the driver reservation.
  int shared_budget(int blocks) const {
    if (blocks <= 0) {
      return 0;
    }
    return std::max(0, std::min(max_smem_optin, smem_per_sm / blocks -
                                                    reserved_smem_per_block));
  }

  // Estimates a wave before the planner selects a kernel specialization.
  // Even a partial warp occupies 32 lanes. Register allocations round each
  // warp to a multiple of 256 registers. Unused resources impose no limit.
  int resident_blocks(int threads, int registers, int shared) const {
    if (threads <= 0) {
      return 0;
    }
    const int lanes = ((threads + 31) / 32) * 32;
    int blocks = std::min(max_blocks_per_sm, max_threads_per_sm / lanes);
    if (registers > 0) {
      const int regs = ((registers + 7) / 8) * 8 * lanes;
      blocks = std::min(blocks, regs_per_sm / regs);
    }
    const int bytes = (shared + reserved_smem_per_block + 255) / 256 * 256;
    if (bytes > 0) {
      blocks = std::min(blocks, smem_per_sm / bytes);
    }
    return std::max(1, blocks);
  }
};

/// Query and cache hardware capabilities for the active CUDA device.
inline const DeviceCaps& current_device_caps() {
  static std::mutex mutex;
  thread_local int last_device = -1;
  thread_local const DeviceCaps* last = nullptr;
  static std::map<int, DeviceCaps> cache;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    cudaGetLastError();
    static const DeviceCaps fallback{};
    return fallback;
  }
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
  int clock_khz = 0, mem_clock_khz = 0, bus_width = 0;
  auto query_attr = [&](int* dst, cudaDeviceAttr attr) {
    if (cudaDeviceGetAttribute(dst, attr, dev) != cudaSuccess) {
      cudaGetLastError();
      *dst = 0;
    }
  };
  query_attr(&caps.sm_count, cudaDevAttrMultiProcessorCount);
  query_attr(&caps.max_smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin);
  query_attr(&caps.smem_per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor);
  query_attr(&caps.l2_bytes, cudaDevAttrL2CacheSize);
  query_attr(&caps.regs_per_sm, cudaDevAttrMaxRegistersPerMultiprocessor);
  query_attr(&caps.regs_per_block, cudaDevAttrMaxRegistersPerBlock);
  query_attr(&caps.max_threads_per_sm, cudaDevAttrMaxThreadsPerMultiProcessor);
  query_attr(&caps.max_blocks_per_sm, cudaDevAttrMaxBlocksPerMultiprocessor);
  query_attr(&caps.cc_major, cudaDevAttrComputeCapabilityMajor);
  query_attr(&caps.cc_minor, cudaDevAttrComputeCapabilityMinor);
  query_attr(&clock_khz, cudaDevAttrClockRate);
  query_attr(&mem_clock_khz, cudaDevAttrMemoryClockRate);
  query_attr(&bus_width, cudaDevAttrGlobalMemoryBusWidth);
  caps.sm_count = std::max(caps.sm_count, 1);
  caps.max_smem_optin = std::max(caps.max_smem_optin, 49152);
  if (caps.cc_major <= 0) {
    caps.cc_major = 8;
    caps.cc_minor = 0;
  }
  const int lanes =
      (caps.cc_major < 8 || (caps.cc_major == 8 && caps.cc_minor == 0)) ? 64
                                                                        : 128;
  const double flops = 2.0 * lanes * caps.sm_count * (clock_khz * 1e3);
  const double bytes = (mem_clock_khz * 1e3) * (bus_width / 8.0) * 2.0;
  caps.fp32_ridge = bytes > 0.0 ? flops / bytes : 0.0;
  cudaDeviceProp properties{};
  if (cudaGetDeviceProperties(&properties, dev) == cudaSuccess) {
    caps.total_global_mem = properties.totalGlobalMem;
    caps.persisting_l2_bytes = properties.persistingL2CacheMaxSize;
    caps.access_window_bytes = properties.accessPolicyMaxWindowSize;
    caps.reserved_smem_per_block =
        static_cast<int>(properties.reservedSharedMemPerBlock);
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
  if (cudaGetDevice(&dev) != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  const void* kptr = reinterpret_cast<const void*>(kernel);
  const auto key = std::make_tuple(dev, kptr, threads, dynamic_smem_bytes);
  const std::lock_guard<std::mutex> lock(mutex);
  const auto it = cache.find(key);
  if (it != cache.end()) {
    return it->second;
  }
  const DeviceCaps& caps = current_device_caps();
  cudaFuncAttributes attrs{};
  if (cudaFuncGetAttributes(&attrs, kptr) != cudaSuccess) {
    cudaGetLastError();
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
    if (cudaFuncSetAttribute(kptr, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(dynamic_smem_bytes)) !=
        cudaSuccess) {
      cudaGetLastError();
      cache.emplace(key, 0);
      return 0;
    }
    if (cudaFuncSetAttribute(kptr,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared) != cudaSuccess) {
      cudaGetLastError();
    }
    configured_smem[smem_key] = dynamic_smem_bytes;
  }
  int active_blocks = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &active_blocks, kptr, threads, dynamic_smem_bytes) != cudaSuccess) {
    cudaGetLastError();
    cache.emplace(key, 0);
    return 0;
  }
  cache.emplace(key, active_blocks);
  return active_blocks;
}

/// Free memory varies with concurrent jobs and allocations on other streams.
/// Only the device limits and the peak FP32 throughput per byte are immutable.
inline cudaError_t available_memory(size_t& free_bytes) {
  size_t total;
  return cudaMemGetInfo(&free_bytes, &total);
}

inline double fp32_ridge() { return current_device_caps().fp32_ridge; }

}  // namespace deepmd
