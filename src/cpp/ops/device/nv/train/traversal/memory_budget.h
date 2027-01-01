// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>

#include <algorithm>
#include <cstdint>

namespace deepmd::runtime {

// An eager evaluation can reuse idle public blocks and request new blocks
// within both the device's free memory and the allocator's process limit.
struct GraphMemoryBudget {
  explicit GraphMemoryBudget(int device = c10::cuda::current_device())
      : GraphMemoryBudget(
            device, c10::cuda::CUDACachingAllocator::getDeviceStats(device)) {}

  template <typename Stats>
  GraphMemoryBudget(int device, const Stats& stats) {
    const c10::cuda::CUDAGuard device_guard(
        static_cast<c10::DeviceIndex>(device));
    std::size_t free, capacity;
    C10_CUDA_CHECK(cudaMemGetInfo(&free, &capacity));
    const auto reserved = stats.reserved_bytes[0].current;
    namespace allocator = c10::cuda::CUDACachingAllocator;
    if (allocator::name() == "native") {
      capacity = static_cast<std::size_t>(capacity *
                                          allocator::getMemoryFraction(device));
    }
    const auto reusable = reusable_bytes(stats);
    const auto committed = static_cast<std::size_t>(reserved - reusable);
    const auto remaining = capacity > committed ? capacity - committed : 0;
    available = std::min<std::size_t>(free + reusable, remaining);
    margin = reserve(capacity);
  }

  template <typename Stats>
  static std::int64_t reusable_bytes(const Stats& stats) {
    auto idle = stats.reserved_bytes[0].current - stats.active_bytes[0].current;
    // A private pool can serve its owner's records only. Count the part
    // of the idle budget that is guaranteed to belong to the public pool.
    for (const auto& entry : stats.reserved_bytes_by_private_pools) {
      idle -= entry.second[0].current;
    }
    return std::max<std::int64_t>(0, idle);
  }

  static std::size_t reserve(std::size_t capacity) { return capacity / 20; }

  bool has_headroom(std::size_t workspace) const {
    return available > workspace + margin;
  }

  std::size_t available, margin;
};

}  // namespace deepmd::runtime
