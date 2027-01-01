// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <c10/util/Exception.h>

#include <cstdint>
#include <map>
#include <mutex>
#include <tuple>

#include "alignment.h"
#include "device/nv/dispatch/device_profile.h"

namespace deepmd_dpa4c {

/// Throw the error of a failed CUDA query that a launch choice derives from,
/// after clearing it, so that no later launch check reports it again.
inline void check_query(cudaError_t status, const char* query) {
  if (status != cudaSuccess) {
    cudaGetLastError();
    TORCH_CHECK(false, "dpa4c: ", query,
                " failed: ", cudaGetErrorString(status));
  }
}

/// Per-device memo of a quantity that follows from the current device and the
/// compiled kernels alone. Each device answers once, and every function that
/// keeps a memo of its own keeps its own answers, so a quantity that depends
/// on a kernel is remembered per kernel and per device.
class DeviceMemo {
 public:
  template <typename Query>
  long get(const Query& query) {
    int device = 0;
    check_query(cudaGetDevice(&device), "the device query");
    const std::lock_guard<std::mutex> lock(mutex_);
    const auto known = values_.find(device);
    if (known != values_.end()) {
      return known->second;
    }
    const long value = query(device);
    values_.emplace(device, value);
    return value;
  }

 private:
  std::mutex mutex_;
  std::map<int, long> values_;
};

inline int multiprocessor_count() {
  const auto& raw = deepmd::current_device_caps().raw;
  check_query(raw.sm_count_status, "the multiprocessor count");
  return raw.sm_count;
}

constexpr int kMaxSplit = 8;

/// Warps that share one destination row: the largest power of two
/// through `kMaxSplit` whose warps fit in one wave of the warps that
/// `Kernel`, the scan of blocks of `Rows` independent rows that serves
/// the system otherwise, keeps resident across the current device.
template <auto Kernel, int Rows>
int row_split(long node_count) {
  static DeviceMemo capacities;
  const long capacity = capacities.get([](int) {
    int resident = 0;
    check_query(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                    &resident, Kernel, Rows * kWarpSize, 0),
                "the occupancy query of an edge scan");
    return multiprocessor_count() * resident * Rows;
  });
  int split = 1;
  while (split < kMaxSplit && node_count * split * 2 <= capacity) {
    split *= 2;
  }
  return split;
}

/// Whether a system fills the current device with co-scheduled blocks of
/// `Warps` rows: one such block fills a multiprocessor, so a run with fewer
/// than two blocks per multiprocessor would leave part of the device idle, and
/// narrow blocks then serve it better.
template <int Warps>
bool fills_coscheduled(long node_count) {
  if constexpr (Warps == 1) {
    return false;
  } else {
    return node_count >= 2L * multiprocessor_count() * Warps;
  }
}

}  // namespace deepmd_dpa4c
