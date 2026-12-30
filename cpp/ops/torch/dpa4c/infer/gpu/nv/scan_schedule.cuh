// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <c10/util/Exception.h>

#include <cstdint>
#include <map>
#include <mutex>
#include <utility>

#include "block_launch.h"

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

/// Multiprocessors of `device`.
inline long multiprocessor_count(int device) {
  int multiprocessors = 0;
  check_query(cudaDeviceGetAttribute(&multiprocessors,
                                     cudaDevAttrMultiProcessorCount, device),
              "the multiprocessor count");
  return multiprocessors;
}

/// Warps that share one destination row: the largest power of two
/// through `MaxSplit` whose warps fit in one wave of the warps that
/// `Kernel`, the scan of blocks of `Rows` independent rows that serves
/// the system otherwise, keeps resident across the current device.
template <auto Kernel, int Rows, int MaxSplit = 8>
int row_split(long node_count) {
  static DeviceMemo capacities;
  const long capacity = capacities.get([](int device) {
    int resident = 0;
    check_query(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                    &resident, Kernel, Rows * kWarpSize, 0),
                "the occupancy query of an edge scan");
    return multiprocessor_count(device) * resident * Rows;
  });
  int split = 1;
  while (split < MaxSplit && node_count * split * 2 <= capacity) {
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
    static DeviceMemo capacities;
    const long capacity = capacities.get(
        [](int device) { return 2L * multiprocessor_count(device) * Warps; });
    return node_count >= capacity;
  }
}

/// Resident blocks per multiprocessor, the multiprocessor count and the
/// per-thread register and local memory requirements of an edge scan.
struct ScanResidency {
  int per_multiprocessor = 0;
  int multiprocessors = 0;
  int registers = 0;
  size_t local_bytes = 0;
};

/// Raise the dynamic shared memory of ``kernel`` to ``bytes`` once per kernel
/// and device, and return the residency of its blocks on the device, none
/// where a block of the kernel cannot hold that much shared memory.
template <bool PreferShared = false, typename Kernel>
inline ScanResidency scan_residency(Kernel kernel, int threads, size_t bytes) {
  static std::mutex mutex;
  // Keyed by the address of the kernel as an integer, which orders totally.
  static std::map<std::pair<std::uintptr_t, int>, ScanResidency> residencies;
  int device = 0;
  check_query(cudaGetDevice(&device), "the device query");
  const std::pair<std::uintptr_t, int> key{
      reinterpret_cast<std::uintptr_t>(kernel), device};
  const std::lock_guard<std::mutex> lock(mutex);
  const auto known = residencies.find(key);
  if (known != residencies.end()) {
    return known->second;
  }
  ScanResidency residency;
  check_query(cudaDeviceGetAttribute(&residency.multiprocessors,
                                     cudaDevAttrMultiProcessorCount, device),
              "the multiprocessor count");
  int limit = 0;
  check_query(cudaDeviceGetAttribute(
                  &limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device),
              "the shared memory limit of a block");
  cudaFuncAttributes attributes;
  check_query(cudaFuncGetAttributes(&attributes, kernel),
              "the attribute query of a further-block scan");
  residency.registers = attributes.numRegs;
  residency.local_bytes = attributes.localSizeBytes;
  // The static and the dynamic shared memory of a block share its limit.
  if (attributes.sharedSizeBytes + bytes <= static_cast<size_t>(limit)) {
    check_query(cudaFuncSetAttribute(
                    kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                    static_cast<int>(bytes)),
                "the shared memory of a further-block scan");
    if constexpr (PreferShared) {
      check_query(cudaFuncSetAttribute(
                      kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                      cudaSharedmemCarveoutMaxShared),
                  "the shared memory carveout of a further-block scan");
    }
    check_query(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                    &residency.per_multiprocessor, kernel, threads, bytes),
                "the occupancy query of a further-block scan");
  }
  residencies.emplace(key, residency);
  return residency;
}

/// Tenths of the time of a full wave of an edge scan that a last wave of one
/// block per multiprocessor takes. Fitted to the LAMMPS steps of the duo
/// grades at 512 to 20,000 atoms with one, two and four rows per block on an
/// RTX PRO 6000 (sm_120), against whose fastest counts the choice of
/// scan_block_rows then loses 0.3% to 0.5% on average and 2.3% at most.
constexpr long kLoneBlockTenths = 7;
static_assert(kLoneBlockTenths >= 0 && kLoneBlockTenths <= 10,
              "a last wave takes between nothing and a full wave, which keeps "
              "the time of the waves monotone in the blocks");

/// The time of the waves of an edge scan over ``nodes`` rows for one, two,
/// ..., kBlockRows rows per block, for blocks of the residency ``residency``
/// of ``k`` blocks per multiprocessor, in units of ``1 / (10 (k - 1))`` of a
/// full wave, or of a tenth of a full wave for ``k = 1``. The blocks run in
/// waves of the resident blocks of the device; the last wave spreads the
/// remaining blocks over the multiprocessors and takes kLoneBlockTenths tenths
/// of a full wave for one block per multiprocessor, linearly more for more,
/// and the whole wave for ``k``.
inline ScanWaves scan_waves(long nodes, const ScanResidency& residency) {
  const long per_multiprocessor = residency.per_multiprocessor;
  const long multiprocessors = residency.multiprocessors;
  const long resident = per_multiprocessor * multiprocessors;
  const long steps = per_multiprocessor > 1 ? per_multiprocessor - 1 : 1;
  ScanWaves waves;
  for (int choice = 0, rows = 1; choice < kBlockRowCounts;
       ++choice, rows *= 2) {
    const long blocks = (nodes + rows - 1) / rows;
    const long rest = blocks % resident;
    long time = 10 * steps * (blocks / resident);
    if (rest > 0) {
      const long last = (rest + multiprocessors - 1) / multiprocessors;
      time += per_multiprocessor > 1 ? kLoneBlockTenths * steps +
                                           (10 - kLoneBlockTenths) * (last - 1)
                                     : 10;
    }
    waves.time[choice] = time;
  }
  return waves;
}

}  // namespace deepmd_dpa4c
