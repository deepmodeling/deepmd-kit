// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <c10/util/Exception.h>

#include <cstdint>
#include <map>
#include <mutex>
#include <tuple>

#include "dispatch/gpu/nv/device_profile.h"
#include "layout.h"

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

/// Resident blocks per multiprocessor, the multiprocessor count and the
/// per-thread register and local memory requirements of an edge scan.
struct ScanResidency {
  int per_multiprocessor = 0;
  int multiprocessors = 0;
  int registers = 0;
  size_t local_bytes = 0;
};

/// Cache each launch configuration independently. A scan that exceeds the
/// device's shared memory limit has zero residency. Other query errors fail
/// the launch, and the default cache carveout remains unchanged.
template <typename Kernel>
inline ScanResidency scan_residency(Kernel kernel, int threads, size_t bytes) {
  static std::mutex mutex;
  using Key = std::tuple<std::uintptr_t, int, int, size_t>;
  static std::map<Key, ScanResidency> residencies;
  int device = 0;
  check_query(cudaGetDevice(&device), "the device query");
  const Key key{reinterpret_cast<std::uintptr_t>(kernel), device, threads,
                bytes};
  const std::lock_guard<std::mutex> lock(mutex);
  const auto known = residencies.find(key);
  if (known != residencies.end()) {
    return known->second;
  }
  ScanResidency residency;
  residency.multiprocessors = multiprocessor_count();
  const auto& raw = deepmd::current_device_caps().raw;
  check_query(raw.smem_optin_status, "the shared memory limit of a block");
  const int limit = raw.smem_optin;
  cudaFuncAttributes attributes;
  check_query(cudaFuncGetAttributes(&attributes, kernel),
              "the attribute query of a further-block scan");
  residency.registers = attributes.numRegs;
  residency.local_bytes = attributes.localSizeBytes;
  // The static and the dynamic shared memory of a block share its limit.
  if (attributes.sharedSizeBytes + bytes <= static_cast<size_t>(limit)) {
    if (bytes > static_cast<size_t>(attributes.maxDynamicSharedSizeBytes)) {
      check_query(cudaFuncSetAttribute(
                      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                      static_cast<int>(bytes)),
                  "the shared memory of a further-block scan");
    }
    check_query(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                    &residency.per_multiprocessor, kernel, threads, bytes),
                "the occupancy query of a further-block scan");
  }
  residencies.emplace(key, residency);
  return residency;
}

/// Candidate row counts are powers of two, smallest first.
constexpr int kBlockRowCounts = 3;
__host__ __device__ constexpr int rows_per_block(int choice) {
  return 1 << choice;
}
constexpr int kBlockRows = rows_per_block(kBlockRowCounts - 1);

/// The time of the waves of the blocks of an edge scan over the rows of the
/// whole system for one, two, ..., kBlockRows rows per block, in a unit of
/// the scan (scan_waves).
struct ScanWaves {
  long time[kBlockRowCounts] = {};
};

/// The destination rows per block that minimize the time of an edge scan of
/// panels of ``Edges`` entries over ``nodes`` rows of ``entries`` entries in
/// all, among the counts 1, 2, ..., kBlockRows of at least ``least``, the
/// fewest on a tie. ``waves`` holds the time of the waves of every count
/// (scan_waves). A block of ``r`` rows of ``d`` entries on average scans
/// ``r d / Edges`` panels and, on average, half a panel more: the part of its
/// last panel that its rows leave empty. The time is evaluated in integers, so
/// that the host and the device choose alike. A larger count takes no more
/// waves, of more panels each, so it wins only at smaller degrees: the choice
/// never takes fewer rows for fewer entries.
template <int Edges>
__host__ __device__ inline int scan_block_rows(const ScanWaves& waves,
                                               long nodes,
                                               long entries,
                                               int least) {
  int fastest_rows = least;
  long fastest = -1;
  for (int choice = 0; choice < kBlockRowCounts; ++choice) {
    const int rows = rows_per_block(choice);
    if (rows < least) {
      continue;
    }
    // The panels of a block in units of 1 / (2 Edges nodes).
    const long time = waves.time[choice] * (2 * rows * entries + Edges * nodes);
    if (fastest < 0 || time < fastest) {
      fastest = time;
      fastest_rows = rows;
    }
  }
  return fastest_rows;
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
  for (int choice = 0; choice < kBlockRowCounts; ++choice) {
    const int rows = rows_per_block(choice);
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
