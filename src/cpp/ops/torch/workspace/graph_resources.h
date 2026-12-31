// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <mutex>
#include <optional>

#include "errors.h"

#ifdef DEEPMD_TORCH_HAS_CUDA
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAEvent.h>
#include <ATen/cuda/CUDAGraph.h>
#include <ATen/cuda/MemPool.h>
#include <ATen/ops/empty.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include "cuda_execution_stream.h"
#endif

namespace deepmd {
namespace runtime {

/**
 * @brief Serialize CUDA graph capture and device-wide waits.
 *
 * Reclaiming a private memory pool can synchronize the device and invalidate
 * a concurrent capture. Defined in the shared core library so separately
 * loaded runtime and operator libraries share one lock across RTLD_LOCAL
 * and DLL boundaries. The lock outlives every model, including instances
 * destroyed during static teardown.
 */
std::mutex& device_wide_mutex();

// Route persistent allocations inside an eager warmup back to the public
// allocator pool rather than the transient CapturePool. Defined in the shared
// core library so operator libraries and the runtime share one thread-local
// scope across RTLD_LOCAL and DLL boundaries.
bool public_pool_active() noexcept;
void push_public_pool() noexcept;
void pop_public_pool() noexcept;

class PublicPoolScope {
 public:
  PublicPoolScope() noexcept { push_public_pool(); }
  ~PublicPoolScope() noexcept { pop_public_pool(); }

  PublicPoolScope(const PublicPoolScope&) = delete;
  PublicPoolScope& operator=(const PublicPoolScope&) = delete;
};

#ifdef DEEPMD_TORCH_HAS_CUDA
// Route only the requested stream. Nested scopes let a persistent allocation
// escape the transient pool used for graph warmup on the same stream, either
// to its own pool or, when allow_public_escape is set, back to the public pool
// via PublicPoolScope.
class PrivatePoolScope {
 public:
  using Id = decltype(at::cuda::graph_pool_handle());

  PrivatePoolScope(Id id,
                   c10::cuda::CUDAStream stream,
                   bool allow_public_escape = false)
      : device_(stream.device_index()), id_(id) {
    c10::cuda::CUDACachingAllocator::beginAllocateToPool(
        device_, id_, [stream, allow_public_escape](cudaStream_t s) {
          return s == stream.stream() &&
                 (!allow_public_escape || !public_pool_active());
        });
  }
  ~PrivatePoolScope() {
    namespace alloc = c10::cuda::CUDACachingAllocator;
    alloc::endAllocateToPool(device_, id_);
    alloc::releasePool(device_, id_);
  }

  PrivatePoolScope(const PrivatePoolScope&) = delete;
  PrivatePoolScope& operator=(const PrivatePoolScope&) = delete;

 private:
  const c10::DeviceIndex device_;
  const Id id_;
};

// A persistent workspace can outlive several recordings. Its pool retires
// with the allocation so that a larger replacement can reuse its budget
// even when the warmup pool remains live for the next recording.
struct PersistentAllocation {
  PersistentAllocation(c10::cuda::CUDAStream stream, std::int64_t bytes) {
    std::optional<PrivatePoolScope> scope;
    if (c10::cuda::CUDACachingAllocator::name() == "native") {
      pool.emplace();
      scope.emplace(pool->id(), stream);
    }
    try {
      data = at::empty({bytes}, at::device(at::kCUDA).dtype(at::kByte));
    } catch (...) {
      scope.reset();
      if (pool) {
        const std::lock_guard<std::mutex> device_wide(device_wide_mutex());
        const CleanupDeviceGuard guard(pool->device());
        pool.reset();
      }
      throw;
    }
  }

  ~PersistentAllocation() {
    if (pool) {
      const std::lock_guard<std::mutex> device_wide(device_wide_mutex());
      const CleanupDeviceGuard guard(pool->device());
      data.reset();
      pool.reset();
    }
  }

  std::optional<at::cuda::MemPool> pool;
  at::Tensor data;
};

// An interrupted submission may have enqueued work without recording its
// completion event. Drain only that stream and preserve the original error.
class DrainOnError {
 public:
  explicit DrainOnError(cudaStream_t stream) : stream_(stream) {}
  ~DrainOnError() noexcept {
    if (std::uncaught_exceptions() > exceptions_) {
      cudaStreamSynchronize(stream_);
    }
  }

 private:
  cudaStream_t stream_;
  int exceptions_ = std::uncaught_exceptions();
};

// An incomplete capture may keep allocator references to the graph.
// The session retains the object until a successful end is confirmed.
template <class Evaluate>
void capture_graph(at::cuda::CUDAGraph& graph,
                   decltype(at::cuda::graph_pool_handle()) pool,
                   bool& ended,
                   Evaluate&& evaluate) {
  ended = false;
  graph.capture_begin(pool, cudaStreamCaptureModeThreadLocal);
  try {
    evaluate();
  } catch (...) {
    try {
      graph.capture_end();
      ended = true;
    } catch (const c10::Error&) {
      // Preserve the evaluation error even if the stream cannot end capture.
    }
    throw;
  }
  graph.capture_end();
  ended = true;
}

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
#endif

// Frozen graph programs report the transient peak for each schedule as a
// linear function of the node and edge extents. The estimate includes outputs.
class GraphMemoryPlan {
 public:
  template <typename Read>
  explicit GraphMemoryPlan(const Read& read)
      : standard_(read("standard_bytes_per_node"),
                  read("standard_bytes_per_edge")),
        checkpoint_(read("checkpoint_bytes_per_node"),
                    read("checkpoint_bytes_per_edge")) {}

  bool use_checkpoint(int device,
                      std::int64_t nodes,
                      std::int64_t edges) const {
#ifdef DEEPMD_TORCH_HAS_CUDA
    const double peak = standard_.estimate(nodes, edges);
    if (checkpoint_.estimate(nodes, edges) >= peak) {
      return false;
    }
    return peak > GraphMemoryBudget(device).available * 0.92;
#else
    return false;
#endif
  }

 private:
  struct Cost {
    Cost(double node, double edge) : per_node(node), per_edge(edge) {
      if (!(node >= 0 && edge >= 0 && node + edge > 0 &&
            std::isfinite(node + edge))) {
        throw deepmd_exception("Invalid canonical checkpoint memory estimate");
      }
    }
    double estimate(std::int64_t nodes, std::int64_t edges) const {
      return nodes * per_node + edges * per_edge;
    }
    double per_node, per_edge;
  };

  const Cost standard_, checkpoint_;
};

}  // namespace runtime
}  // namespace deepmd
