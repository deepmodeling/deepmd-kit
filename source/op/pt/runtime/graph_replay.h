// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <type_traits>
#include <vector>

#include "canonical_profile.h"
#include "errors.h"

#ifdef DEEPMD_TORCH_HAS_CUDA
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAEvent.h>
#include <ATen/cuda/CUDAGraph.h>
#include <ATen/ops/empty.h>
#include <ATen/record_function.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/version.h>

#include "cuda_execution_stream.h"

#if TORCH_VERSION_MAJOR > 2 || \
    (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 13)
#include <ATen/core/CachingHostAllocator.h>
#include <ATen/cuda/MemPool.h>
#define DEEPMD_GRAPH_PRIVATE_POOLS
#endif
#endif

namespace deepmd {
namespace ptexpt {

/**
 * @brief Lock of the operations of the backend that capture a CUDA graph or
 * wait for a whole device.
 *
 * A wait for a whole device is invalid while any stream of the device
 * captures, and it invalidates the capture. Every such operation of the
 * backend holds this lock, so models in different threads of one process
 * capture and replace their constants in turn. The lock outlives every model,
 * including one destroyed with the static objects of the process.
 */
inline std::mutex& device_wide_mutex() {
  static auto* const mutex = new std::mutex;
  return *mutex;
}

#ifdef DEEPMD_TORCH_HAS_CUDA
#ifdef DEEPMD_GRAPH_PRIVATE_POOLS
// Route only the requested stream. Nested scopes let a persistent allocation
// escape the transient pool used for graph warmup on the same stream.
class PrivatePoolScope {
 public:
  using Id = decltype(at::cuda::graph_pool_handle());

  PrivatePoolScope(Id id, c10::cuda::CUDAStream stream)
      : device_(stream.device_index()), id_(id) {
    c10::cuda::CUDACachingAllocator::beginAllocateToPool(
        device_, id_,
        [stream](cudaStream_t s) { return s == stream.stream(); });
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
#endif

// A persistent workspace can outlive several recordings. Its pool retires
// with the allocation so that a larger replacement can reuse its budget
// even when the warmup pool remains live for the next recording.
struct PersistentAllocation {
  PersistentAllocation(c10::cuda::CUDAStream stream, std::int64_t bytes) {
#ifdef DEEPMD_GRAPH_PRIVATE_POOLS
    std::optional<PrivatePoolScope> scope;
    if (c10::cuda::CUDACachingAllocator::name() == "native") {
      pool.emplace();
      scope.emplace(pool->id(), stream);
    }
#endif
    data = at::empty({bytes}, at::device(at::kCUDA).dtype(at::kByte));
  }

#ifdef DEEPMD_GRAPH_PRIVATE_POOLS
  ~PersistentAllocation() {
    if (pool) {
      const std::lock_guard<std::mutex> device_wide(device_wide_mutex());
      const CleanupDeviceGuard guard(pool->device());
      data.reset();
      pool.reset();
    }
  }

  std::optional<at::cuda::MemPool> pool;
#endif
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
    auto idle = reserved - stats.active_bytes[0].current;
#ifdef DEEPMD_GRAPH_PRIVATE_POOLS
    namespace allocator = c10::cuda::CUDACachingAllocator;
    if (allocator::name() == "native") {
      capacity = static_cast<std::size_t>(capacity *
                                          allocator::getMemoryFraction(device));
    }
    // A private pool can serve its owner's records only. Count the part
    // of the idle budget that is guaranteed to belong to the public pool.
    for (const auto& entry : stats.reserved_bytes_by_private_pools) {
      idle -= entry.second[0].current;
    }
#endif
    const auto reusable = std::max<std::int64_t>(0, idle);
    const auto committed = static_cast<std::size_t>(reserved - reusable);
    const auto remaining = capacity > committed ? capacity - committed : 0;
    available = std::min<std::size_t>(free + reusable, remaining);
    margin = reserve(capacity);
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

/**
 * @brief Replay repeated device-resident evaluations as one CUDA graph.
 *
 * Launching kernels dominates an evaluation of a small system. Two
 * evaluations over the same buffers, extents and host values launch the same
 * kernels with the same arguments, so the evaluation is captured into a CUDA
 * graph on the second consecutive call with the same key -- every buffer
 * address, extent and host value that shapes its launches -- and relaunched
 * as a whole while the key stays the same. A call with another key releases
 * the graph and evaluates eagerly.
 *
 * The evaluation must be free of host synchronization, and every device
 * tensor it uses beyond the caller's buffers must either be allocated inside
 * it, so that the graph owns them, or persist at an address that the key
 * covers; a replay repeats the launches of the capture without the host code
 * that made them, so every host value that shapes them belongs to the key.
 * The constants of the model are read where they reside at capture, so
 * whoever replaces them calls ``invalidate`` first. An evaluation that cannot
 * be captured runs eagerly instead (see ``capture``).
 *
 * Capture and device-wide waits are serialized by ``device_wide_mutex``.
 * Retiring a graph waits only for the work of its session, so a capture
 * on another thread can proceed meanwhile. A device-wide wait outside
 * the backend can invalidate a capture. Evaluations then run eagerly
 * if the stream cannot finish capture.
 */
class GraphReplay {
 public:
  using Key = std::vector<std::int64_t>;
  enum class Pool { Release, Retain };

  GraphReplay() = default;
#ifdef DEEPMD_TORCH_HAS_CUDA
  // A session that already orders all its submissions can share its
  // completion event. It must outlive the graph and cover every async use.
  explicit GraphReplay(at::cuda::CUDAEvent& completion)
      : shared_done_(&completion) {}
#endif
  GraphReplay(const GraphReplay&) = delete;
  GraphReplay& operator=(const GraphReplay&) = delete;

  ~GraphReplay() noexcept {
#ifdef DEEPMD_TORCH_HAS_CUDA
    // A caller may destroy its last session while a replay is in flight.
    try {
      release();
    } catch (const c10::Error& error) {
      std::cerr << "WARNING: CUDA graph retirement failed: "
                << error.what_without_backtrace() << std::endl;
    }
#endif
  }

  struct Producer {
    void* context;
    void (*bind_stream)(void*, void*);
  };

  /**
   * @brief Evaluate under ``key`` on the current stream of ``device``.
   *
   * @param key Every buffer address, extent and host value that shapes the
   * launches of ``evaluate``.
   * @param device Index of the CUDA device.
   * @param evaluate The evaluation, enqueued on the current stream.
   */
  template <class Evaluate>
  void run(const Key& key,
           const int device,
           Evaluate&& evaluate,
           Producer producer = {},
           bool retain = false) {
#ifdef DEEPMD_TORCH_HAS_CUDA
    if (graph_ && key == key_) {
      misses_ = 0;
      replay();
      return;
    }
    // The final tally of a run and the initial tally of the next may
    // both request extra outputs. Retain the steady graph through this
    // boundary if a second workspace fits.
    if (graph_ && !retain && producer.bind_stream && misses_ < 2 &&
        GraphMemoryBudget(device).has_headroom(pool_bytes_)) {
      ++misses_;
      evaluate();
      return;
    }
    misses_ = 0;
    if (key != key_) {
      // The key is recorded once the evaluation has completed, so that a
      // capture always follows an eager evaluation under the same key, which
      // has run every one-time step of the program (such as the folding of
      // its constants) outside the graph.
      release(Pool::Retain);
      key_.clear();
      failed_key_ = false;
      warmup(evaluate, producer);
      key_ = key;
      if (canonical_profiling()) {
        canonical_profile(device)
            << "event=replay scope=local state=eager reason=warmup\n";
      }
      return;
    }
    // A failed instantiation can hold graph memory past capture. Check
    // headroom before committing storage to this layout.
    if (!failed_key_ && can_capture(producer.bind_stream != nullptr) &&
        capture(device, evaluate, producer, retain)) {
      if (canonical_profiling()) {
        canonical_profile(device) << "event=replay scope=local state=graph"
                                  << " pool_bytes=" << pool_bytes_ << '\n';
      }
      replay();
    } else {
      if (!failed_key_ && canonical_profiling()) {
        canonical_profile(device) << "event=replay scope=local state=eager "
                                     "reason=capture_unavailable\n";
      }
      failed_key_ = true;
      retire_pool();
      evaluate();
    }
#else
    (void)key;
    (void)device;
    (void)producer;
    (void)retain;
    evaluate();
#endif
  }

  /**
   * @brief Release the graph, so that the next call evaluates eagerly.
   *
   * Called before the constants that a captured evaluation reads change.
   */
  void invalidate(Pool pool = Pool::Release) {
#ifdef DEEPMD_TORCH_HAS_CUDA
    release(pool);
    key_.clear();
#endif
  }

 private:
#ifdef DEEPMD_TORCH_HAS_CUDA
  // Older libtorch releases expose neither retained graphs nor executables.
  template <class Graph>
  static auto upload(Graph& graph, cudaStream_t stream, bool retain, int)
      -> decltype(graph.raw_cuda_graph_exec(),
                  graph.instantiate(),
                  graph.raw_cuda_graph()) {
    if (retain) {
      graph.instantiate();
    }
    C10_CUDA_CHECK(cudaGraphUpload(graph.raw_cuda_graph_exec(), stream));
    return retain ? graph.raw_cuda_graph() : nullptr;
  }

  template <class Graph>
  static cudaGraph_t upload(Graph&, cudaStream_t, bool, long) {
    return nullptr;
  }

  // The producer uses the same stream as libtorch for warmup and capture.
  class ProducerStream {
   public:
    ProducerStream(Producer producer, c10::cuda::CUDAStream stream)
        : stream_(stream), restore_{producer} {
      if (producer.bind_stream) {
        producer.bind_stream(producer.context, stream.stream());
      }
    }

   private:
    // Install the restore guard before calling a foreign stream binder.
    struct Restore {
      Producer producer;
      ~Restore() {
        if (producer.bind_stream) {
          producer.bind_stream(producer.context, nullptr);
        }
      }
    };
    c10::cuda::CUDAStreamGuard stream_;
    Restore restore_;
  };

  // Idle blocks are stream-local. Reuse the same pool and stream across
  // generations without retaining the executable or its transport state.
  struct CapturePool {
    using Id = decltype(at::cuda::graph_pool_handle());
    const c10::cuda::CUDAStream caller;
    const Id id;
    std::size_t limit = 0;

#ifdef DEEPMD_GRAPH_PRIVATE_POOLS
    explicit CapturePool(c10::cuda::CUDAStream caller)
        : caller(caller), id(at::cuda::graph_pool_handle()) {
      // A device MemPool alone does not keep the pinned host pool alive.
      // The host allocator retains a pool from begin through release.
      // End routing immediately without redirecting eager allocations.
      auto* host = at::getHostAllocator(at::kCUDA);
      host->begin_allocate_to_pool(id, [](c10::Stream) { return false; });
      host->end_allocate_to_pool(id);
      c10::cuda::CUDACachingAllocator::createOrIncrefPool(caller.device_index(),
                                                          id);
    }

    ~CapturePool() {
      c10::cuda::CUDACachingAllocator::releasePool(caller.device_index(), id);
      at::getHostAllocator(at::kCUDA)->release_pool(id);
    }

    CapturePool(const CapturePool&) = delete;
    CapturePool& operator=(const CapturePool&) = delete;
#endif
  };

  c10::cuda::CUDAStream recording_stream(c10::DeviceIndex index) {
    if (!recorder_ || recorder_->get().device_index() != index) {
      recorder_.emplace(index);
    }
    return recorder_->get();
  }

  bool measure_pool() {
#ifdef DEEPMD_GRAPH_PRIVATE_POOLS
    const auto stats = c10::cuda::CUDACachingAllocator::getDeviceStats(device_);
    const auto& pools = stats.reserved_bytes_by_private_pools;
    const auto position = pools.find(pool_->id);
    pool_bytes_ = position == pools.end() ? 0 : position->second[0].current;
    // Only a fixed fraction of the process budget can be held between
    // generations. The next collective capture vote checks the actual device
    // headroom once for all transient layouts in this generation.
    const auto capacity = static_cast<std::size_t>(
        at::cuda::getDeviceProperties(device_)->totalGlobalMem *
        c10::cuda::CUDACachingAllocator::getMemoryFraction(device_));
    const auto margin = GraphMemoryBudget::reserve(capacity);
    // A sequence of successively larger allocations can strand every
    // preceding block. Allow at most one extra warmup-sized workspace.
    if (pool_->limit == 0) {
      pool_->limit = 2 * pool_bytes_;
    }
    return pool_bytes_ <= std::min(pool_->limit, margin) &&
           static_cast<std::size_t>(stats.active_bytes[0].current) +
                   pool_bytes_ + margin <
               capacity;
#else
    return false;
#endif
  }

  // Retired private blocks cannot serve an eager allocation or another
  // graph. Return this pool alone before planning a different layout.
  static void reclaim(CapturePool::Id id) {
#ifdef DEEPMD_GRAPH_PRIVATE_POOLS
    const std::lock_guard<std::mutex> device_wide(device_wide_mutex());
    c10::cuda::CUDACachingAllocator::emptyCache(id);
#endif
  }

  void retire_pool() {
    if (pool_) {
      const auto id = pool_->id;
      pool_.reset();
      reclaim(id);
    }
  }

  void release(Pool pool = Pool::Release) {
    if (!graph_ && !pool_) {
      return;
    }
    const c10::cuda::CUDAGuard device_guard(
        static_cast<c10::DeviceIndex>(device_));
    if (graph_) {
      // The last launch covers all uses of this executable's private pool,
      // even if the caller changed streams or destroyed the launch stream.
      (shared_done_ ? *shared_done_ : local_done_).synchronize();
      source_ = nullptr;
#ifdef DEEPMD_GRAPH_PRIVATE_POOLS
      const auto id = graph_->pool();
#endif
      graph_.reset();
      // Borrowers must drop the old handle during eager warmup as well.
      ++revision_;
#ifdef DEEPMD_GRAPH_PRIVATE_POOLS
      if (!pool_ && pool == Pool::Release &&
          c10::cuda::CUDACachingAllocator::name() == "native") {
        reclaim(id);
      }
#endif
    }
    // A retained pool can outlive an interrupted warmup. Recheck the
    // budget before the next eager allocation even without an executable.
    if (pool_ && (pool == Pool::Release ||
                  pool_->caller != c10::cuda::getCurrentCUDAStream(device_) ||
                  !measure_pool())) {
      retire_pool();
    }
  }

 public:
  // Reuse free blocks only between incarnations of the executable. The
  // caller owns the results and the producer has its own input allocation.
  // Wait in both directions to preserve caller ordering without a host fence.
  template <class Evaluate>
  void warmup(Evaluate& evaluate, Producer producer) {
#ifdef DEEPMD_GRAPH_PRIVATE_POOLS
    const auto caller = c10::cuda::getCurrentCUDAStream();
    if (pool_ && !graph_ &&
        (!producer.bind_stream || pool_->caller != caller)) {
      retire_pool();
    }
    if (producer.bind_stream && !graph_ && !pool_ && !abandoned_ &&
        c10::cuda::CUDACachingAllocator::name() == "native" &&
        GraphMemoryBudget(caller.device_index()).has_headroom(0)) {
      if (caller.device_index() != device_) {
        local_done_ = at::cuda::CUDAEvent{};
        device_ = caller.device_index();
      }
      pool_.emplace(caller);
    }
    if (pool_ && !graph_) {
      const auto stream = recording_stream(caller.device_index());
      at::cuda::CUDAEvent ready, finished;
      ready.record(pool_->caller);
      ready.block(stream);
      const ProducerStream binding(producer, stream);
      const PrivatePoolScope scope(pool_->id, stream);
      const DrainOnError drain(stream.stream());
      evaluate();
      finished.record(stream);
      finished.block(pool_->caller);
      return;
    }
#endif
    evaluate();
  }

  bool can_capture(bool has_producer) const {
    return !abandoned_ &&
           (!has_producer || GraphMemoryBudget().has_headroom(0));
  }

  void replay() {
    RECORD_USER_SCOPE("deepmd::canonical_graph_replay");
    if (shared_done_) {
      graph_->replay();
      return;
    }
    const auto stream = c10::cuda::getCurrentCUDAStream(device_);
    const DrainOnError drain(stream.stream());
    graph_->replay();
    local_done_.record(stream);
  }

  /**
   * @brief Capture ``evaluate`` into a graph, which becomes the graph of the
   * current key only once its capture has ended.
   *
   * If the evaluation fails but the stream finishes capture, the partial
   * graph can release its private pool before the eager retry. Another key
   * can capture after its eager warmup. If CUDA cannot finish capture, the
   * allocator may still refer to its graph, which stays alive for the model.
   *
   * @return Whether the capture succeeded.
   */
  template <class Evaluate, class Graph = at::cuda::CUDAGraph>
  bool capture(const int device,
               Evaluate& evaluate,
               Producer producer,
               bool retain = false) {
    const std::lock_guard<std::mutex> device_wide(device_wide_mutex());
    std::unique_ptr<Graph> graph;
    cudaGraph_t source = nullptr;
    bool partial_graph_ended = false;
    try {
      const auto index = static_cast<c10::DeviceIndex>(device);
      const c10::cuda::CUDAGuard device_guard(index);
      if (device != device_) {
        local_done_ = at::cuda::CUDAEvent{};
      }
      const auto caller = c10::cuda::getCurrentCUDAStream(index);
      // Complete the caller's warmup before recording on a separate stream.
      caller.synchronize();
      const bool has_producer = producer.bind_stream != nullptr;
      namespace alloc = c10::cuda::CUDACachingAllocator;
      if (!has_producer || (pool_ && pool_->caller != caller)) {
        pool_.reset();
      }
      if (!pool_) {
        alloc::emptyCache();
      }
      const auto before =
          pool_ ? 0 : alloc::getDeviceStats(device).reserved_bytes[0].current;
      if constexpr (std::is_constructible_v<Graph, bool>) {
        graph = std::make_unique<Graph>(retain);
      } else {
        retain = false;
        graph = std::make_unique<Graph>();
      }
      // Kokkos can supply a blocking stream. Capturing there would make
      // the allocator's legacy-stream operations depend on the capture.
      // Record the producer, evaluator and consumer on one nonblocking
      // stream and replay the resulting graph on the caller's stream.
      const auto stream = recording_stream(index);
      const ProducerStream capture_stream(producer, stream);
      graph->capture_begin(pool_ ? pool_->id : CapturePool::Id{},
                           cudaStreamCaptureModeThreadLocal);
      try {
        evaluate();
      } catch (...) {
        // End the capture the failure interrupted, so that the stream leaves
        // capture mode; the failure of the evaluation is the one reported.
        try {
          graph->capture_end();
          partial_graph_ended = true;
        } catch (const c10::Error&) {
        }
        throw;
      }
      graph->capture_end();
      partial_graph_ended = true;
      source = upload(*graph, stream.stream(), retain, 0);
      if (pool_) {
        measure_pool();
      } else {
        const auto reserved =
            alloc::getDeviceStats(device).reserved_bytes[0].current;
        pool_bytes_ = std::max<std::int64_t>(0, reserved - before);
      }
    } catch (const std::exception& error) {
      pool_.reset();
      if (partial_graph_ended) {
        // No replay of this graph was enqueued. Its pool can be released
        // immediately; holding it alongside the eager buffers doubles the
        // live allocation near the capacity limit.
        graph.reset();
        c10::cuda::CUDACachingAllocator::emptyCache();
      } else {
        abandoned_ = std::move(graph);
      }
      const auto* const c10_error = dynamic_cast<const c10::Error*>(&error);
      std::cerr << "WARNING: deepmd-kit could not capture the evaluation into "
                   "a CUDA graph ("
                << (c10_error != nullptr ? c10_error->what_without_backtrace()
                                         : error.what())
                << (partial_graph_ended
                        ? "); evaluating this buffer layout without replay."
                        : "); later evaluations run without graph replay.")
                << std::endl;
      return false;
    }
    graph_ = std::move(graph);
    source_ = source;
    ++revision_;
    device_ = device;
    return true;
  }

  bool matches(const Key& key) const { return graph_ && key_ == key; }
  cudaGraph_t source(const Key& key) const {
    return matches(key) ? source_ : nullptr;
  }
  std::uint64_t revision() const { return revision_; }

  // A second tally must also fit during warmup, before either slot has
  // captured. Near capacity, release the other slot's private blocks.
  void make_room() {
    if (pool_ && !graph_) {
      measure_pool();
    }
    if ((pool_ || graph_) &&
        !GraphMemoryBudget(device_).has_headroom(pool_bytes_)) {
      invalidate();
    }
  }

 private:
  Key key_;
  cudaGraph_t source_ = nullptr;
  std::uint64_t revision_ = 0;
  int device_ = 0;
  bool failed_key_ = false;
  int misses_ = 0;
  std::size_t pool_bytes_ = 0;
  std::optional<ExecutionStream> recorder_;
  std::optional<CapturePool> pool_;
  at::cuda::CUDAEvent local_done_;
  const at::cuda::CUDAEvent* const shared_done_ = nullptr;
  std::unique_ptr<at::cuda::CUDAGraph> graph_;
  std::unique_ptr<at::cuda::CUDAGraph> abandoned_;
#endif
};

}  // namespace ptexpt
}  // namespace deepmd

#undef DEEPMD_GRAPH_PRIVATE_POOLS
