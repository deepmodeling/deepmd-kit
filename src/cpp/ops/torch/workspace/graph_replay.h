// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <iostream>
#include <memory>
#include <utility>
#include <vector>

#include "canonical_profile.h"
#include "graph_resources.h"

#ifdef DEEPMD_TORCH_HAS_CUDA
#include <ATen/core/CachingHostAllocator.h>
#include <ATen/record_function.h>
#endif

namespace deepmd {
namespace runtime {

/**
 * @brief Replay repeated device-resident evaluations as one CUDA graph.
 *
 * A matching key replays the captured graph. With a stream-binding callback
 * and memory for a second workspace, up to two consecutive misses evaluate
 * eagerly while retaining the graph. Otherwise a different key starts a
 * warmup. The next call with that key attempts capture.
 *
 * Include every buffer address, extent and host scalar that shapes a launch
 * in the key. Capture requires a submission free of host synchronization.
 * Allocate temporary tensors inside the capture or keep them at addresses
 * covered by the key. Call invalidate before replacing model constants.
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
   * @param producer Optional callback binding the input producer to the
   * stream used for warmup and capture.
   */
  template <class Evaluate>
  void run(const Key& key,
           const int device,
           Evaluate&& evaluate,
           Producer producer = {}) {
#ifdef DEEPMD_TORCH_HAS_CUDA
    if (graph_ && key == key_) {
      misses_ = 0;
      replay();
      return;
    }
    // The final tally of a run and the initial tally of the next may
    // both request extra outputs. Retain the steady graph through this
    // boundary if a second workspace fits.
    if (graph_ && producer.bind_stream && misses_ < 2 &&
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
        capture(device, evaluate, producer)) {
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
  };

  c10::cuda::CUDAStream recording_stream(c10::DeviceIndex index) {
    if (!recorder_ || recorder_->get().device_index() != index) {
      recorder_.emplace(index);
    }
    return recorder_->get();
  }

  bool measure_pool(CapturePool::Id id) {
    const auto stats = c10::cuda::CUDACachingAllocator::getDeviceStats(device_);
    const auto& pools = stats.reserved_bytes_by_private_pools;
    const auto position = pools.find(id);
    pool_bytes_ = position == pools.end() ? 0 : position->second[0].current;
    if (!pool_) {
      return false;
    }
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
  }

  // Retired private blocks cannot serve an eager allocation or another
  // graph. Return this pool alone before planning a different layout.
  static void reclaim(CapturePool::Id id) {
    const std::lock_guard<std::mutex> device_wide(device_wide_mutex());
    c10::cuda::CUDACachingAllocator::emptyCache(id);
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
      const auto id = graph_->pool();
      graph_.reset();
      // Only an explicitly retained pool can serve a later capture. A
      // graph-owned pool becomes unreachable as soon as its graph retires.
      if (!pool_ && c10::cuda::CUDACachingAllocator::name() == "native") {
        reclaim(id);
      }
    }
    // A retained pool can outlive an interrupted warmup. Recheck the
    // budget before the next eager allocation even without an executable.
    if (pool_ && (pool == Pool::Release ||
                  pool_->caller != c10::cuda::getCurrentCUDAStream(device_) ||
                  !measure_pool(pool_->id))) {
      retire_pool();
    }
  }

 public:
  // Reuse free blocks only between incarnations of the executable. The
  // caller owns the results and the producer has its own input allocation.
  // Wait in both directions to preserve caller ordering without a host fence.
  template <class Evaluate>
  void warmup(Evaluate& evaluate, Producer producer) {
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
  template <class Evaluate>
  bool capture(const int device, Evaluate& evaluate, Producer producer) {
    const std::lock_guard<std::mutex> device_wide(device_wide_mutex());
    std::unique_ptr<at::cuda::CUDAGraph> graph;
    bool partial_graph_ended = false;
    try {
      const auto index = static_cast<c10::DeviceIndex>(device);
      const c10::cuda::CUDAGuard device_guard(index);
      if (device != device_) {
        local_done_ = at::cuda::CUDAEvent{};
        device_ = device;
      }
      const auto caller = c10::cuda::getCurrentCUDAStream(index);
      // Complete the caller's warmup before recording on a separate stream.
      caller.synchronize();
      const bool has_producer = producer.bind_stream != nullptr;
      if (!has_producer || (pool_ && pool_->caller != caller)) {
        pool_.reset();
      }
      // The allocator's public cache spans devices. Other streams can still
      // use its expandable segments while this device records a private graph.
      graph = std::make_unique<at::cuda::CUDAGraph>();
      // Kokkos can supply a blocking stream. Capturing there would make
      // the allocator's legacy-stream operations depend on the capture.
      // Record the producer, evaluator and consumer on one nonblocking
      // stream and replay the resulting graph on the caller's stream.
      const auto stream = recording_stream(index);
      const ProducerStream capture_stream(producer, stream);
      capture_graph(*graph, pool_ ? pool_->id : CapturePool::Id{},
                    partial_graph_ended, evaluate);
      C10_CUDA_CHECK(
          cudaGraphUpload(graph->raw_cuda_graph_exec(), stream.stream()));
      measure_pool(graph->pool());
    } catch (const std::exception& error) {
      pool_.reset();
      if (partial_graph_ended) {
        // No replay of this graph was enqueued. Its pool can be released
        // immediately; holding it alongside the eager buffers doubles the
        // live allocation near the capacity limit.
        const auto id = graph->pool();
        graph.reset();
        if (c10::cuda::CUDACachingAllocator::name() == "native") {
          c10::cuda::CUDACachingAllocator::emptyCache(id);
        }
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
    return true;
  }

 private:
  Key key_;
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

}  // namespace runtime
}  // namespace deepmd
