// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <memory>
#include <mutex>
#include <vector>

#include "canonical_profile.h"
#include "errors.h"

#ifdef DEEPMD_TORCH_HAS_CUDA
#include <ATen/cuda/CUDAEvent.h>
#include <ATen/cuda/CUDAGraph.h>
#include <ATen/record_function.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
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
    size_t available, total;
    C10_CUDA_CHECK(cudaMemGetInfo(&available, &total));
    const auto stats = c10::cuda::CUDACachingAllocator::getDeviceStats(device);
    const auto reusable = std::max<std::int64_t>(
        0, stats.reserved_bytes[0].current - stats.active_bytes[0].current);
    // Allocator rounding and graph-pool segmentation consume part of the
    // available space. Idle allocator blocks contribute to the budget.
    return peak > (available + reusable) * 0.92;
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
 * A capture waits for the whole device under ``device_wide_mutex``. Retiring
 * a graph waits only for the work of its session, so a capture on another
 * thread can proceed meanwhile. CUDA work outside the backend that waits for
 * the whole device during capture invalidates it, and the replay then
 * evaluates eagerly if the stream cannot finish capture.
 */
class GraphReplay {
 public:
  using Key = std::vector<std::int64_t>;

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
        has_headroom(pool_bytes_)) {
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
      release();
      key_.clear();
      failed_key_ = false;
      evaluate();
      key_ = key;
      if (canonical_profiling()) {
        canonical_profile(device)
            << "event=replay scope=local state=eager reason=warmup\n";
      }
      return;
    }
    // The eager workspace still occupies its cached blocks. Measure
    // headroom before transferring them to a private pool. If graph
    // instantiation runs out of memory, that pool can outlive capture
    // and prevent even the eager evaluation from reclaiming its rows.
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
  void invalidate() {
#ifdef DEEPMD_TORCH_HAS_CUDA
    release();
    key_.clear();
#endif
  }

 private:
#ifdef DEEPMD_TORCH_HAS_CUDA
  // Older libtorch releases do not expose the instantiated executable.
  template <class Graph>
  static auto upload(Graph& graph, cudaStream_t stream, int)
      -> decltype(graph.raw_cuda_graph_exec(), void()) {
    C10_CUDA_CHECK(cudaGraphUpload(graph.raw_cuda_graph_exec(), stream));
  }

  template <class Graph>
  static void upload(Graph&, cudaStream_t, long) {}

  static bool has_headroom(std::size_t workspace) {
    std::size_t free, total;
    C10_CUDA_CHECK(cudaMemGetInfo(&free, &total));
    return free > workspace + total / 20;
  }

  void release() {
    if (graph_) {
      // The last launch covers all uses of this executable's private pool,
      // even if the caller changed streams or destroyed the launch stream.
      const c10::cuda::CUDAGuard device_guard(
          static_cast<c10::DeviceIndex>(device_));
      (shared_done_ ? *shared_done_ : local_done_).synchronize();
      graph_.reset();
      local_done_ = at::cuda::CUDAEvent{};
    }
  }

 public:
  bool can_capture(bool has_producer) const {
    return !abandoned_ && (!has_producer || has_headroom(0));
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
    // The cached blocks of the eager evaluations are released before the
    // graph allocates its private pool, so the pool takes their place in
    // device memory instead of adding to it.
    std::unique_ptr<at::cuda::CUDAGraph> graph;
    bool partial_graph_ended = false;
    try {
      c10::cuda::device_synchronize();
      c10::cuda::CUDACachingAllocator::emptyCache();
      const auto before =
          c10::cuda::CUDACachingAllocator::getDeviceStats(device)
              .reserved_bytes[0]
              .current;
      graph = std::make_unique<at::cuda::CUDAGraph>();
      // Kokkos can supply a blocking stream. Capturing there would make
      // the allocator's legacy-stream operations depend on the capture.
      // Record the producer, evaluator and consumer on one nonblocking
      // stream and replay the resulting graph on the caller's stream.
      const auto stream = c10::cuda::getStreamFromPool(
          false, static_cast<c10::DeviceIndex>(device));
      const c10::cuda::CUDAStreamGuard capture_stream(stream);
      struct RestoreStream {
        Producer producer;
        ~RestoreStream() {
          if (producer.bind_stream) {
            producer.bind_stream(producer.context, nullptr);
          }
        }
      } restore{producer};
      if (producer.bind_stream) {
        producer.bind_stream(producer.context, stream.stream());
      }
      graph->capture_begin({0, 0}, cudaStreamCaptureModeThreadLocal);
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
      upload(*graph, stream.stream(), 0);
      const auto after = c10::cuda::CUDACachingAllocator::getDeviceStats(device)
                             .reserved_bytes[0]
                             .current;
      pool_bytes_ = std::max<std::int64_t>(0, after - before);
    } catch (const std::exception& error) {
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
    device_ = device;
    return true;
  }

 private:
  Key key_;
  int device_ = 0;
  bool failed_key_ = false;
  int misses_ = 0;
  std::size_t pool_bytes_ = 0;
  at::cuda::CUDAEvent local_done_;
  const at::cuda::CUDAEvent* const shared_done_ = nullptr;
  std::unique_ptr<at::cuda::CUDAGraph> graph_;
  std::unique_ptr<at::cuda::CUDAGraph> abandoned_;
#endif
};

}  // namespace ptexpt
}  // namespace deepmd
