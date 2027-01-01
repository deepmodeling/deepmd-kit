// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAException.h>

#include <exception>
#include <mutex>

namespace deepmd::runtime {

// Evicting a cuFFT plan can synchronize the device. Serialize retirement
// with graph capture, including captures from concurrent training sessions.
inline std::mutex& device_wide_mutex() {
  static auto* const mutex = new std::mutex;
  return *mutex;
}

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

}  // namespace deepmd::runtime
