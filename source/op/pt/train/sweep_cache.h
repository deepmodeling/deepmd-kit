// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/record_function.h>
#include <c10/cuda/CUDAException.h>

#include <array>
#include <mutex>
#include <optional>
#include <vector>

#include "program.cuh"
#include "runtime/graph_replay.h"

namespace deepmd::training {

// Each thread can revisit a short cycle of allocator addresses. The
// executable owns only device commands. All tensors, including scratch and
// the activation tape, are acquired by the current invocation before lookup.
class SweepCache {
 public:
  using Key = std::vector<Index>;

  template <class Emit>
  void run(const Key& key, cudaStream_t stream, Emit emit) {
    for (auto& slot : slots_) {
      if (!slot || slot->key != key) {
        continue;
      }
      // Exact-layout eager visits complete cuBLASLt tuning and avoid
      // capturing short runs of a transient batch shape.
      if (slot->warmups && --slot->warmups == 0) {
        slot->capture(emit);
      }
      if (slot->graph) {
        RECORD_USER_SCOPE("deepmd_train::graph_launch");
        check_cuda(cudaGraphLaunch(slot->graph, stream));
      } else {
        emit(stream);
      }
      return;
    }
    emit(stream);
    slots_[next_].emplace(key);
    next_ = (next_ + 1) % slots_.size();
  }

 private:
  struct Recording {
    Key key;
    int warmups = 3;
    cudaGraphExec_t graph = nullptr;

    explicit Recording(const Key& key) : key(key) {}
    Recording(const Recording&) = delete;
    Recording& operator=(const Recording&) = delete;

    ~Recording() {
      if (graph) {
        const deepmd::CleanupDeviceGuard guard(key.front());
        cudaGraphExecDestroy(graph);
      }
    }

    template <class Emit>
    void capture(Emit emit) {
      RECORD_USER_SCOPE("deepmd_train::graph_capture");
      deepmd::ExecutionStream session(key.front());
      const auto stream = session.get().stream();
      const std::lock_guard<std::mutex> lock(
          deepmd::ptexpt::device_wide_mutex());
      cudaGraph_t commands = nullptr;
      check_cuda(
          cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
      try {
        emit(stream);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      } catch (...) {
        cudaStreamEndCapture(stream, &commands);
        if (commands) {
          cudaGraphDestroy(commands);
        }
        throw;
      }
      auto status = cudaStreamEndCapture(stream, &commands);
      cudaGraphExec_t instance = nullptr;
      if (status == cudaSuccess) {
        status = cudaGraphInstantiateWithFlags(&instance, commands, 0);
        cudaGraphDestroy(commands);
      }
      // No command has run yet. An invalidated capture or exhausted graph
      // storage disables this recording until its key is evicted. Unrelated
      // asynchronous errors and execution failures must reach the caller.
      if (status == cudaErrorStreamCaptureInvalidated ||
          status == cudaErrorMemoryAllocation) {
        const auto pending = cudaGetLastError();
        if (pending != status) {
          check_cuda(pending);
        }
        return;
      }
      check_cuda(status);
      graph = instance;
    }
  };

  std::array<std::optional<Recording>, 4> slots_;
  size_t next_ = 0;
};

}  // namespace deepmd::training
