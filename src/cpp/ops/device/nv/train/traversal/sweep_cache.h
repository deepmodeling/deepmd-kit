// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/record_function.h>
#include <c10/cuda/CUDAException.h>

#include <array>
#include <cstdint>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

#include "device/nv/workspace/graph_resources.h"
#include "device/nv/workspace/streams.h"
#include "program.cuh"

namespace deepmd::training {

// Each thread can revisit a short cycle of allocator addresses. The
// executable owns only device commands. All tensors, including scratch and
// the activation tape, are acquired by the current invocation before lookup.
class SweepCache {
 public:
  struct Key {
    int device = -1;
    std::vector<Index> layout;

    bool operator==(const Key& other) const {
      return device == other.device && layout == other.layout;
    }
  };

  template <class Emit>
  void run(const Key& key, cudaStream_t stream, Emit emit) {
    ++clock_;
    auto* oldest = &slots_.front();
    for (auto& slot : slots_) {
      if (slot.recording && slot.recording->key == key) {
        slot.last_use = clock_;
        slot.recording->launch(stream, emit);
        return;
      }
      if (slot.last_use < oldest->last_use) {
        oldest = &slot;
      }
    }

    // Eager visits complete cuBLASLt tuning without evicting a recording
    // for every transient allocator address. Replace only a layout unused
    // throughout the candidate's warm-up interval.
    auto& trial = candidate(key, oldest->last_use);
    if (trial.visits < 3) {
      emit(stream);
      ++trial.visits;
      return;
    }
    auto& recording = oldest->recording.emplace(std::move(trial.key));
    trial = {};
    oldest->last_use = clock_;
    recording.capture(emit);
    recording.launch(stream, emit);
  }

 private:
  struct Recording {
    Key key;
    cudaGraphExec_t graph = nullptr;

    explicit Recording(Key key) : key(std::move(key)) {}
    Recording(const Recording&) = delete;
    Recording& operator=(const Recording&) = delete;

    ~Recording() {
      if (graph) {
        const deepmd::CleanupDeviceGuard guard(key.device);
        cudaGraphExecDestroy(graph);
      }
    }

    template <class Emit>
    void launch(cudaStream_t stream, Emit emit) {
      if (graph) {
        RECORD_USER_SCOPE("deepmd_train::graph_launch");
        check_cuda(cudaGraphLaunch(graph, stream));
      } else {
        emit(stream);
      }
    }

    template <class Emit>
    void capture(Emit emit) {
      RECORD_USER_SCOPE("deepmd_train::graph_capture");
      deepmd::ExecutionStream session(key.device);
      const auto stream = session.get().stream();
      const std::lock_guard<std::mutex> lock(
          deepmd::runtime::device_wide_mutex());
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

  struct Slot {
    std::optional<Recording> recording;
    uint64_t last_use = 0;
  };

  struct Candidate {
    Key key;
    uint64_t first_use = 0;
    int visits = 0;
  };

  Candidate& candidate(const Key& key, uint64_t oldest_use) {
    auto* oldest = &pending_.front();
    for (auto& trial : pending_) {
      if (trial.key == key) {
        if (trial.first_use < oldest_use) {
          trial.first_use = clock_;
          trial.visits = 0;
        }
        return trial;
      }
      if (trial.first_use < oldest->first_use) {
        oldest = &trial;
      }
    }
    *oldest = {key, clock_};
    return *oldest;
  }

  static constexpr size_t capacity = 4;
  std::array<Slot, capacity> slots_;
  std::array<Candidate, capacity> pending_;
  uint64_t clock_ = 0;
};

}  // namespace deepmd::training
