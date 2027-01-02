// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <list>
#include <mutex>

namespace deepmd {

// Cleanup can run on a device other than the allocation device, or during
// runtime teardown. It restores the caller's device without throwing.
class CleanupDeviceGuard {
 public:
  explicit CleanupDeviceGuard(int device) noexcept {
    int active;
    if (cudaGetDevice(&active) == cudaSuccess && active != device &&
        cudaSetDevice(device) == cudaSuccess) {
      previous_ = active;
    }
  }

  ~CleanupDeviceGuard() {
    if (previous_ >= 0) {
      cudaSetDevice(previous_);
    }
  }

 private:
  int previous_ = -1;
};

// PyTorch can synchronize an expandable segment's allocation stream or
// record a deferred event after the session releases its last tensor. Keep
// the streams alive for the process and lease each one exclusively. The
// PyTorch round-robin pool can assign a capturing stream to unrelated work.
class ExecutionStream {
 public:
  explicit ExecutionStream(c10::DeviceIndex device, bool high_priority = false)
      : slot_(pool().acquire(device, high_priority)) {}

  ExecutionStream(const ExecutionStream&) = delete;
  ExecutionStream& operator=(const ExecutionStream&) = delete;

  ~ExecutionStream() {
    // A failed capture may leave a stream unusable until capture ends.
    const CleanupDeviceGuard guard(slot_.device);
    cudaStreamCaptureStatus status;
    if (cudaStreamIsCapturing(slot_.stream, &status) == cudaSuccess &&
        status == cudaStreamCaptureStatusNone) {
      const std::lock_guard<std::mutex> lock(pool().mutex);
      slot_.available = true;
    }
  }

  c10::cuda::CUDAStream get() const {
    return c10::cuda::getStreamFromExternal(slot_.stream, slot_.device);
  }

 private:
  struct Slot {
    Slot(c10::DeviceIndex device, bool high_priority)
        : device(device), high_priority(high_priority) {
      const c10::cuda::CUDAGuard guard(device);
      int priority = 0;
      if (high_priority) {
        C10_CUDA_CHECK(cudaDeviceGetStreamPriorityRange(nullptr, &priority));
      }
      C10_CUDA_CHECK(cudaStreamCreateWithPriority(
          &stream, cudaStreamNonBlocking, priority));
    }

    const c10::DeviceIndex device;
    const bool high_priority;
    cudaStream_t stream;
    bool available = false;
  };

  struct Pool {
    Slot& acquire(c10::DeviceIndex device, bool high_priority) {
      const std::lock_guard<std::mutex> lock(mutex);
      for (auto& slot : slots) {
        if (slot.available && slot.device == device &&
            slot.high_priority == high_priority) {
          slot.available = false;
          return slot;
        }
      }
      return slots.emplace_back(device, high_priority);
    }

    std::mutex mutex;
    std::list<Slot> slots;
  };

  static Pool& pool() {
    static auto* const streams = new Pool;
    return *streams;
  }

  Slot& slot_;
};
}  // namespace deepmd
