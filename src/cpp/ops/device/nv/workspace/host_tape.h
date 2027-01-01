// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "device/cpu/workspace/host_memory.h"
#include "workspace.h"

namespace deepmd::workspace {

// The layer history uses direct DMA when the whole allocation fits its
// pinning budget. Staged transfers require two pinned 16 MiB buffers per
// model owner even when the history is pageable. The owner joins every
// outstanding transfer before reusing a sheet or changing its allocation.
class HostTape {
 public:
  HostTape() = default;
  HostTape(const HostTape&) = delete;
  HostTape& operator=(const HostTape&) = delete;

  struct Traffic {
    Index h2d_bytes = 0, d2h_bytes = 0;
    Index h2d_calls = 0, d2h_calls = 0;
    Index h2d_copies = 0, d2h_copies = 0;
  };

  // The seed occupies entry zero. Interaction layers follow in forward
  // order, including the reads issued by later layer reconstructions.
  void trace(std::vector<Traffic>* traffic) { traffic_ = traffic; }

  bool direct() const { return history_.get_deleter().pinned; }
  Index capacity() const { return capacity_; }

  Index pin_limit = std::numeric_limits<Index>::max();

  Index direct_limit(Index device_bytes, Index local_ranks) const {
    return pin_budget(device_bytes, deepmd::available_host_memory(local_ranks));
  }

  // A model owner serializes host submissions. The copy streams use
  // separate staging buffers. A submission that fails between issue and
  // join must retire any queued DMA before the owner can reuse its arena.
  struct Submission {
    HostTape* tape;
    ~Submission() {
      if (tape) {
        tape->drain();
        tape->trace(nullptr);
      }
    }
  };

  Index limit(Index local_ranks) const {
    return history_budget(deepmd::available_host_memory(local_ranks));
  }

  void reserve(Index bytes, Index device_bytes, Index local_ranks) {
    // Even a reusable allocation can have different layer offsets.
    aggregate_room_.clear();
    if (!bytes && !capacity_) {
      return;
    }
    const Index available = deepmd::available_host_memory(local_ranks);
    const Index pin = pin_budget(device_bytes, available);
    // The initial allowance also covers small changes in local ownership
    // after the other ranks have populated their histories.
    if (!capacity_) {
      allowance_ = available / 2;
    }
    if (fits_allocation(capacity_, bytes) &&
        (direct() ? capacity_ <= pin : bytes > pin)) {
      return;
    }
    require(bytes <= history_budget(available),
            "Insufficient free host memory for layer history");
    for (auto& lane : lanes_) {
      if (lane.stream) {
        check_cuda(cudaStreamSynchronize(lane.stream));
      }
      if (bytes <= pin) {
        lane.release_staging();
      }
    }
    history_ = Storage(nullptr, Release{false});
    capacity_ = 0;
    if (!bytes) {
      return;
    }
    // The per-owner budget scales with the device and the host allowance.
    // Other ranks and the operating system retain most of the free pages.
    if (bytes <= pin) {
      void* ptr = nullptr;
      const auto status = cudaHostAlloc(&ptr, bytes, cudaHostAllocDefault);
      if (status == cudaSuccess) {
        history_ = Storage(static_cast<unsigned char*>(ptr), Release{true});
      } else if (status == cudaErrorMemoryAllocation) {
        // The host can have a smaller page-lock quota than its free memory.
        pin_failed_limit_ = std::min(pin_failed_limit_, bytes - 1);
        const auto error = cudaGetLastError();
        if (error != cudaErrorMemoryAllocation) {
          check_cuda(error);
        }
      } else {
        check_cuda(status);
      }
    }
    if (!history_) {
      history_ = Storage(new unsigned char[bytes], Release{false});
    }
    if (direct()) {
      lanes_[0].prepare(false);
    } else {
      for (auto& lane : lanes_) {
        lane.prepare(true);
      }
    }
    capacity_ = bytes;
  }

  void save(cudaStream_t stream,
            Index start,
            const float* device,
            Index count,
            size_t layer = 0) {
    transfer<false>(stream, start, device, count, layer);
  }

  void load(cudaStream_t stream,
            Index start,
            float* device,
            Index count,
            size_t layer = 0) {
    transfer<true>(stream, start, device, count, layer);
  }

  void wait(cudaStream_t stream) {
    for (auto& lane : lanes_) {
      if (!lane.pending) {
        continue;
      }
      check_cuda(cudaStreamWaitEvent(stream, lane.done, 0));
      lane.pending = false;
    }
  }

  // The next aggregate is the only host read whose destination is not
  // yet allocated. The first sweep measures its lifetime. Later sweeps
  // can stage a prefix above all live sheets in the same allocation.
  struct Aggregate {
    Index previous_peak = -1;
    Index staged = 0;
    float* prefix = nullptr;
  };

  void prefetch(cudaStream_t stream,
                WorkspaceArena& arena,
                Aggregate& pending,
                size_t layer,
                Index start,
                Index count) {
    if (direct()) {
      return;
    }
    if (layer >= aggregate_room_.size()) {
      aggregate_room_.resize(layer + 1, -1);
    }
    const Index room = aggregate_room_[layer];
    if (room < 0) {
      pending.previous_peak = arena.begin_interval();
      return;
    }
    // Only the last fragment may be shorter than a staging page.
    constexpr Index page = chunk / sizeof(float);
    pending.staged = room >= count ? count : room / page * page;
    if (pending.staged) {
      auto window = arena;
      pending.prefix = window.edge_scratch(pending.staged);
      load(stream, start, pending.prefix, pending.staged, layer);
    }
  }

  void restore(cudaStream_t stream,
               WorkspaceArena& arena,
               Aggregate& pending,
               size_t layer,
               Index start,
               float* output,
               Index count) {
    if (pending.previous_peak >= 0) {
      aggregate_room_[layer] = arena.end_interval(pending.previous_peak);
    }
    const Index prefix = pending.staged;
    if (prefix) {
      wait(stream);
      check_cuda(cudaMemcpyAsync(output, pending.prefix, prefix * sizeof(float),
                                 cudaMemcpyDeviceToDevice, stream));
    }
    if (prefix < count) {
      load(stream, start + prefix * sizeof(float), output + prefix,
           count - prefix, layer);
    }
    pending = {};
  }

 private:
  struct Release {
    bool pinned;
    void operator()(unsigned char* ptr) const noexcept {
      if (pinned) {
        cudaFreeHost(ptr);
      } else {
        delete[] ptr;
      }
    }
  };
  using Storage = std::unique_ptr<unsigned char[], Release>;

  // Reusable pages count toward the share but cannot ratchet its ceiling
  // upward. A larger free share can independently raise the allowance.
  Index history_budget(Index available) const {
    const Index ceiling = std::max(allowance_, available / 2);
    return std::max(capacity_, std::min(ceiling, (available + capacity_) / 2));
  }

  Index pin_budget(Index device_bytes, Index available) const {
    return std::min({device_bytes / 16, (available + capacity_) / 16, pin_limit,
                     pin_failed_limit_});
  }

  static constexpr Index chunk = 16 * 1024 * 1024;
  static constexpr int buffers = 2;

  struct Lane {
    cudaStream_t stream = nullptr;
    cudaEvent_t ready = nullptr, done = nullptr;
    void* pinned = nullptr;
    bool pending = false;

    void prepare(bool staged) {
      if (!stream) {
        check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
      }
      if (!ready) {
        check_cuda(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
      }
      if (!done) {
        check_cuda(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
      }
      if (staged && !pinned) {
        const auto status = cudaHostAlloc(&pinned, chunk, cudaHostAllocDefault);
        if (status == cudaErrorMemoryAllocation) {
          throw std::runtime_error(
              "Staged layer history requires two 16 MiB pinned host buffers "
              "per model. Check the available host memory and page-lock "
              "quota.");
        }
        check_cuda(status);
      }
    }

    void release_staging() noexcept {
      if (pinned) {
        cudaFreeHost(pinned);
        pinned = nullptr;
      }
    }

    ~Lane() {
      if (stream) {
        cudaStreamSynchronize(stream);
      }
      release_staging();
      if (ready) {
        cudaEventDestroy(ready);
      }
      if (done) {
        cudaEventDestroy(done);
      }
      if (stream) {
        cudaStreamDestroy(stream);
      }
    }
  };

  struct Copy {
    void* dst;
    const void* src;
    Index bytes;
    static void CUDART_CB run(void* arg) {
      std::unique_ptr<Copy> copy(static_cast<Copy*>(arg));
      std::memcpy(copy->dst, copy->src, copy->bytes);
    }
  };

  void drain() noexcept {
    for (auto& lane : lanes_) {
      if (lane.pending) {
        cudaStreamSynchronize(lane.stream);
      }
      lane.pending = false;
    }
  }

  template <bool Restore>
  void transfer(cudaStream_t stream,
                Index start,
                std::conditional_t<Restore, float*, const float*> device,
                Index count,
                size_t layer) {
    constexpr Index element = sizeof(float);
    require(start >= 0 && start <= capacity_ && count >= 0 &&
                count <= (capacity_ - start) / element,
            "Invalid host history range");
    const Index bytes = count * element;
    const Index block = direct() ? bytes : chunk;
    if (traffic_ && bytes) {
      auto& t = traffic_->at(layer);
      const Index copies = 1 + (bytes - 1) / block;
      (Restore ? t.h2d_bytes : t.d2h_bytes) += bytes;
      (Restore ? t.h2d_copies : t.d2h_copies) += copies;
      ++(Restore ? t.h2d_calls : t.d2h_calls);
    }
    for (int slot = 0; slot < buffers && slot * block < bytes; ++slot) {
      auto& lane = lanes_[slot];
      lane.pending = true;
      check_cuda(cudaEventRecord(lane.ready, stream));
      check_cuda(cudaStreamWaitEvent(lane.stream, lane.ready, 0));
      for (Index i = slot * block; i < bytes; i += buffers * block) {
        const Index n = std::min(block, bytes - i);
        auto* host = history_.get() + start + i;
        auto* ptr = device + i / element;
        void* dma = direct() ? host : lane.pinned;
        if constexpr (!Restore) {
          check_cuda(cudaMemcpyAsync(dma, ptr, n, cudaMemcpyDeviceToHost,
                                     lane.stream));
        }
        if (!direct()) {
          auto copy = std::make_unique<Copy>(Restore ? Copy{dma, host, n}
                                                     : Copy{host, dma, n});
          check_cuda(cudaLaunchHostFunc(lane.stream, Copy::run, copy.get()));
          copy.release();
        }
        if constexpr (Restore) {
          check_cuda(cudaMemcpyAsync(ptr, dma, n, cudaMemcpyHostToDevice,
                                     lane.stream));
        }
      }
      check_cuda(cudaEventRecord(lane.done, lane.stream));
    }
  }

  Index capacity_ = 0;
  Index allowance_ = 0;
  Index pin_failed_limit_ = std::numeric_limits<Index>::max();
  std::vector<Index> aggregate_room_;
  std::vector<Traffic>* traffic_ = nullptr;
  Storage history_{nullptr, Release{false}};
  Lane lanes_[buffers];
};

}  // namespace deepmd::workspace
