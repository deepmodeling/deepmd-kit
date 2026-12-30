// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/core/dispatch/Dispatcher.h>
#include <torch/torch.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <utility>

#ifdef USE_MPI
#include <mpi.h>
#endif

#include "../../ops/torch/comm/border_protocol.h"
#include "canonical_graph.h"
#include "canonical_profile.h"
#include "graph_replay.h"
#include "local_node_extent.h"

namespace deepmd::runtime {

// A producer writing inputs on its own execution space follows the stream
// selected for capture. Consumers using the current stream need no binding.
inline GraphReplay::Producer replay_producer(const DP_CanonicalStep* step) {
  return step ? GraphReplay::Producer{step->context, step->bind_stream}
              : GraphReplay::Producer{};
}

#if defined(DEEPMD_TORCH_HAS_CUDA) && defined(USE_MPI)
// Every rank of a prepared plan takes the same transport and execution path.
// Only a collective transition can retire a fixed layout. Other callers vote
// on the full local key before each replay.
class CollectiveReplay {
 public:
  using Key = GraphReplay::Key;

  explicit CollectiveReplay(at::cuda::CUDAEvent& completion)
      : graph_(completion) {}

  void begin(MPI_Comm comm,
             const at::Tensor& swaps,
             std::int64_t owned,
             std::int64_t nodes) {
    // Small changes in the border population leave the calibration useful.
    // A changed partition or a factor-of-two change in a rank's workload
    // starts a fresh measurement on all ranks, including rejoining ranks.
    const bool comparable =
        comm == comm_ && similar(owned_, owned) && similar(nodes_, nodes);
    comm_ = comm;
    if (!agree(comparable)) {
      owned_ = owned;
      nodes_ = nodes;
      calibrated_ = false;
      mean_length_ = 0;
      probe_after_ = kWarmup;
      backoff_ = 0;
      remaining_ = 0;
    } else {
      // Only completed generations predict reuse. A retry is part of its
      // original step and key changes do not start a new neighbor list.
      mean_length_ = mean_length_ ? (mean_length_ + length_) * 0.5 : length_;
      if (remaining_) {
        --remaining_;
      } else if (capture_epoch() && !calibrated_) {
        // A short generation ended during calibration. Avoid paying capture
        // costs repeatedly on generations of the same length.
        probe_after_ = std::min(256, probe_after_ + 1 + samples_);
      }
    }
    length_ = 0;
    const bool short_plan = calibrated_ && mean_length_ <= break_even_;
    retire(swaps, short_plan);
    if (short_plan) {
      phase_ = Phase::Eager;
    }
  }

  // Release borrowed addresses locally before replacing a buffer or folded
  // constant. A peer can still be in the captured phase. Preserve the vote
  // and sampling schedule until all ranks can switch back to MPI together.
  void invalidate(GraphReplay::Pool pool = GraphReplay::Pool::Release) {
    graph_.invalidate(pool);
    previous_.clear();
    if (phase_ == Phase::Captured) {
      phase_ = Phase::Retiring;
      fixed_ = false;
    }
  }

  template <class Evaluate>
  void run(const Key& key,
           int device,
           const DP_CanonicalStep* step,
           const at::Tensor& swaps,
           bool replayable,
           bool fixed,
           CanonicalRetry* retry,
           Evaluate& evaluate) {
    if (!retry || !retry->repeated()) {
      ++length_;
    }
    const auto stream = c10::cuda::getCurrentCUDAStream(device);
    const auto producer = replay_producer(step);
    const auto warmup = [&] { graph_.warmup(evaluate, producer); };
    if (capture_epoch()) {
      const bool ready =
          phase_ == Phase::Captured && previous_ == key && replayable;
      if (can_replay(ready, fixed)) {
        if (calibrated_) {
          // The caller checks the producer event while this work runs.
          graph_.replay();
        } else {
          stream.synchronize();
          if (!retry || !retry->overflow(true)) {
            sample(stream, [&] { graph_.replay(); });
            if (samples_ == kSamples) {
              calibrate(stream, swaps);
            }
          }
        }
        return;
      }
      if (canonical_profiling()) {
        canonical_profile(device)
            << "event=replay scope=halo state=eager reason=layout_change\n";
      }
      retire(swaps);
    }

    // A rank with no packets may skip every MPI transfer. Validate here
    // before the first eager operation, where all ranks still participate.
    const bool probe = phase_ == Phase::Warmup && !remaining_ &&
                       calls_ >= (calibrated_ ? 1 : probe_after_);
    if (probe) {
      stream.synchronize();
    }
    if (retry && retry->overflow(probe)) {
      return;
    }
    if (phase_ == Phase::Eager) {
      evaluate();
      return;
    }
    if (!probe) {
      eager(key, warmup);
      return;
    }
    int vote[] = {previous_ == key,
                  replayable && graph_.can_capture(step != nullptr), fixed};
    MPI_Allreduce(MPI_IN_PLACE, vote, 3, MPI_INT, MPI_LAND, comm_);
    if (canonical_profiling()) {
      canonical_profile(device)
          << "event=replay scope=halo state=vote same=" << vote[0]
          << " replayable=" << vote[1] << " fixed=" << vote[2]
          << " local_replayable=" << replayable << " warmup=" << calls_ << '\n';
    }
    if (!vote[1]) {
      // A non-capturable policy (for example a host tape) stays eager
      // for this generation, including all of its resident peers.
      select(swaps, false, true);
      phase_ = Phase::Eager;
      graph_.invalidate();
      evaluate();
      return;
    }
    if (!vote[0]) {
      samples_ = 0;
      calls_ = 0;
      eager(key, warmup);
      return;
    }

    // Complete the MPI measurements before recording. Eager allocations
    // can then reuse a retired graph's pool and never overlap a live graph.
    if (!calibrated_ && samples_ < kTransportSamples) {
      sample(stream, warmup);
      return;
    }

    // The MPI warmup establishes the packet layout. Activation determines
    // collectively whether every device connection is already warm.
    const auto activation = static_cast<BorderActivation>(activate(swaps));
    if (activation == BorderActivation::Mpi) {
      postpone(swaps, device, "activation");
      eager(key, warmup);
      return;
    }
    const bool warm = activation == BorderActivation::Warm;
    if (activation == BorderActivation::Cold) {
      warmup();
      stream.synchronize();
    }
    const auto start = Clock::now();
    if (!agree(graph_.capture(device, evaluate, producer))) {
      postpone(swaps, device, "capture");
      if (warm) {
        eager(key, warmup);
      }
      return;
    }
    capture_seconds_ = seconds_since(start);
    if (calibrated_) {
      select(swaps, true, true);
    }
    phase_ = Phase::Captured;
    fixed_ = vote[2];
    // Capture records work without executing it. Each accepted step
    // contributes exactly once, either in the warmup or in this replay.
    if (warm) {
      graph_.replay();
    }
    if (canonical_profiling()) {
      canonical_profile(device)
          << "event=replay scope=halo state=graph fixed=" << fixed_
          << " reused=" << warm << " mean_length=" << mean_length_
          << " break_even=" << break_even_
          << " capture_ms=" << 1000 * capture_seconds_ << '\n';
    }
  }

 private:
  using Clock = std::chrono::steady_clock;
  enum class Phase { Warmup, Captured, Retiring, Eager };
  // Each transport discards its first step before measuring its median.
  static constexpr int kDiscard = 1;
  static constexpr int kMeasured = 3;
  static constexpr int kTransportSamples = kDiscard + kMeasured;
  static constexpr int kSamples = 2 * kTransportSamples;
  static constexpr int kCaptureSlot = kSamples;
  static constexpr int kWarmup = 2;

  bool capture_epoch() const {
    return phase_ == Phase::Captured || phase_ == Phase::Retiring;
  }

  static bool similar(std::int64_t a, std::int64_t b) {
    return a == b || std::min(a, b) > std::max(a, b) / 2;
  }

  static double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
  }

  void retire(const at::Tensor& swaps, bool settled = false) {
    invalidate(settled ? GraphReplay::Pool::Release
                       : GraphReplay::Pool::Retain);
    select(swaps, false, settled);
    calls_ = 0;
    samples_ = 0;
    phase_ = Phase::Warmup;
  }

  void postpone(const at::Tensor& swaps, int device, const char* reason) {
    retire(swaps, true);
    calibrated_ = false;
    backoff_ = std::clamp(2 * backoff_, 16, 256);
    remaining_ = backoff_;
    if (canonical_profiling()) {
      canonical_profile(device)
          << "event=replay scope=halo state=defer reason=" << reason
          << " rebuilds=" << remaining_ << '\n';
    }
  }

  template <class Evaluate>
  void eager(const Key& key, Evaluate& evaluate) {
    evaluate();
    previous_ = key;
    ++calls_;
    // Long-lived border plans also get a chance to retry.
    if (remaining_ && calls_ >= backoff_ * kSamples) {
      remaining_ = 0;
    }
  }

  bool agree(bool ready) const {
    int vote = ready;
    MPI_Allreduce(MPI_IN_PLACE, &vote, 1, MPI_INT, MPI_LAND, comm_);
    return vote != 0;
  }

  bool can_replay(bool ready, bool fixed) {
    // Entering the fixed state requires unanimity at capture. The first
    // collective transition out of it restores voting for the whole graph.
    if (!fixed_ || !fixed) {
      fixed_ = false;
      return agree(ready);
    }
    if (!ready) {
      throw deepmd_exception(
          "A fixed halo layout changed without a collective transition");
    }
    return true;
  }

  // Registration and peer setup require every rank, including ranks with
  // empty packet buffers. Later transport switches only select a local path.
  static std::int64_t activate(const at::Tensor& swaps) {
    static const auto op =
        c10::Dispatcher::singleton()
            .findSchemaOrThrow("deepmd::activate_border_transport", "")
            .typed<std::int64_t(const at::Tensor&)>();
    return op.call(swaps);
  }

  static void select(const at::Tensor& swaps, bool nccl, bool settled = false) {
    static const auto op =
        c10::Dispatcher::singleton()
            .findSchemaOrThrow("deepmd::select_border_transport", "")
            .typed<void(const at::Tensor&, bool, bool)>();
    op.call(swaps, nccl, settled);
  }

  template <class Evaluate>
  void sample(c10::cuda::CUDAStream stream, const Evaluate& run) {
    MPI_Barrier(comm_);
    const auto start = Clock::now();
    run();
    stream.synchronize();
    times_[samples_++] = seconds_since(start);
  }

  // Each sample is one physical step. Compare the medians of the slowest
  // ranks, discarding the first step of each transport for warmup.
  void calibrate(c10::cuda::CUDAStream stream, const at::Tensor& swaps) {
    times_[kCaptureSlot] = capture_seconds_;
    MPI_Allreduce(MPI_IN_PLACE, times_, kCaptureSlot + 1, MPI_DOUBLE, MPI_MAX,
                  comm_);
    const auto median = [&](int offset) {
      auto* first = times_ + offset + kDiscard;
      std::sort(first, first + kMeasured);
      return first[kMeasured / 2];
    };
    const double mpi = median(0);
    const double graph = median(kTransportSamples);
    const double saved = mpi - graph;
    if (canonical_profiling()) {
      canonical_profile(stream.device_index())
          << "event=replay scope=halo state=calibration graph_ms="
          << 1000 * graph << " mpi_ms=" << 1000 * mpi
          << " capture_ms=" << 1000 * times_[kCaptureSlot]
          << " selected=" << (saved > 0 ? "graph" : "mpi") << '\n';
    }
    if (saved <= 0) {
      postpone(swaps, stream.device_index(), "calibration");
      return;
    }
    select(swaps, true, true);
    calibrated_ = true;
    backoff_ = 0;
    break_even_ = times_[kCaptureSlot] / saved;
  }

  MPI_Comm comm_ = MPI_COMM_NULL;
  std::int64_t owned_ = 0;
  std::int64_t nodes_ = 0;
  Key previous_;
  GraphReplay graph_;
  std::int64_t length_ = 0;
  double mean_length_ = 0;
  double break_even_ = 0;
  int calls_ = 0;
  int probe_after_ = kWarmup;
  int backoff_ = 0;
  int remaining_ = 0;
  int samples_ = 0;
  double times_[kCaptureSlot + 1]{};
  double capture_seconds_ = 0;
  bool calibrated_ = false;
  Phase phase_ = Phase::Warmup;
  bool fixed_ = false;
};
#endif

}  // namespace deepmd::runtime
