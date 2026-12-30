// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/core/dispatch/Dispatcher.h>
#include <torch/csrc/inductor/aoti_package/model_package_loader.h>
#include <torch/torch.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#ifdef USE_MPI
#include <mpi.h>
#endif

#include "archivePTExpt.h"
#include "canonical_graph.h"
#include "canonical_profile.h"
#include "device.h"
#include "errors.h"
#include "graph_replay.h"
#include "haloPTExpt.h"
#include "local_node_extent.h"

#ifdef DEEPMD_TORCH_HAS_CUDA
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#endif

namespace deepmd::ptexpt {

/** Validate source width before wrapping caller buffers or replaying a graph.
 */
inline void check_canonical_index(const void* source,
                                  DP_CanonicalIndexWidth width,
                                  std::int64_t node_count) {
  if (width != DP_CANONICAL_INDEX32 && width != DP_CANONICAL_INDEX64) {
    throw deepmd_exception("canonical index width must be four or eight bytes");
  }
  if (width == DP_CANONICAL_INDEX32 &&
      canonical_index_width(node_count) != width) {
    throw deepmd_exception("canonical node count requires 64-bit indices");
  }
  if (reinterpret_cast<std::uintptr_t>(source) % width != 0) {
    throw deepmd_exception(
        "canonical source must be aligned to its word width");
  }
}

// Wait only for the calling stream so unrelated CUDA captures can proceed.
inline void synchronize_current_accelerator_stream(const int device) {
#if defined(DEEPMD_TORCH_HAS_CUDA)
  c10::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device))
      .synchronize();
#elif defined(GOOGLE_CUDA) || defined(TENSORFLOW_USE_ROCM)
  (void)device;
  DPErrcheck(gpuDeviceSynchronize());
#else
  (void)device;
  throw deepmd_exception(
      "GPU-resident inference requires a GPU-enabled DeePMD-kit build.");
#endif
}

/**
 * @brief Make a caller's accelerator stream current for one scope.
 *
 * Device-resident entry points take the stream on which the caller produced
 * their inputs and will consume their outputs. While the scope lives, every
 * kernel the model launches is enqueued on that stream, so the evaluation is
 * ordered after the inputs and before the outputs' consumers without a host
 * synchronization. A null stream leaves the current stream in place.
 */
class CallerStreamScope {
 public:
  CallerStreamScope(void* stream, int device) {
#ifdef DEEPMD_TORCH_HAS_CUDA
    if (stream) {
      guard_.emplace(c10::cuda::getStreamFromExternal(
          static_cast<cudaStream_t>(stream),
          static_cast<c10::DeviceIndex>(device)));
    }
    drain_.emplace(c10::cuda::getCurrentCUDAStream(device).stream());
#else
    (void)device;
    if (stream) {
      throw deepmd::deepmd_exception(
          "a caller stream requires deepmd-kit built with USE_CUDA_TOOLKIT "
          "against a CUDA-enabled PyTorch.");
    }
#endif
  }

 private:
#ifdef DEEPMD_TORCH_HAS_CUDA
  std::optional<c10::cuda::CUDAStreamGuard> guard_;
  std::optional<DrainOnError> drain_;
#endif
};

/**
 * @brief Copy the results of an evaluation of ``nodes`` nodes into the
 * caller's outputs, ``results[k]`` into ``targets[k]``; both lists hold the
 * same number of tensors, at least one.
 *
 * Up to 8,192 nodes the results take one multi-tensor copy, which copies a
 * list of results of one dtype in a single kernel. That copy serves every
 * chunk of 65,536 elements with one block, so on the force of a larger graph
 * it leaves most of the device idle; a larger graph therefore copies each
 * tensor on its own, and each copy spreads over the whole device. Inside a
 * graph replay on compute capability 12.0, the outputs of a DPA4C energy
 * model take 10 us in one kernel and 6 us in separate copies at 16,384 nodes,
 * and 18 and 8 us at 100,800.
 */
inline void copy_results(const std::vector<torch::Tensor>& targets,
                         const std::vector<torch::Tensor>& results,
                         const std::int64_t nodes) {
  constexpr std::int64_t kMultiTensorNodes = 8192;
  if (nodes <= kMultiTensorNodes) {
    at::_foreach_copy_(targets, results);
    return;
  }
  for (std::size_t k = 0; k < targets.size(); ++k) {
    targets[k].copy_(results[k]);
  }
}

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
    if (!calibrated_ && samples_ < kSamples / 2) {
      sample(stream, warmup);
      return;
    }

    // The MPI warmup establishes the packet layout. Activation determines
    // collectively whether every device connection is already warm.
    const auto activation = activate(swaps);
    if (!activation) {
      postpone(swaps, device, "activation");
      eager(key, warmup);
      return;
    }
    const bool warm = activation == 2;
    if (!warm) {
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
  static constexpr int kSamples = 8;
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
    times_[kSamples] = capture_seconds_;
    MPI_Allreduce(MPI_IN_PLACE, times_, kSamples + 1, MPI_DOUBLE, MPI_MAX,
                  comm_);
    const auto median = [&](int i) {
      double t[] = {times_[i], times_[i + 1], times_[i + 2]};
      std::sort(t, t + 3);
      return t[1];
    };
    const double mpi = median(1);
    const double graph = median(kSamples / 2 + 1);
    const double saved = mpi - graph;
    if (canonical_profiling()) {
      canonical_profile(stream.device_index())
          << "event=replay scope=halo state=calibration graph_ms="
          << 1000 * graph << " mpi_ms=" << 1000 * mpi
          << " capture_ms=" << 1000 * times_[kSamples]
          << " selected=" << (saved > 0 ? "graph" : "mpi") << '\n';
    }
    if (saved <= 0) {
      postpone(swaps, stream.device_index(), "calibration");
      return;
    }
    select(swaps, true, true);
    calibrated_ = true;
    backoff_ = 0;
    break_even_ = times_[kSamples] / saved;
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
  double times_[kSamples + 1]{};
  double capture_seconds_ = 0;
  bool calibrated_ = false;
  Phase phase_ = Phase::Warmup;
  bool fixed_ = false;
};
#endif

// A collective submission can use a halo exclusively for force return.
// Its bindings belong to the physical exchange, not the model inputs.
struct CanonicalSubmission {
  const bool fold_force;
  CanonicalRetry* const retry;

  CanonicalSubmission(const DP_HaloExchange* halo,
                      const DP_CanonicalStep* step,
                      bool atomic_virial)
      : fold_force(halo && CanonicalForceFold::lookup(halo)),
        retry(halo ? CanonicalRetry::Binding::lookup(halo) : nullptr) {
    if (fold_force && (!step || atomic_virial || !halo->collective ||
                       !halo->plan_generation)) {
      throw deepmd_exception(
          "Force folding requires a collective device step without "
          "an atomic virial");
    }
  }
};

// Per-model state for canonical device calls. Domain captures use a stable
// output buffer and read the current ownership count on every replay.
class CanonicalExecution {
 public:
  ~CanonicalExecution() noexcept {
#ifdef DEEPMD_TORCH_HAS_CUDA
    // Replays run on the caller's stream, which can outlive the model.
    // Drain the last recorded use before the executables and their borrowed
    // packet storage retire. The runtime call requires no interpreter hooks.
    if (cache_stream_) {
      cudaEventSynchronize(cache_done_.event());
    }
#endif
  }

  // The model mutex orders host submissions. An event also orders the
  // device work that reads or populates persistent storage. A previous
  // caller may have destroyed its stream since the last evaluation.
  void acquire() {
#ifdef DEEPMD_TORCH_HAS_CUDA
    if (cache_stream_ &&
        (borrowed_ || *cache_stream_ != c10::cuda::getCurrentCUDAStream())) {
      cache_done_.synchronize();
      cache_stream_.reset();
      borrowed_ = false;
    }
#endif
  }

  // Remapping, including a change between equal-sized species sets,
  // retires every graph before the operator releases the old device tables.
  void prepare_species(const DP_CanonicalStep* step, std::int64_t generation) {
    const auto count = step ? step->mapped_count : 0;
    if (count < 0 || (count && !step->mapped_types)) {
      throw deepmd_exception("Invalid canonical host type mapping");
    }
    if (species.generation == generation &&
        static_cast<std::int64_t>(species.types.size()) == count &&
        (!count || std::equal(species.types.begin(), species.types.end(),
                              step->mapped_types))) {
      return;
    }
    retire_workspace();
    species.tables.reset();
    parameters.reset();
    workspace = {};
    replica_panel_bytes = 0;
    species.generation = generation;
    species.types.clear();
    if (count) {
      species.types.assign(step->mapped_types, step->mapped_types + count);
    }
  }

  LocalNodeExtent::Species species;
  CanonicalWorkspace workspace;
  std::shared_ptr<DirectEdges::Parameters> parameters;
  struct {
    torch::Tensor owned, nodes;
  } packed;
  std::int64_t replica_panel_bytes = 0;

  // Optional tally outputs change the graph key but share the same
  // scratch layout. Geometry and program changes retire both graph
  // variants before an operator can replace its allocation.
  void prepare_workspace(const void* program,
                         std::int64_t total,
                         std::int64_t edges,
                         int device,
                         bool exchange,
                         const void* destination_rows,
                         const void* vectors,
                         std::array<std::int64_t, 3> mesh,
                         void* packed_stream) {
    // The degree bound is part of the allocation contract. A wider
    // producer invalidates graphs even if its edge bucket stays fixed.
    const auto bound = CanonicalRowBound::lookup(destination_rows);
    const auto owner = std::make_tuple(program, device, exchange);
    // The reciprocal mesh reserves device memory before the descriptor
    // chooses its policy. A different shape can change that budget.
    const auto shape = std::make_tuple(rows, total, edges, mesh, packed_stream);
    const bool same_capacity =
        owner == workspace_owner_ && std::get<1>(workspace_shape_) == total &&
        std::get<3>(workspace_shape_) == mesh && vectors == workspace_vectors_;
    if (same_capacity && shape == workspace_shape_ &&
        workspace.row_bound == bound) {
      return;
    }
    // The number of live bonds may change inside one producer allocation.
    // A different grid or buffer needs its budget before the eager warmup.
    retire_workspace(same_capacity ? GraphReplay::Pool::Retain
                                   : GraphReplay::Pool::Release);
    if (packed_stream) {
      // Both direct slots read these exact counts without a fill on replay.
      const auto i64 = at::device(at::kCUDA).dtype(at::kLong);
      packed = {torch::full({1}, rows, i64), torch::full({1}, total, i64)};
    }
    if (owner != workspace_owner_) {
      parameters.reset();
      workspace = {};
    } else if (workspace.storage) {
      workspace.ready = false;
      workspace.panel_bytes = 0;
      workspace.replayable = true;
    }
    workspace_vectors_ = vectors;
    workspace.row_bound = bound;
    workspace_owner_ = owner;
    workspace_shape_ = shape;
  }

  const HaloTensors& prepare_halo(const DP_HaloExchange& plan,
                                  const torch::Device& device,
                                  void* world,
                                  std::int64_t local,
                                  std::int64_t total,
                                  bool long_range = false) {
    const bool collective = plan.collective && plan.plan_generation != 0;
    if (collective && !world) {
      throw deepmd_exception(
          "a collective halo requires a partition communicator");
    }
#if defined(DEEPMD_TORCH_HAS_CUDA) && defined(USE_MPI)
    const auto comm =
        collective ? *static_cast<MPI_Comm*>(world) : MPI_COMM_NULL;
    const bool changed = comm != comm_;
#else
    const bool changed = false;
#endif
    const bool rebuild = changed || !halo_.matches(plan, device, local, total);
#ifdef DEEPMD_TORCH_HAS_CUDA
    // A rebuild may recycle device and pinned staging buffers.
    if (cache_stream_ && rebuild) {
      cache_done_.synchronize();
    }
#endif
    if (rebuild) {
      // A new partition generation replaces every recorded pointer. The
      // subsequent layout check decides whether its scratch still fits.
      invalidate(changed ? GraphReplay::Pool::Release
                         : GraphReplay::Pool::Retain);
#if defined(DEEPMD_TORCH_HAS_CUDA) && defined(USE_MPI)
      // A host-backed workspace budgets memory across local participants.
      // A new partition can change that budget even at identical extents.
      if (changed) {
        workspace = {};
      }
      comm_ = comm;
      // The caller's handle may reside on the stack. Keep a stable address
      // for the communicator tensor of the entire prepared generation.
      if (collective) {
        world = &comm_;
      }
#endif
      halo_.prepare(plan, device, world, local, total, long_range);
#if defined(DEEPMD_TORCH_HAS_CUDA) && defined(USE_MPI)
      if (halo_.can_activate()) {
        epoch_.begin(comm, halo_.tensors().swaps, local, total);
      }
#endif
      generation_ = plan.plan_generation;
      if (canonical_profiling()) {
        canonical_profile(device.index())
            << "event=replay scope=halo state=rebuild generation="
            << generation_ << " owned=" << local << " nodes=" << total
            << " collective=" << collective
            << " graph_capable=" << halo_.can_activate() << '\n';
      }
    }
    return halo_.tensors();
  }

  void prepare(bool independent,
               std::int64_t local,
               std::int64_t total,
               void* stream,
               const torch::TensorOptions& options,
               bool need_energy) {
    domain_ = independent && local < total;
    rows = domain_ ? bucket_.update(local, total) : local;
    if (domain_) {
      // A changed storage extent persists until the next capacity change.
      // Retire it immediately rather than treating it as a temporary tally.
      if (domain_nodes_ != total) {
        domain_graph_.invalidate();
        domain_nodes_ = total;
      }
      if (!count_.defined() || stream_ != stream) {
        domain_graph_.invalidate();
        // Both tensors belong to the submitting stream. A later capacity
        // change may release either allocation before this stream drains.
        energy_.reset();
        count_ = torch::empty({1}, options);
        stream_ = stream;
      }
      // A force-only step does not allocate an energy staging buffer. Keep
      // a previous allocation live for a captured tally at the same extent.
      if (need_energy && (!energy_.defined() || energy_.numel() != rows)) {
        if (energy_.defined()) {
          domain_graph_.invalidate();
        }
        energy_ = torch::empty({rows}, options.dtype(torch::kFloat64));
      }
      count_.fill_(local);
    }
  }

  torch::Tensor count(std::int64_t local,
                      const torch::TensorOptions& options) const {
    return domain_ ? count_ : torch::full({1}, local, options);
  }

  double* energy(double* output) const {
    return domain_ ? energy_.data_ptr<double>() : output;
  }

  // A synchronous submission leaves no pending work. For a caller stream,
  // one event covers the graph pool, borrowed storage and final output copies.
  void finish(void* stream, int device, DirectGraphView* view = nullptr) {
    if (!stream) {
      synchronize_current_accelerator_stream(device);
      if (!view) {
        return;
      }
    }
#ifdef DEEPMD_TORCH_HAS_CUDA
    const auto current = c10::cuda::getCurrentCUDAStream(device);
    cache_done_.record(current);
    cache_stream_ = current;
    if (view && (view->full || view->force_only)) {
      view->completion = cache_done_.event();
      borrowed_ = true;
    }
#endif
  }

  void copy_energy(double* output, std::int64_t local) const {
    if (domain_ && local > 0 && output) {
      torch::from_blob(output, {local}, energy_.options())
          .copy_(energy_.narrow(0, 0, local));
    }
  }

  // The output tensors live through the last consumer launch. On replay
  // their storage belongs to the graph pool. An ordinary pointer-output
  // call uses the same conversion rules as the host-facing API.
  void deliver(const DP_CanonicalStep* step,
               const std::map<std::string, torch::Tensor>& output,
               std::int64_t total,
               double* atom_energy,
               double* force,
               double* virial,
               double* atom_virial,
               const HaloTensors* force_exchange,
               double* force_mag = nullptr) const {
    auto values = output.at("force").reshape({total, 3}).contiguous();
    const auto it = output.find("force_mag");
    auto magnetic = it == output.end()
                        ? torch::Tensor()
                        : it->second.reshape({total, 3}).contiguous();
    if (force_exchange) {
      values = values.to(torch::kFloat64);
      if (magnetic.defined()) {
        magnetic = magnetic.to(torch::kFloat64);
        force_exchange->accumulate(values, magnetic);
      } else {
        force_exchange->accumulate(values);
      }
    }
    if (step) {
      DP_DeviceField fields[2] = {};
      fields[0] = {values.data_ptr(), static_cast<int>(values.element_size())};
      if (magnetic.defined()) {
        fields[1] = {magnetic.data_ptr(),
                     static_cast<int>(magnetic.element_size())};
      }
      step->consume(step->context, fields, magnetic.defined() ? 2 : 1);
    }
    const auto options = values.options().dtype(torch::kFloat64);
    std::vector<torch::Tensor> targets, results;
    if (!step) {
      targets.push_back(torch::from_blob(force, {total, 3}, options));
      results.push_back(values);
      if (force_mag) {
        targets.push_back(torch::from_blob(force_mag, {total, 3}, options));
        results.push_back(magnetic);
      }
    }
    if (virial) {
      targets.push_back(torch::from_blob(virial, {9}, options));
      results.push_back(output.at("virial").reshape({9}));
    }
    if (atom_energy && rows > 0) {
      targets.push_back(torch::from_blob(energy(atom_energy), {rows}, options));
      results.push_back(
          output.at("atom_energy").reshape({total}).narrow(0, 0, rows));
    }
    if (targets.size() == 1) {
      targets.front().copy_(results.front());
    } else if (!targets.empty()) {
      copy_results(targets, results, total);
    }
    if (atom_virial) {
      torch::from_blob(atom_virial, {total, 9}, options)
          .copy_(output.at("atom_virial").reshape({total, 9}));
    }
  }

  GraphReplay::Key key(double* atom_energy,
                       const void* force,
                       const void* virial,
                       const void* atom_virial,
                       const void* atype,
                       const void* source,
                       const void* edge_vec,
                       const void* dst_rows,
                       const void* src_rows,
                       const void* src_order) const {
    return {address_key(atom_energy ? energy(atom_energy) : nullptr),
            address_key(force),
            address_key(virial),
            address_key(atom_virial),
            address_key(atype),
            address_key(source),
            address_key(edge_vec),
            address_key(dst_rows),
            address_key(src_rows),
            address_key(src_order)};
  }

  void invalidate(GraphReplay::Pool pool = GraphReplay::Pool::Release) {
    full_graph_.invalidate(pool);
    domain_graph_.invalidate(pool);
    force_graph_.invalidate(pool);
#if defined(DEEPMD_TORCH_HAS_CUDA) && defined(USE_MPI)
    epoch_.invalidate(pool);
#endif
  }

  bool domain() const { return domain_; }

  bool can_replay(std::int64_t local,
                  std::int64_t total,
                  const DP_HaloExchange* halo) const {
    // A prepared transport enters the collective decision on every rank.
    // The workspace vote follows eager initialization inside that decision.
    return halo ? halo_.can_activate()
                : workspace.replayable && (domain_ || local == total);
  }

  template <class Evaluate>
  void run(GraphReplay::Key key,
           std::int64_t total,
           std::int64_t edges,
           int index_width,
           int device,
           Evaluate&& evaluate,
           const DP_CanonicalStep* step = nullptr,
           const DP_HaloExchange* plan = nullptr,
           CanonicalRetry* retry = nullptr,
           DirectEdges* direct = nullptr) {
    key.insert(key.end(),
               {rows, total, edges, index_width, device, workspace.row_bound});
    if (step) {
      key.push_back(reinterpret_cast<std::intptr_t>(step->bind_stream));
      key.push_back(reinterpret_cast<std::intptr_t>(step->fill));
      key.push_back(reinterpret_cast<std::intptr_t>(step->consume));
      key.insert(key.end(), step->layout, step->layout + step->layout_size);
    }
#if defined(DEEPMD_TORCH_HAS_CUDA) && defined(USE_MPI)
    if (plan && halo_.can_activate()) {
      key.insert(key.end(),
                 {static_cast<std::int64_t>(generation_),
                  address_key(halo_.tensors().swaps.data_ptr()),
                  address_key(halo_.tensors().send_nodes.data_ptr())});
      const bool fixed = CanonicalHaloEpoch::lookup(plan) == generation_;
      epoch_.run(key, device, step, halo_.tensors().swaps, workspace.replayable,
                 fixed, retry, evaluate);
      return;
    }
#endif
#ifdef DEEPMD_TORCH_HAS_CUDA
    if (direct) {
      auto& sink = *direct->writeback;
      auto* view = direct->graphs;
      auto& slot = sink.force_only ? force_graph_ : full_graph_;
      key.push_back(view != nullptr);
      if (view) {
        // A different native caller must start a new generation.
        key.push_back(
            address_key(c10::cuda::getCurrentCUDAStream(device).stream()));
      }
      if (!slot.matches(key)) {
        (sink.force_only ? full_graph_ : force_graph_).make_room();
      }
      slot.run(key, device, evaluate, replay_producer(step), view != nullptr);
      // A replay bypasses evaluate(). Each slot owns one writeback mode.
      sink.force_only_launched = sink.force_only;
      sink.written = true;
      if (view) {
        view->full = full_graph_.source(key);
        view->force_only = force_graph_.source(key);
        // Either slot can recycle the previous graph's numeric handle.
        view->generation = full_graph_.revision() + force_graph_.revision();
      }
      return;
    }
#endif
    (domain_ ? domain_graph_ : full_graph_)
        .run(key, device, evaluate, replay_producer(step));
  }

  std::int64_t rows = 0;

 private:
  // Eager submissions can still be using field storage when there is no
  // graph to drain. A changed shape retires all tally variants together.
  void retire_workspace(GraphReplay::Pool pool = GraphReplay::Pool::Release) {
    invalidate(pool);
#ifdef DEEPMD_TORCH_HAS_CUDA
    if (cache_stream_ &&
        (workspace.storage ||
         (workspace.field && pool == GraphReplay::Pool::Release))) {
      cache_done_.synchronize();
    }
#endif
    if (pool == GraphReplay::Pool::Release) {
      workspace.field.reset();
    }
  }

  const void* workspace_vectors_ = nullptr;
  std::tuple<const void*, int, bool> workspace_owner_{};
  std::tuple<std::int64_t,
             std::int64_t,
             std::int64_t,
             std::array<std::int64_t, 3>,
             void*>
      workspace_shape_{};
  bool domain_ = false;
  std::int64_t domain_nodes_ = 0;
  CanonicalNodeBucket bucket_;
  const void* stream_ = nullptr;
  torch::Tensor count_, energy_;
  // Destruction is in reverse declaration order. Captured launches own
  // references to the prepared swap buffers and transport until retirement.
  CanonicalHalo halo_;
#ifdef DEEPMD_TORCH_HAS_CUDA
  std::optional<c10::cuda::CUDAStream> cache_stream_;
  at::cuda::CUDAEvent cache_done_;
  bool borrowed_ = false;
#endif
  std::uint64_t generation_ = 0;
#if defined(DEEPMD_TORCH_HAS_CUDA) && defined(USE_MPI)
  MPI_Comm comm_ = MPI_COMM_NULL;
  CollectiveReplay epoch_{cache_done_};
#endif
#ifdef DEEPMD_TORCH_HAS_CUDA
  GraphReplay full_graph_{cache_done_}, domain_graph_{cache_done_},
      force_graph_{cache_done_};
#else
  GraphReplay full_graph_, domain_graph_, force_graph_;
#endif
};

class CanonicalPlanner {
 public:
  using Loader = torch::inductor::AOTIModelPackageLoader;

  CanonicalPlanner(ArchiveReader& archive, const JsonValue& metadata)
      : plan_([&](const char* key) { return metadata.at(key).get<double>(); }),
        file_(archive, "forward_lower_checkpointed.pt2") {}

  bool matches(std::int64_t nodes, std::int64_t edges) const {
    return nodes == nodes_ && edges == edges_;
  }

  Loader& select(Loader& standard,
                 int device,
                 std::int64_t nodes,
                 std::int64_t edges) {
#ifdef DEEPMD_TORCH_HAS_CUDA
    if (!matches(nodes, edges)) {
      const bool use = plan_.use_checkpoint(device, nodes, edges);
      if (use && !loader_) {
        loader_ =
            std::make_unique<Loader>(file_.path(), "model", true, 1,
                                     static_cast<c10::DeviceIndex>(device));
      }
      checkpointed_ = use;
      nodes_ = nodes;
      edges_ = edges;
    }
#else
    (void)device;
    (void)nodes;
    (void)edges;
#endif
    return checkpointed_ ? *loader_ : standard;
  }

 private:
  const GraphMemoryPlan plan_;
  std::int64_t nodes_ = -1, edges_ = -1;
  bool checkpointed_ = false;
  TempFile file_;
  std::unique_ptr<Loader> loader_;
};

}  // namespace deepmd::ptexpt
