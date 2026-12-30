// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/Context.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <c10/core/impl/VirtualGuardImpl.h>
#include <torch/torch.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <initializer_list>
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

#include "canonical_graph.h"
#include "canonical_profile.h"
#include "errors.h"
#include "execution/collective.h"
#include "execution/halo.h"
#include "graph_replay.h"
#include "local_node_extent.h"

#ifdef DEEPMD_TORCH_HAS_CUDA
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#endif

namespace deepmd::runtime {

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

#ifndef DEEPMD_TORCH_HAS_CUDA
// ROCm also reports the CUDA device type. Resolve borrowed buffers through
// the linked Torch runtime before submitting work to that device. A CUDA
// graph instead validates its views when wrapping each captured address.
inline void check_device_buffers(const c10::Device& device,
                                 std::initializer_list<const void*> buffers) {
  for (const void* buffer : buffers) {
    if (buffer && at::globalContext().getDeviceFromPtr(
                      const_cast<void*>(buffer), device.type()) != device) {
      throw deepmd_exception("A borrowed buffer is not on the model device.");
    }
  }
}
#endif

// Wait only for the calling stream so unrelated CUDA captures can proceed.
inline void synchronize_current_accelerator_stream(const int device) {
  const c10::Device target(c10::kCUDA, static_cast<c10::DeviceIndex>(device));
  const c10::impl::VirtualGuardImpl guard(target.type());
  guard.synchronizeStream(guard.getStream(target));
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
  // A fluctuating reciprocal mesh delays recapture on a single domain.
  std::optional<std::array<std::int64_t, 3>> mesh;
  std::int64_t mesh_calls = 0;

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

  // The completion event also covers eager calls without a captured graph.
  // A caller may destroy its stream as soon as its own work completes.
  void wait() {
#ifdef DEEPMD_TORCH_HAS_CUDA
    if (cache_stream_) {
      cache_done_.synchronize();
      cache_stream_.reset();
    }
#endif
  }

  // The model mutex orders submissions. A switch of stream can also
  // replace stream-local allocations, so finish their previous use first.
  void acquire() {
#ifdef DEEPMD_TORCH_HAS_CUDA
    if (cache_stream_ && *cache_stream_ != c10::cuda::getCurrentCUDAStream()) {
      wait();
    }
#endif
  }

  // A replay reads the cell from the same pinned host address. The host
  // can reuse an unchanged cell while a previous evaluation still reads it.
  const at::Tensor& hold_cell(const std::vector<double>& box) {
    if (!cell_.defined()) {
      cell_ = torch::zeros(
          {1, 9},
          torch::TensorOptions().dtype(torch::kFloat64).pinned_memory(true));
    }
    std::array<double, 9> values{};
    std::copy(box.begin(), box.end(), values.begin());
    auto* cell = cell_.data_ptr<double>();
    if (std::memcmp(cell, values.data(), sizeof(values)) != 0) {
      wait();
      std::memcpy(cell, values.data(), sizeof(values));
    }
    return cell_;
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
    wait();
    retire_workspace();
    species.tables.reset();
    workspace = {};
    replica_panel_bytes = 0;
    species.generation = generation;
    species.types.clear();
    if (count) {
      species.types.assign(step->mapped_types, step->mapped_types + count);
    }
  }

  // Both omitted source CSR inputs use one immutable two-entry zero tensor.
  at::Tensor source_placeholder;
  LocalNodeExtent::Species species;
  CanonicalWorkspace workspace;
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
                         std::array<std::int64_t, 3> mesh = {}) {
    // The degree bound is part of the allocation contract. A wider
    // producer invalidates graphs even if its edge bucket stays fixed.
    const auto bound = CanonicalRowBound::lookup(destination_rows);
    const auto owner = std::make_tuple(program, device, exchange);
    // The reciprocal mesh reserves device memory before the descriptor
    // chooses its policy. A different shape can change that budget.
    const auto shape = std::make_tuple(rows, total, edges, mesh);
    const bool same_capacity =
        owner == workspace_owner_ && std::get<1>(workspace_shape_) == total &&
        std::get<3>(workspace_shape_) == mesh && vectors == workspace_vectors_;
    if (same_capacity && shape == workspace_shape_ &&
        workspace.row_bound == bound) {
      return;
    }
    // The number of live bonds may change inside one producer allocation.
    // A different grid or buffer needs its budget before the eager warmup.
    workspace_vectors_ = vectors;
    retire_workspace(same_capacity ? GraphReplay::Pool::Retain
                                   : GraphReplay::Pool::Release);
    if (workspace.storage) {
      if (owner != workspace_owner_) {
        workspace = {};
      } else {
        workspace.ready = false;
        workspace.panel_bytes = 0;
        workspace.replayable = true;
      }
    }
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
#ifdef USE_MPI
    const auto comm =
        collective ? *static_cast<MPI_Comm*>(world) : MPI_COMM_NULL;
    const bool changed = comm != comm_;
#else
    const bool changed = false;
#endif
    const bool rebuild = changed || !halo_.matches(plan, device, local, total);
    if (rebuild) {
      // A rebuild may recycle device and pinned staging buffers.
      wait();
      // A new partition generation replaces every recorded pointer. The
      // subsequent layout check decides whether its scratch still fits.
      invalidate(changed ? GraphReplay::Pool::Release
                         : GraphReplay::Pool::Retain);
#ifdef USE_MPI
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
  void finish(void* stream, int device) {
    if (!stream) {
      synchronize_current_accelerator_stream(device);
#ifdef DEEPMD_TORCH_HAS_CUDA
      cache_stream_.reset();
#endif
      return;
    }
#ifdef DEEPMD_TORCH_HAS_CUDA
    const auto current = c10::cuda::getCurrentCUDAStream(device);
    cache_done_.record(current);
    cache_stream_ = current;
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
#if defined(DEEPMD_TORCH_HAS_CUDA) && defined(USE_MPI)
    epoch_.invalidate(pool);
#endif
  }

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
           CanonicalRetry* retry = nullptr) {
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
    (domain_ ? domain_graph_ : full_graph_)
        .run(key, device, evaluate, replay_producer(step));
  }

  std::int64_t rows = 0;

 private:
  // Eager submissions can still be using field storage when there is no
  // graph to drain. A changed shape retires all tally variants together.
  void retire_workspace(GraphReplay::Pool pool = GraphReplay::Pool::Release) {
    invalidate(pool);
    if (workspace.storage ||
        (workspace.field && pool == GraphReplay::Pool::Release)) {
      wait();
    }
    if (pool == GraphReplay::Pool::Release) {
      workspace.field.reset();
    }
  }

  const void* workspace_vectors_ = nullptr;
  std::tuple<const void*, int, bool> workspace_owner_{};
  std::tuple<std::int64_t,
             std::int64_t,
             std::int64_t,
             std::array<std::int64_t, 3>>
      workspace_shape_{};
  bool domain_ = false;
  std::int64_t domain_nodes_ = 0;
  CanonicalNodeBucket bucket_;
  const void* stream_ = nullptr;
  torch::Tensor count_, energy_, cell_;
  // Destruction is in reverse declaration order. Captured launches own
  // references to the prepared swap buffers and transport until retirement.
  CanonicalHalo halo_;
#ifdef DEEPMD_TORCH_HAS_CUDA
  std::optional<c10::cuda::CUDAStream> cache_stream_;
  at::cuda::CUDAEvent cache_done_;
#endif
  std::uint64_t generation_ = 0;
#ifdef USE_MPI
  MPI_Comm comm_ = MPI_COMM_NULL;
#endif
#if defined(DEEPMD_TORCH_HAS_CUDA) && defined(USE_MPI)
  CollectiveReplay epoch_{cache_done_};
#endif
#ifdef DEEPMD_TORCH_HAS_CUDA
  GraphReplay full_graph_{cache_done_}, domain_graph_{cache_done_};
#else
  GraphReplay full_graph_, domain_graph_;
#endif
};

}  // namespace deepmd::runtime
