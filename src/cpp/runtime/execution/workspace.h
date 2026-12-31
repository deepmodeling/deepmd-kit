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
#include <memory>
#include <optional>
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
#include "execution/request.h"
#include "graph/tensors.h"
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

// Make the caller's stream current for submission. Warmup and capture may
// use a separate stream ordered with it. A null stream leaves the current
// stream in place. On failure, drain pending work before restoring the guard.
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

// Use a multi-tensor copy for up to 8,192 nodes. For larger graphs,
// separate copies expose more parallel work than the 65,536-element
// chunks of the batched copy.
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

// Per-model state for canonical device calls. Domain captures use a stable
// output buffer and read the current ownership count on every replay.
class CanonicalExecution {
 public:
  using Mesh = std::array<std::int64_t, 3>;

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

  // A changing reciprocal mesh can make recapture more expensive than
  // eager evaluation. Distributed meshes switch only at collective epochs.
  bool stable_mesh(const Mesh& mesh, const CanonicalRequest::Context& context) {
    if (context.world) {
      return context.halo != nullptr;
    }
    constexpr int kStableCalls = 64;
    if (mesh_ != mesh) {
      mesh_calls_ = mesh_ ? 0 : kStableCalls;
      mesh_ = mesh;
      invalidate();
    }
    if (mesh_calls_ < kStableCalls) {
      ++mesh_calls_;
      return false;
    }
    return true;
  }

  LocalNodeExtent::Species species;
  CanonicalWorkspace workspace;
  std::int64_t replica_panel_bytes = 0;

  // Optional tally outputs change the graph key but share the same
  // scratch layout. Geometry and program changes retire both graph
  // variants before an operator can replace its allocation.
  void prepare_workspace(const void* program,
                         const CanonicalRequest& call,
                         int device,
                         bool replicated,
                         const Mesh& mesh) {
    const auto& graph = call.graph;
    const auto* halo = call.context.halo;
    const Layout next{program,
                      device,
                      replicated || (halo && halo->nswap),
                      graph.total,
                      mesh,
                      graph.edge_vec,
                      rows,
                      graph.edge_storage};
    // A wider degree bound invalidates graphs even at equal storage lengths.
    const auto bound = CanonicalRowBound::lookup(graph.destination_row_ptr);
    const bool retain = layout_.same_capacity(next);
    if (retain && layout_.edge_storage == next.edge_storage &&
        layout_.rows == next.rows && workspace.row_bound == bound) {
      return;
    }
    retire_workspace(retain ? GraphReplay::Pool::Retain
                            : GraphReplay::Pool::Release);
    if (workspace.storage) {
      if (layout_.same_owner(next)) {
        workspace.invalidate_layout();
      } else {
        workspace = {};
      }
    }
    workspace.row_bound = bound;
    layout_ = next;
  }

  bool has_halo(const DP_HaloExchange* plan, const void* world) const {
    return plan && halo_ && halo_->matches(*plan, world);
  }

  void check_halo(const CanonicalRequest& call,
                  const torch::Device& device,
                  bool cached) {
    if (cached) {
      halo_->check_layout(device, call.graph.local, call.graph.total);
    } else if (halo_ && !halo_->same_partition(call.context.world)) {
      // Per-device workspace budgets can differ between partitions of
      // identical local extent.
      retire_workspace();
      workspace = {};
    }
  }

  const HaloTensors& bind_halo(const CanonicalRequest& call,
                               const torch::Device& device,
                               bool reuse,
                               bool long_range) {
    if (reuse) {
      return halo_->tensors();
    }
    const auto& plan = *call.context.halo;
    const auto& graph = call.graph;
    auto* world = call.context.world;
    std::unique_ptr<CanonicalHalo> next;
    // A rank with a local hit must join a rebuild requested by a peer.
    // Stage all borrowed buffers before any rank enters plan preparation.
    prepare_domain(plan.collective ? world : nullptr, [&] {
      wait();
      invalidate(GraphReplay::Pool::Retain);
      next = std::make_unique<CanonicalHalo>(plan, device, world, graph.local,
                                             graph.total);
      return DomainCheck{};
    });
    if (next->collective()) {
      next->prepare(previous_, long_range);
#if defined(DEEPMD_TORCH_HAS_CUDA) && defined(USE_MPI)
      if (next->can_activate()) {
        epoch_.begin(next->communicator(), next->tensors().swaps, graph.local,
                     graph.total);
      }
#endif
      // Retain the last collective transport until all ranks rebuild.
      previous_ = next->tensors().swaps;
    }
    halo_ = std::move(next);
    if (canonical_profiling()) {
      canonical_profile(device.index())
          << "event=replay scope=halo state=rebuild generation="
          << halo_->generation() << " owned=" << graph.local
          << " nodes=" << graph.total << " collective=" << halo_->collective()
          << " graph_capable=" << halo_->can_activate() << '\n';
    }
    return halo_->tensors();
  }

  void prepare(const CanonicalRequest& call,
               bool long_range,
               const torch::TensorOptions& options) {
    const auto local = call.graph.local;
    const auto total = call.graph.total;
    const auto stream = call.context.stream;
    if (total && !call.graph.source_row_ptr && !source_placeholder_.defined()) {
      // Both omitted source views share a stable zero tensor across replays.
      source_placeholder_ = torch::zeros({kMinCanonicalEdges}, options);
    }
    domain_ = !call.context.halo && !long_range && local < total;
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
      if (call.outputs.atom_energy &&
          (!energy_.defined() || energy_.numel() != rows)) {
        if (energy_.defined()) {
          domain_graph_.invalidate();
        }
        energy_ = torch::empty({rows}, options.dtype(torch::kFloat64));
      }
      count_.fill_(local);
    }
  }

  // Wrapping external storage queries the driver. Only eager execution
  // and capture construct these views. Replays retain their addresses.
  CanonicalGraphTensorPack wrap(const CanonicalRequest::Graph& input,
                                const HaloTensors* exchange,
                                const torch::TensorOptions& i64) const {
    const auto index = i64.dtype(
        input.width == DP_CANONICAL_INDEX32 ? torch::kInt32 : torch::kInt64);
    const auto view = [&](const std::int64_t* data, std::int64_t size) {
      return torch::from_blob(const_cast<std::int64_t*>(data), {size}, i64);
    };
    CanonicalGraphTensorPack graph;
    graph.atype = view(input.atype, input.total);
    graph.source = torch::from_blob(const_cast<void*>(input.source),
                                    {input.edge_storage}, index);
    graph.edge_vec =
        torch::from_blob(const_cast<float*>(input.edge_vec),
                         {input.edge_storage, 3}, i64.dtype(torch::kFloat32));
    graph.destination_row_ptr =
        view(input.destination_row_ptr, input.total + 1);
    if (input.source_row_ptr) {
      graph.source_row_ptr = view(input.source_row_ptr, input.total + 1);
      graph.source_order = view(input.source_order, input.edge_storage);
    } else {
      graph.source_row_ptr = source_placeholder_;
      graph.source_order = source_placeholder_;
    }
    if (exchange) {
      graph.n_node = exchange->n_node;
      graph.n_local = exchange->n_local;
    } else {
      graph.n_node = torch::full({1}, input.total, i64);
      graph.n_local = domain_ ? count_ : torch::full({1}, input.local, i64);
    }
    return graph;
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
               const EnergyOutputs& output,
               std::int64_t total,
               const CanonicalRequest::Outputs& buffers,
               const HaloTensors* force_exchange) const {
    const auto& [atom_energy, force, virial, atom_virial, force_mag] = buffers;
    auto values = output.force.reshape({total, 3}).contiguous();
    auto magnetic = output.force_mag.defined()
                        ? output.force_mag.reshape({total, 3}).contiguous()
                        : torch::Tensor{};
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
      results.push_back(output.virial.reshape({9}));
    }
    if (atom_energy && rows > 0) {
      targets.push_back(torch::from_blob(energy(atom_energy), {rows}, options));
      results.push_back(output.atom_energy.reshape({total}).narrow(0, 0, rows));
    }
    if (targets.size() == 1) {
      targets.front().copy_(results.front());
    } else if (!targets.empty()) {
      copy_results(targets, results, total);
    }
    if (atom_virial) {
      torch::from_blob(atom_virial, {total, 9}, options)
          .copy_(output.atom_virial.reshape({total, 9}));
    }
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
    return halo ? halo_ && halo_->can_activate()
                : workspace.replayable && (domain_ || local == total);
  }

  template <class Evaluate>
  void run(const CanonicalRequest& call,
           const CanonicalSubmission& submission,
           Evaluate&& evaluate) {
    const auto key = replay_key(call, submission);
#if defined(DEEPMD_TORCH_HAS_CUDA) && defined(USE_MPI)
    if (call.context.halo && halo_->can_activate()) {
      epoch_.run(key, layout_.device, submission.step, halo_->tensors().swaps,
                 workspace.replayable, submission.epoch == halo_->generation(),
                 submission.retry, evaluate);
      return;
    }
#endif
    (domain_ ? domain_graph_ : full_graph_)
        .run(key, layout_.device, evaluate, replay_producer(submission.step));
  }

  std::int64_t rows = 0;

 private:
  struct Layout {
    const void* program;
    int device;
    bool exchange;
    std::int64_t total;
    Mesh mesh;
    const void* vectors;
    std::int64_t rows;
    std::int64_t edge_storage;

    bool same_owner(const Layout& other) const {
      return program == other.program && device == other.device &&
             exchange == other.exchange;
    }

    // Within a producer allocation the storage length, row bucket and
    // degree bound can vary. A changed mesh needs a fresh memory budget.
    bool same_capacity(const Layout& other) const {
      return same_owner(other) && total == other.total && mesh == other.mesh &&
             vectors == other.vectors;
    }
  };

  double* energy(double* output) const {
    return domain_ && output ? energy_.data_ptr<double>() : output;
  }

  GraphReplay::Key replay_key(const CanonicalRequest& call,
                              const CanonicalSubmission& submission) const {
    auto key = call.replay_inputs(submission.step, submission.long_range);
    key.insert(key.end(), {address_key(energy(call.outputs.atom_energy)),
                           address_key(layout_.program), species.generation,
                           layout_.rows, layout_.total, layout_.edge_storage,
                           layout_.device, workspace.row_bound});
    if (submission.long_range) {
      key.push_back(address_key(cell_.data_ptr()));
      key.insert(key.end(), layout_.mesh.begin(), layout_.mesh.end());
    }
    if (call.context.halo) {
      key.insert(key.end(),
                 {submission.fold_force,
                  static_cast<std::int64_t>(halo_->generation()),
                  address_key(halo_->tensors().swaps.data_ptr()),
                  address_key(halo_->tensors().send_nodes.data_ptr())});
    }
    return key;
  }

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

  Layout layout_{};
  std::optional<Mesh> mesh_;
  int mesh_calls_ = 0;
  at::Tensor source_placeholder_;
  bool domain_ = false;
  std::int64_t domain_nodes_ = 0;
  CanonicalNodeBucket bucket_;
  const void* stream_ = nullptr;
  torch::Tensor count_, energy_, cell_;
  // Destruction is in reverse declaration order. Captured launches own
  // references to the prepared swap buffers and transport until retirement.
  std::optional<at::Tensor> previous_;
  std::unique_ptr<CanonicalHalo> halo_;
#ifdef DEEPMD_TORCH_HAS_CUDA
  std::optional<c10::cuda::CUDAStream> cache_stream_;
  at::cuda::CUDAEvent cache_done_;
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
