// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/Context.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <c10/core/Stream.h>
#include <c10/core/impl/VirtualGuardImpl.h>
#include <torch/torch.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#ifdef USE_MPI
#include <mpi.h>
#endif

#include "../../ops/torch/graph/node_type_summary.h"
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

// Resolve borrowed storage through the linked Torch backend. CUDA and ROCm
// both report the CUDA device type.
inline void check_device_buffers(const c10::Device& device,
                                 std::initializer_list<const void*> buffers) {
  for (const void* buffer : buffers) {
    if (buffer && at::globalContext().getDeviceFromPtr(
                      const_cast<void*>(buffer), device.type()) != device) {
      throw deepmd_exception("A borrowed buffer is not on the model device.");
    }
  }
}

// The current stream can differ from the default even without a caller handle.
inline c10::Stream current_accelerator_stream(const int device) {
  const c10::Device target(c10::kCUDA, static_cast<c10::DeviceIndex>(device));
  const c10::impl::VirtualGuardImpl guard(target.type());
  return guard.getStream(target);
}

// Make the caller's stream current for submission. Warmup and capture may
// use a separate stream ordered with it. A null stream leaves the current
// stream in place. On failure, drain pending work before restoring the guard.
class CallerStreamScope {
 public:
  CallerStreamScope(void* stream, int device)
      : stream_(current_accelerator_stream(device)) {
#ifdef DEEPMD_TORCH_HAS_CUDA
    if (stream) {
      const auto external = c10::cuda::getStreamFromExternal(
          static_cast<cudaStream_t>(stream),
          static_cast<c10::DeviceIndex>(device));
      guard_.emplace(external);
      stream_ = external;
    }
#else
    if (stream) {
      throw deepmd::deepmd_exception(
          "a caller stream requires deepmd-kit built with USE_CUDA_TOOLKIT "
          "against a CUDA-enabled PyTorch.");
    }
#endif
  }

  ~CallerStreamScope() noexcept {
    if (std::uncaught_exceptions() > exceptions_) {
      try {
        stream_.synchronize();
      } catch (const c10::Error&) {
        // A device failure during cleanup must preserve the submission error.
      }
    }
  }

  void synchronize() const { stream_.synchronize(); }
#ifdef DEEPMD_TORCH_HAS_CUDA
  bool external() const { return guard_.has_value(); }
  int device() const { return static_cast<int>(stream_.device_index()); }
#endif

 private:
  const int exceptions_ = std::uncaught_exceptions();
  c10::Stream stream_;
#ifdef DEEPMD_TORCH_HAS_CUDA
  std::optional<c10::cuda::CUDAStreamGuard> guard_;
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
  using Mesh = CanonicalSubmission::Mesh;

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
  void prepare_species(const DP_CanonicalStep* step,
                       std::int64_t generation,
                       int ntypes) {
    const auto count = step ? step->mapped_count : 0;
    if (count < 0 || count > ntypes || (count && !step->mapped_types)) {
      throw deepmd_exception("Invalid canonical host type mapping");
    }
    if (species.generation == generation &&
        static_cast<std::int64_t>(species.types.size()) == count &&
        (!count || std::equal(species.types.begin(), species.types.end(),
                              step->mapped_types))) {
      return;
    }
    // Validate a changed host mapping before retiring its device tables
    // and before any peer can start the first feature exchange.
    if (count && !valid_mapped_types(step->mapped_types, count, ntypes)) {
      throw deepmd_exception("Expected sorted, unique model types in [0, " +
                             std::to_string(ntypes) + ")");
    }
    wait();
    reset_workspace();
    species.tables.reset();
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

  // Optional tally outputs change the graph key but share the same
  // scratch layout. Geometry and program changes retire both graph
  // variants before an operator can replace its allocation.
  void prepare_workspace(const CanonicalSubmission& submission) {
    const auto& graph = submission.call.graph;
    const auto* halo = submission.call.context.halo;
    const Layout next{submission.selected, submission.device.index(),
                      halo && halo->nswap, submission.replicated,
                      graph.total,         submission.mesh,
                      graph.edge_vec,      submission.rows,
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
    // A replica uses the same panel width for every slab. Its storage
    // belongs to the session until all kernels using it have completed.
    const auto panel_bytes = workspace.replicated ? workspace.panel_bytes : 0;
    if (workspace.storage) {
      if (layout_.same_owner(next)) {
        workspace.invalidate_layout();
      } else {
        workspace = {};
      }
    }
    workspace.replicated = submission.replicated;
    workspace.panel_bytes = submission.replicated ? panel_bytes : 0;
    workspace.row_bound = bound;
    layout_ = next;
  }

  // End the fixed layout before staging any local changes. If a peer
  // rejects the transition, only some ranks may have retired their graphs.
  // All ranks must then vote before returning to the previous plan.
  bool begin(CanonicalSubmission& submission) {
    const auto& context = submission.call.context;
    const bool cached =
        context.halo && halo_ && halo_->matches(*context.halo, context.world);
    fixed_layout_ =
        fixed_layout_ && cached && submission.epoch == halo_->generation();
    submission.retained = fixed_layout_;
    return cached;
  }

  // Stage local misses inside the input vote, including ordinary tables
  // on long-range domains. Keep the current plan until preparation succeeds.
  std::unique_ptr<CanonicalHalo> stage_halo(
      const CanonicalSubmission& submission, bool cached) {
    const auto& graph = submission.call.graph;
    if (cached) {
      halo_->check_layout(submission.device, graph.local, graph.total);
      return {};
    }
    auto* world = submission.call.context.world;
    wait();
    if (halo_ && !halo_->same_partition(world)) {
      // Per-device workspace budgets can differ between partitions of
      // identical local extent.
      reset_workspace();
    } else {
      invalidate(GraphReplay::Pool::Retain);
    }
    return std::make_unique<CanonicalHalo>(*submission.call.context.halo,
                                           submission.device, world,
                                           graph.local, graph.total);
  }

  void bind_halo(CanonicalSubmission& submission,
                 std::unique_ptr<CanonicalHalo> next,
                 DomainAgreement agreement) {
    const auto& call = submission.call;
    const auto& plan = *call.context.halo;
    const auto& graph = call.graph;
    if (agreement.reuse || (!plan.collective && !next)) {
      fixed_layout_ = agreement.fixed;
      submission.exchange = &halo_->tensors();
      return;
    }
    if (plan.collective) {
      // Only a mixed cache hit leaves some ranks without a staged plan.
      if (!agreement.staged) {
        prepare_domain(call.context.world, [&] {
          if (!next) {
            next = stage_halo(submission, false);
          }
          return DomainCheck{};
        });
      }
      next->prepare(previous_, submission.long_range);
#if defined(DEEPMD_TORCH_HAS_CUDA) && defined(USE_MPI)
      if (next->can_activate()) {
        epoch_.begin(next->communicator(), next->tensors().swaps, graph.local,
                     graph.total);
      }
#endif
      // Retain the last collective transport until all ranks rebuild.
      previous_ = next->tensors().swaps;
    }
    fixed_layout_ = agreement.fixed;
    halo_ = std::move(next);
    if (canonical_profiling()) {
      canonical_profile(submission.device.index())
          << "event=replay scope=halo state=rebuild generation="
          << halo_->generation() << " owned=" << graph.local
          << " nodes=" << graph.total << " collective=" << halo_->collective()
          << " graph_capable=" << halo_->can_activate() << '\n';
    }
    submission.exchange = &halo_->tensors();
  }

  void prepare(CanonicalSubmission& submission,
               const torch::TensorOptions& options) {
#ifdef DEEPMD_TORCH_HAS_CUDA
    // A switch of stream can replace stream-local allocations, so finish their
    // previous use first.
    if (cache_stream_ && *cache_stream_ != c10::cuda::getCurrentCUDAStream()) {
      wait();
    }
#endif
    const auto& graph = submission.call.graph;
    const auto stream = submission.call.context.stream;
    if (submission.empty_domain && layout_.program) {
      reset_workspace();
    }
    if (graph.total && !graph.source_row_ptr &&
        !source_placeholder_.defined()) {
      // Both omitted source views share a stable zero tensor across replays.
      source_placeholder_ = torch::zeros({kMinCanonicalEdges}, options);
    }
    submission.rows = submission.domain
                          ? bucket_.update(graph.local, graph.total)
                          : graph.local;
    if (submission.domain) {
      // A changed storage extent persists until the next capacity change.
      // Retire it immediately rather than treating it as a temporary tally.
      if (domain_nodes_ != graph.total) {
        domain_graph_.invalidate();
        domain_nodes_ = graph.total;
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
      if (submission.call.outputs.atom_energy && submission.rows > 0 &&
          (!energy_.defined() || energy_.numel() != submission.rows)) {
        if (energy_.defined()) {
          domain_graph_.invalidate();
        }
        energy_ =
            torch::empty({submission.rows}, options.dtype(torch::kFloat64));
      }
      count_.fill_(graph.local);
    }
    if (submission.rows > 0 && submission.call.outputs.atom_energy) {
      submission.targets.atom_energy =
          submission.domain ? energy_.data_ptr<double>()
                            : submission.call.outputs.atom_energy;
    }
  }

  // Wrapping external storage queries the driver. Only eager execution
  // and capture construct these views. Replays retain their addresses.
  CanonicalGraphTensorPack wrap(const CanonicalSubmission& submission,
                                const torch::TensorOptions& i64) const {
    const auto& input = submission.call.graph;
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
    if (submission.exchange) {
      graph.n_node = submission.exchange->n_node;
      graph.n_local = submission.exchange->n_local;
    } else {
      graph.n_node = torch::full({1}, input.total, i64);
      graph.n_local =
          submission.domain ? count_ : torch::full({1}, input.local, i64);
    }
    return graph;
  }

  // A synchronous submission leaves no pending work. For a caller stream,
  // one event covers the graph pool, borrowed storage and final output copies.
  void finish(const CallerStreamScope& scope) {
#ifdef DEEPMD_TORCH_HAS_CUDA
    if (scope.external()) {
      const auto current = c10::cuda::getCurrentCUDAStream(scope.device());
      cache_done_.record(current);
      cache_stream_ = current;
      return;
    }
    cache_stream_.reset();
#endif
    scope.synchronize();
  }

  // The output tensors live through the last consumer launch. On replay
  // their storage belongs to the graph pool. An ordinary pointer-output
  // call uses the same conversion rules as the host-facing API.
  void deliver(const CanonicalSubmission& submission,
               const EnergyOutputs& output) const {
    const auto total = submission.call.graph.total;
    const auto& targets = submission.targets;
    auto values = output.force.reshape({total, 3}).contiguous();
    auto magnetic = output.force_mag.defined()
                        ? output.force_mag.reshape({total, 3}).contiguous()
                        : torch::Tensor{};
    if (submission.fold_force) {
      values = values.to(torch::kFloat64);
      if (magnetic.defined()) {
        magnetic = magnetic.to(torch::kFloat64);
        submission.exchange->accumulate(values, magnetic);
      } else {
        submission.exchange->accumulate(values);
      }
    }
    if (const auto* step = submission.step) {
      DP_DeviceField fields[2] = {};
      fields[0] = {values.data_ptr(), static_cast<int>(values.element_size())};
      if (magnetic.defined()) {
        fields[1] = {magnetic.data_ptr(),
                     static_cast<int>(magnetic.element_size())};
      }
      step->consume(step->context, fields, magnetic.defined() ? 2 : 1);
    }
    const auto options = values.options().dtype(torch::kFloat64);
    std::vector<torch::Tensor> destination, results;
    const auto add = [&](double* out, at::IntArrayRef shape,
                         const at::Tensor& src) {
      if (out) {
        destination.push_back(torch::from_blob(out, shape, options));
        results.push_back(src);
      }
    };
    add(targets.force, {total, 3}, values);
    add(targets.magnetic, {total, 3}, magnetic);
    if (targets.virial) {
      add(targets.virial, {9}, output.virial.reshape({9}));
    }
    if (targets.atom_energy) {
      add(targets.atom_energy, {submission.rows},
          output.atom_energy.reshape({total}).narrow(0, 0, submission.rows));
    }
    if (destination.size() == 1) {
      destination.front().copy_(results.front());
    } else if (!destination.empty()) {
      copy_results(destination, results, total);
    }
    if (targets.atom_virial) {
      torch::from_blob(targets.atom_virial, {total, 9}, options)
          .copy_(output.atom_virial.reshape({total, 9}));
    }
  }

  void invalidate(GraphReplay::Pool pool = GraphReplay::Pool::Release) {
    fixed_layout_ = false;
    full_graph_.invalidate(pool);
    domain_graph_.invalidate(pool);
#if defined(DEEPMD_TORCH_HAS_CUDA) && defined(USE_MPI)
    epoch_.invalidate(pool);
#endif
  }

  template <class Evaluate>
  void execute(const CanonicalSubmission& submission, Evaluate&& evaluate) {
    const auto& call = submission.call;
    // A prepared transport enters the collective decision on every rank.
    // The workspace vote follows eager initialization inside that decision.
    const bool replay =
        submission.allow_replay &&
        (call.context.halo
             ? halo_ && halo_->can_activate()
             : workspace.replayable &&
                   (submission.domain || call.graph.local == call.graph.total));
    if (replay) {
      const auto key = replay_key(submission);
      const int gpu = submission.device.index();
#if defined(DEEPMD_TORCH_HAS_CUDA) && defined(USE_MPI)
      if (call.context.halo && halo_->can_activate()) {
        epoch_.run(key, gpu, submission.step, halo_->tensors().swaps,
                   workspace.replayable, submission.retained, fixed_layout_,
                   submission.retry, evaluate);
        return;
      }
#endif
      (submission.domain ? domain_graph_ : full_graph_)
          .run(key, gpu, evaluate, replay_producer(submission.step));
    } else if (submission.rejected()) {
      return;
    } else {
      evaluate();
    }
    if (submission.domain && submission.targets.atom_energy) {
      const auto local = call.graph.local;
      torch::from_blob(call.outputs.atom_energy, {local}, energy_.options())
          .copy_(energy_.narrow(0, 0, local));
    }
  }

 private:
  struct Layout {
    const void* program;
    int device;
    bool exchange;
    bool replicated;
    std::int64_t total;
    Mesh mesh;
    const void* vectors;
    std::int64_t rows;
    std::int64_t edge_storage;

    bool same_owner(const Layout& other) const {
      return program == other.program && device == other.device &&
             exchange == other.exchange && replicated == other.replicated;
    }

    // Within a producer allocation the storage length, row bucket and
    // degree bound can vary. A changed mesh needs a fresh memory budget.
    bool same_capacity(const Layout& other) const {
      return same_owner(other) && total == other.total && mesh == other.mesh &&
             vectors == other.vectors;
    }
  };

  // Include every captured address, extent, stream and callback layout from
  // the resolved submission. Bucketed domains capture the staging address.
  GraphReplay::Key replay_key(const CanonicalSubmission& submission) const {
    const auto& call = submission.call;
    const auto& graph = call.graph;
    const auto& targets = submission.targets;
    const auto* step = submission.step;
    GraphReplay::Key key;
    key.reserve(36 + static_cast<std::size_t>(step ? step->layout_size : 0));
    key.insert(key.end(),
               {address_key(graph.atype),
                address_key(graph.source),
                address_key(graph.edge_vec),
                address_key(graph.destination_row_ptr),
                address_key(graph.source_row_ptr),
                address_key(graph.source_order),
                address_key(graph.spin),
                address_key(submission.long_range ? call.coord : nullptr),
                address_key(targets.atom_energy),
                address_key(targets.force),
                address_key(targets.magnetic),
                address_key(targets.virial),
                address_key(targets.atom_virial),
                address_key(call.context.stream),
                graph.width,
                step ? step->layout_size : 0,
                address_key(submission.selected),
                species.generation,
                submission.rows,
                graph.total,
                graph.edge_storage,
                submission.device.index(),
                workspace.row_bound});
    if (step) {
      key.push_back(reinterpret_cast<std::intptr_t>(step->bind_stream));
      key.push_back(reinterpret_cast<std::intptr_t>(step->fill));
      key.push_back(reinterpret_cast<std::intptr_t>(step->consume));
      key.insert(key.end(), step->layout, step->layout + step->layout_size);
    }
    if (submission.long_range) {
      key.push_back(address_key(submission.cell.data_ptr()));
      key.insert(key.end(), submission.mesh.begin(), submission.mesh.end());
    }
    if (submission.exchange) {
      key.insert(key.end(),
                 {submission.fold_force,
                  static_cast<std::int64_t>(halo_->generation()),
                  address_key(submission.exchange->swaps.data_ptr()),
                  address_key(submission.exchange->send_nodes.data_ptr())});
    }
    return key;
  }

  // Eager submissions can still be using field storage when there is no
  // graph to drain. A changed shape retires all tally variants together.
  void retire_workspace(GraphReplay::Pool pool) {
    invalidate(pool);
    if (workspace.storage ||
        (workspace.field && pool == GraphReplay::Pool::Release)) {
      wait();
    }
    if (pool == GraphReplay::Pool::Release) {
      workspace.field.reset();
    }
  }

  // The layout describes the live workspace, including replica policy and
  // row bounds. Equal geometry alone cannot restore these after a reset.
  void reset_workspace() {
    retire_workspace(GraphReplay::Pool::Release);
    workspace = {};
    layout_ = {};
  }

  Layout layout_{};
  std::optional<Mesh> mesh_;
  int mesh_calls_ = 0;
  at::Tensor source_placeholder_;
  std::int64_t domain_nodes_ = 0;
  CanonicalNodeBucket bucket_;
  const void* stream_ = nullptr;
  torch::Tensor count_, energy_, cell_;
  // Destruction is in reverse declaration order. Captured launches own
  // references to the prepared swap buffers and transport until retirement.
  std::optional<at::Tensor> previous_;
  std::unique_ptr<CanonicalHalo> halo_;
  bool fixed_layout_ = false;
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
