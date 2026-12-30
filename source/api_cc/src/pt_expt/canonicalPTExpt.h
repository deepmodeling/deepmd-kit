// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <c10/core/DeviceGuard.h>
#include <c10/util/bit_cast.h>

#include "longRangePTExpt.h"
#include "modelPTExpt.h"

namespace deepmd {

class NativeSpinPTExpt;

namespace ptexpt {

inline LocalNodeExtent::Tally host_tally(bool atomic) {
  return atomic ? LocalNodeExtent::Tally::Atomic
                : LocalNodeExtent::Tally::Global;
}

// A missing box represents an open frame. The archive still expects a
// float64 CPU tensor with shape (1, 9).
inline at::Tensor cell_tensor(const std::vector<double>& box) {
  auto cell = torch::zeros({1, 9}, torch::kFloat64);
  std::copy(box.begin(), box.end(), cell.data_ptr<double>());
  return cell;
}

// The graph prefix is fixed. Spin, charge, coordinates, communication and
// global counts are positional inputs only when the archive reads them.
struct CanonicalInputs {
  const CanonicalGraphTensorPack& graph;
  const torch::Tensor& charge;
  const void* world;
  const HaloTensors* exchange;
  at::Tensor spin, coord, cell;

  using Loader = torch::inductor::AOTIModelPackageLoader;

  template <class Backend>
  static Loader& select(Backend& model,
                        std::int64_t nodes,
                        std::int64_t edges) {
    if (!model.planner_) {
      return *model.loader;
    }
    // Release the previous graph pools before measuring available memory.
    if (model.canonical_execution_ && !model.planner_->matches(nodes, edges)) {
      model.canonical_execution_->invalidate();
    }
    return model.planner_->select(*model.loader, model.gpu_id, nodes, edges);
  }

  template <class Backend>
  std::vector<at::Tensor> evaluate(Backend& model,
                                   LocalNodeExtent::Tally tally) const {
    const std::lock_guard<std::recursive_mutex> lock(model.evaluation_mutex_);
    const auto nodes = graph.atype.size(0);
    const LocalNodeExtent extent(graph.n_local.data_ptr(), nodes, tally);
    auto& program = select(model, nodes, graph.source.size(0));
    return run(program, model.canonical_graph_requires_halo(),
               model.global_count_.get());
  }

  // A rank without nodes participates in every long-range collective. The
  // single excluded type contributes no source or atom to the global frame.
  template <class Backend>
  static void join(Backend& model,
                   const void* world,
                   const std::vector<double>& box,
                   LocalNodeExtent::Tally tally) {
    const auto i64 = torch::TensorOptions()
                         .dtype(torch::kInt64)
                         .device(torch::Device(torch::kCUDA, model.gpu_id));
    const auto count = torch::ones({1}, i64);
    const CanonicalGraphTensorPack empty{
        torch::full({1}, -1, i64),
        count,
        count,
        torch::zeros({2}, i64.dtype(torch::kInt32)),
        torch::zeros({2, 3}, i64.dtype(torch::kFloat32)),
        torch::zeros({2}, i64),
        torch::zeros({2}, i64),
        torch::arange(2, i64)};
    const CanonicalInputs inputs{
        empty,
        model.canonical_charge_spin_,
        world,
        nullptr,
        {},
        torch::zeros({1, 3}, i64.dtype(torch::kFloat64)),
        cell_tensor(box)};
    inputs.evaluate(model, tally);
  }

  std::vector<at::Tensor> run(Loader& program,
                              bool reads_halo,
                              const GlobalAtomCount* count) const {
    std::vector<at::Tensor> inputs = {
        graph.atype,          graph.n_node,
        graph.n_local,        canonicalIndexBytes(graph.source),
        graph.edge_vec,       graph.destination_row_ptr,
        graph.source_row_ptr, graph.source_order};
    if (spin.defined()) {
      inputs.push_back(spin.to(torch::kFloat32));
    }
    if (charge.defined()) {
      inputs.push_back(charge);
    }
    if (cell.defined()) {
      inputs.push_back(coord);
    }
    if (cell.defined() || reads_halo) {
      inputs.push_back(exchange && exchange->communicator.defined()
                           ? exchange->communicator
                           : communicator_tensor(world));
    }
    if (cell.defined()) {
      inputs.push_back(cell);
    }
    if (reads_halo) {
      const auto& halo =
          exchange ? *exchange : empty_halo(graph.atype.device());
      inputs.push_back(halo.send_nodes);
      inputs.push_back(halo.swaps);
    }
    if (count) {
      count->append(inputs, graph.n_local);
    }
    return program.run(inputs);
  }
};

// One borrowed device call. The launch, storage, and replay key all use the
// same request. A step consumes forces directly while the model owns them.
struct CanonicalRequest {
  double* atom_energy;
  double* force;
  double* virial;
  double* atom_virial;
  const std::int64_t* atype;
  const void* source;
  DP_CanonicalIndexWidth width;
  const float* edge_vec;
  const std::int64_t* destination_rows;
  const std::int64_t* source_rows;
  const std::int64_t* source_order;
  void* world;
  const DP_HaloExchange* halo;
  std::int64_t local, total, edges;
  void* stream;
  const DP_CanonicalStep* request;
  const double* coord = nullptr;
  const double* box = nullptr;
  const float* spin = nullptr;
  double* magnetic = nullptr;
  DirectEdges* direct = DirectEdges::Binding::lookup(source);
  DirectWriteback* sink = direct ? direct->writeback : nullptr;
  PairVirial* pair = PairVirial::Binding::lookup(edge_vec);

  using Mesh = std::array<std::int64_t, 3>;
  using Tally = LocalNodeExtent::Tally;

  Tally tally() const {
    return atom_virial ? Tally::Atomic : virial ? Tally::Global : Tally::None;
  }

  void validate(const DP_CanonicalStep* step,
                bool native_spin,
                bool requires_source,
                bool empty_domain) const {
    if (empty_domain && !local && !edges) {
      return;
    }
    if (local < 0 || total <= 0 || local > total || edges < 2) {
      throw deepmd_exception("invalid compact canonical graph dimensions.");
    }
    check_canonical_index(source, width, total);
    if (step && (!step->bind_stream || (!sink && !step->consume) || !stream ||
                 !step->layout || step->layout_size <= 0)) {
      throw deepmd_exception(
          "A canonical engine step requires a stream, consumer and nonempty "
          "layout key.");
    }
    if (!atype || !source || (!edge_vec && !direct) || !destination_rows ||
        (native_spin && !spin)) {
      throw deepmd_exception(
          "compute_canonical_graph_gpu: missing graph or moment input.");
    }
    if (pair && (!atom_virial || !pair->output || native_spin)) {
      throw deepmd_exception("Endpoint stress requires an atomic virial.");
    }
    if (direct &&
        (native_spin || !step || halo || !local || edge_vec || atom_virial ||
         source_rows || width != DP_CANONICAL_INDEX32 || edges < 3 ||
         !direct->reciprocal || !direct->packed_images ||
         address_key(direct->packed_images) % 16 || !sink || !sink->prepare ||
         !force || !atom_energy || !virial || !sink->buffers.forces ||
         sink->buffers.forces == force || !sink->buffers.active ||
         !sink->buffers.expired)) {
      throw deepmd_exception("Invalid packed canonical writeback.");
    }
    if (!step &&
        (!force || (local && !atom_energy) || (native_spin && !magnetic))) {
      throw deepmd_exception(
          "compute_canonical_graph_gpu: missing force or owned energy output.");
    }
    if ((!source_rows || !source_order) &&
        (source_rows || source_order || atom_virial || requires_source)) {
      throw deepmd_exception(
          "compute_canonical_graph_gpu: the source CSR may be omitted only as "
          "a pair, without a per-atom virial, and only for an artifact that "
          "assembles the force without it.");
    }
  }

  // The forward only reads these borrowed inputs. Construct every view
  // inside capture so the driver's pointer queries are skipped on replay.
  static at::Tensor view(const void* data,
                         at::IntArrayRef size,
                         const at::TensorOptions& options) {
    return torch::from_blob(const_cast<void*>(data), size, options);
  }

  template <class Backend>
  CanonicalGraphTensorPack wrap(const Backend& model,
                                const CanonicalExecution& execution,
                                const HaloTensors* exchange,
                                const torch::TensorOptions& i64) const {
    const auto index = i64.dtype(width == DP_CANONICAL_INDEX32 ? torch::kInt32
                                                               : torch::kInt64);
    CanonicalGraphTensorPack graph;
    graph.atype = view(atype, {total}, i64);
    // Only the bound operator reads these image indices. Expose three slots
    // to the archive instead of materializing a displacement per candidate.
    graph.source = view(source, {direct ? 3 : edges}, index);
    const auto f32 = i64.dtype(torch::kFloat32);
    graph.edge_vec =
        direct ? torch::empty({3, 3}, f32) : view(edge_vec, {edges, 3}, f32);
    // Until the operator has consumed a binding, lend the cleared force
    // scratch as an empty CSR. Its first total + 1 words fit even for N=1.
    graph.destination_row_ptr =
        direct && !execution.parameters
            ? view(sink->workspace.force, {total + 1}, i64).zero_()
            : view(destination_rows, {total + 1}, i64);
    graph.source_row_ptr = source_rows ? view(source_rows, {total + 1}, i64)
                                       : model.source_row_placeholder_;
    graph.source_order = source_order ? view(source_order, {edges}, i64)
                                      : model.source_order_placeholder_;
    graph.n_node = direct     ? execution.packed.nodes
                   : exchange ? exchange->n_node
                              : torch::full({1}, total, i64);
    graph.n_local = direct     ? execution.packed.owned
                    : exchange ? exchange->n_local
                               : execution.count(local, i64);
    return graph;
  }

  // A changing reciprocal mesh can make recapture more expensive than eager
  // evaluation. A distributed mesh can only transition in a collective epoch.
  template <class Backend>
  bool stable_mesh(Backend& model,
                   CanonicalExecution& execution,
                   const Mesh& mesh) const {
    if (world) {
      return halo != nullptr;
    }
    constexpr std::int64_t stable_calls = 64;
    if (model.long_range_mesh_ != mesh) {
      model.long_range_mesh_calls_ = model.long_range_mesh_ ? 0 : stable_calls;
      model.long_range_mesh_ = mesh;
      execution.invalidate();
    }
    if (model.long_range_mesh_calls_ < stable_calls) {
      ++model.long_range_mesh_calls_;
      return false;
    }
    return true;
  }

  template <class Backend>
  void submit(Backend& model) const {
    if (!model.uses_canonical_graph_inference()) {
      throw deepmd_exception(
          "compute_canonical_graph_gpu requires a compact canonical artifact.");
    }
    if (!model.gpu_enabled) {
      throw deepmd_exception(
          "compute_canonical_graph_gpu requires a CUDA device.");
    }
    // The moment input remains mandatory when a spin caller supplies only
    // species metadata. Such a request returns forces through pointers.
    constexpr bool native = std::is_same_v<Backend, NativeSpinPTExpt>;
    const auto* step = native && request && !request->consume &&
                               !request->fill && !request->bind_stream
                           ? nullptr
                           : request;
    const bool reads_halo = model.canonical_graph_requires_halo();
    const CanonicalSubmission submission(halo, step, atom_virial);
    check_canonical_halo(halo, reads_halo, local, total, submission.fold_force);

    std::vector<double> cell_values;
    bool long_range = false;
    bool replicated = false;
    if constexpr (!native) {
      if (direct && !model.supports_direct_graph()) {
        throw deepmd_exception("The model cannot consume packed images.");
      }
      long_range = model.long_range_;
      if (long_range) {
        if (box) {
          cell_values.assign(box, box + 9);
        }
        model.check_long_range_box(cell_values);
        if (total > 0 && !coord) {
          throw deepmd_exception(
              "compute_canonical_graph_gpu: a model with a long-range module "
              "reads the node positions (d_coord).");
        }
        if (!world && !box && total != local) {
          throw deepmd_exception(
              "A non-periodic long-range frame requires a complete system "
              "(nall_nodes == nloc) or a partition communicator.");
        }
      }
      if (atom_virial && !model.do_atomic_virial) {
        throw deepmd_exception(
            "compute_canonical_graph_gpu: the per-atom virial was requested, "
            "but this .pt2 model was exported without it "
            "(do_atomic_virial=False).");
      }
      // An explicitly empty exchange identifies a complete replica domain.
      // All rows supply features. Only the owned prefix seeds the derivative.
      replicated = model.canonical_replicated_domain_ && step && !world &&
                   halo && !halo->nswap && !halo->collective &&
                   !halo->plan_generation && !halo->d_sendlist &&
                   !halo->d_required && local > 0;
    }
    const bool empty_domain = long_range && world && total == 0;
    validate(step, native, model.canonical_requires_source_csr_, empty_domain);

    const std::lock_guard<std::recursive_mutex> lock(model.evaluation_mutex_);
    const int gpu = model.gpu_id;
    const torch::Device device(torch::kCUDA, gpu);
    const c10::DeviceGuard guard(device);
    const CallerStreamScope stream_scope(stream, gpu);
    const auto i64 = torch::TensorOptions().dtype(torch::kInt64).device(device);
    if (replicated &&
        (!model.global_count_ || model.global_count_->value() < total)) {
      throw deepmd_exception(
          "A replicated canonical domain requires the full frame atom count");
    }
    if (!model.canonical_execution_) {
      model.canonical_execution_ = std::make_unique<CanonicalExecution>();
    }
    auto& execution = *model.canonical_execution_;
    execution.acquire();
    execution.prepare_species(request, model.condition_generation_);
    execution.prepare(!direct && !halo && !long_range, local, total, stream,
                      i64, atom_energy != nullptr);
    const auto* exchange =
        halo && !replicated ? &execution.prepare_halo(*halo, device, world,
                                                      local, total, long_range)
                            : nullptr;
    at::Tensor cell;
    Mesh mesh{};
    bool allow_replay = !replicated;
    if constexpr (!native) {
      // All ranks prepare the partition before an empty rank participates
      // with a masked slot in the long-range exchange.
      if (empty_domain) {
        if (!submission.retry || !submission.retry->overflow()) {
          CanonicalInputs::join(model, world, cell_values, tally());
          if (virial) {
            torch::from_blob(virial, {9}, i64.dtype(torch::kFloat64)).zero_();
          }
        }
        execution.finish(stream, gpu);
        return;
      }
      if (long_range) {
        if (!model.long_range_cell_) {
          model.long_range_cell_ = std::make_unique<PinnedCell>();
        }
        cell = model.long_range_cell_->hold(cell_values, gpu);
        if (box) {
          mesh = meshDims(cell_values, model.mesh_spacing_);
        }
        allow_replay = stable_mesh(model, execution, mesh);
      }
    }
    if (!source_rows && !model.source_row_placeholder_.defined()) {
      model.source_row_placeholder_ = torch::zeros({2}, i64);
      model.source_order_placeholder_ = model.source_row_placeholder_;
    }
    auto& program = CanonicalInputs::select(model, total, edges);
    execution.prepare_workspace(
        &program, total, edges, gpu, replicated || (halo && halo->nswap),
        destination_rows, edge_vec, mesh, direct ? stream : nullptr);
    if (direct) {
      direct->parameters = &execution.parameters;
      if (direct->graphs) {
        *direct->graphs = {};
      }
      sink->force_only_launched = sink->written = false;
    }
    CanonicalWorkspace piece;
    piece.replicated = true;
    piece.panel_bytes = execution.replica_panel_bytes;
    auto* workspace = replicated ? &piece : &execution.workspace;
    const auto evaluate = [&] {
      if (pair) {
        pair->written = false;
      }
      torch::Tensor fixed;
      if (direct) {
#ifdef DEEPMD_TORCH_HAS_CUDA
        // Keep the type summary with the fixed-point accumulator. Only the
        // scalar seed is borrowed from the caller.
        using Work = dpa4c::DirectWorkspace;
        using Words = dpa4c::EvaluationWords;
        const auto size = total * Work::force_words;
        constexpr std::int64_t extra = (sizeof(Words) + 7) / 8;
        fixed = torch::empty({size + extra}, i64);
        auto* data = fixed.data_ptr<std::int64_t>();
        auto* words = reinterpret_cast<Words*>(data + size);
        // The canonical call owns the row and output extents.
        direct->source = source;
        direct->row_ptr = destination_rows;
        direct->storage = edges;
        sink->buffers.energies = atom_energy;
        sink->buffers.virial = virial;
        sink->workspace = {data, force, words, model.ntypes};
        direct->used = sink->written = sink->force_only_launched = false;
        sink->prepare(step->context,
                      c10::cuda::getCurrentCUDAStream(gpu).stream(),
                      sink->workspace);
#endif
      } else if (step && step->fill) {
        step->fill(step->context);
      }
      const auto graph = wrap(model, execution, exchange, i64);
      const auto launch_rows = reads_halo ? total : execution.rows;
      const LocalNodeExtent extent(graph.n_local.data_ptr(), launch_rows,
                                   tally(), &execution.species);
      const CanonicalWorkspace::Binding storage(graph.n_local.data_ptr(),
                                                workspace);
      CanonicalInputs inputs{
          graph, model.canonical_charge_spin_, world, exchange, {}, {}, cell};
      if (spin) {
        inputs.spin = view(spin, {total, 3}, i64.dtype(torch::kFloat32));
      }
      if (long_range) {
        inputs.coord = view(coord, {total, 3}, i64.dtype(torch::kFloat64));
      }
      std::map<std::string, at::Tensor> output;
      extract_outputs(
          output, model.output_keys,
          inputs.run(program, reads_halo, model.global_count_.get()));
      if (direct) {
        if (!direct->used || !sink->written ||
            sink->force_only_launched != sink->force_only) {
          throw deepmd_exception("Missing or incompatible direct writeback.");
        }
        return;
      }
      if (pair && !pair->written) {
        throw deepmd_exception("The operator did not produce endpoint stress.");
      }
      execution.deliver(step, output, total, atom_energy, force, virial,
                        atom_virial, submission.fold_force ? exchange : nullptr,
                        magnetic);
    };

    if (allow_replay && (direct ? execution.workspace.replayable
                                : execution.can_replay(local, total, halo))) {
      // The placeholders never move. Null keys distinguish them from a
      // caller's source ordering without performing a driver pointer query.
      auto key = execution.key(atom_energy, step && !direct ? nullptr : force,
                               virial, atom_virial, atype, source, edge_vec,
                               destination_rows, source_rows, source_order);
      key.insert(key.end(), {address_key(&program), model.condition_generation_,
                             address_key(stream),
                             address_key(pair ? pair->output : nullptr)});
      if (direct) {
        const auto& out = sink->buffers;
        const auto bits = [](double d) {
          return c10::bit_cast<std::int64_t>(d);
        };
        key.insert(
            key.end(),
            {address_key(step->context), address_key(direct->packed_images),
             bits(direct->length_scale), bits(direct->cutoff2),
             address_key(out.forces), address_key(out.active),
             address_key(out.overflow), address_key(out.local),
             address_key(out.thermo), address_key(out.expired), bits(out.scale),
             bits(out.energy_scale),
             reinterpret_cast<std::intptr_t>(sink->prepare)});
      }
      if (halo) {
        key.push_back(submission.fold_force);
      }
      if (native) {
        key.push_back(address_key(spin));
        key.push_back(address_key(step ? nullptr : magnetic));
      }
      if (long_range) {
        key.push_back(address_key(coord));
        key.push_back(address_key(cell.data_ptr()));
        key.insert(key.end(), mesh.begin(), mesh.end());
      }
      execution.run(std::move(key), total, edges, width, gpu, evaluate, step,
                    halo, submission.retry, direct);
    } else if (!submission.retry || !submission.retry->overflow()) {
      evaluate();
    }
    if (pair) {
      pair->written = true;
    }
    execution.copy_energy(atom_energy, local);
    if (replicated) {
      // All pieces use the same panel sizes and CSR reduction order.
      execution.replica_panel_bytes = piece.panel_bytes;
    }
    if constexpr (!native) {
      if (model.long_range_periodic_) {
        model.long_range_cell_->record();
      }
    }
    execution.finish(stream, gpu, direct ? direct->graphs : nullptr);
  }
};

}  // namespace ptexpt
}  // namespace deepmd
