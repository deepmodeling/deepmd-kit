// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <c10/core/DeviceGuard.h>

#include "execution/workspace.h"
#include "graph/long_range.h"
#include "host/frame.h"
#include "session/energy.h"

namespace deepmd::runtime {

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

  std::vector<at::Tensor> evaluate(EnergySession& model,
                                   LocalNodeExtent::Tally tally) const {
    const auto nodes = graph.atype.size(0);
    const LocalNodeExtent extent(graph.n_local.data_ptr(), nodes, tally);
    auto& program = model.select(nodes, graph.source.size(0));
    return run(program, model.program.main_halo, model.global_count.get());
  }

  // A rank without nodes participates in every long-range collective. The
  // single excluded type contributes no source or atom to the global frame.
  static void join(EnergySession& model,
                   const void* world,
                   const std::vector<double>& box,
                   LocalNodeExtent::Tally tally) {
    const auto i64 = torch::dtype(torch::kInt64).device(model.device);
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
        model.canonical_charge_spin,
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
    if (step && (!step->bind_stream || !step->consume || !stream ||
                 !step->layout || step->layout_size <= 0)) {
      throw deepmd_exception(
          "A canonical engine step requires a stream, consumer and nonempty "
          "layout key.");
    }
    if (!atype || !source || !edge_vec || !destination_rows ||
        (native_spin && !spin)) {
      throw deepmd_exception(
          "compute_canonical_graph_gpu: missing graph or moment input.");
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

  CanonicalGraphTensorPack wrap(const CanonicalExecution& execution,
                                const HaloTensors* exchange,
                                const torch::TensorOptions& i64) const {
    const auto index = i64.dtype(width == DP_CANONICAL_INDEX32 ? torch::kInt32
                                                               : torch::kInt64);
    // The forward only reads caller storage. Wrapping it queries the driver,
    // so these views are constructed inside capture and skipped on replay.
    CanonicalGraphTensorPack graph;
    graph.atype =
        torch::from_blob(const_cast<std::int64_t*>(atype), {total}, i64);
    graph.source = torch::from_blob(const_cast<void*>(source), {edges}, index);
    graph.edge_vec = torch::from_blob(const_cast<float*>(edge_vec), {edges, 3},
                                      i64.dtype(torch::kFloat32));
    graph.destination_row_ptr = torch::from_blob(
        const_cast<std::int64_t*>(destination_rows), {total + 1}, i64);
    graph.source_row_ptr =
        source_rows ? torch::from_blob(const_cast<std::int64_t*>(source_rows),
                                       {total + 1}, i64)
                    : execution.source_placeholder;
    graph.source_order =
        source_order ? torch::from_blob(const_cast<std::int64_t*>(source_order),
                                        {edges}, i64)
                     : execution.source_placeholder;
    graph.n_node = exchange ? exchange->n_node : torch::full({1}, total, i64);
    graph.n_local = exchange ? exchange->n_local : execution.count(local, i64);
    return graph;
  }

  // A changing reciprocal mesh can make recapture more expensive than eager
  // evaluation. A distributed mesh can only transition in a collective epoch.
  bool stable_mesh(CanonicalExecution& execution, const Mesh& mesh) const {
    if (world) {
      return halo != nullptr;
    }
    constexpr std::int64_t stable_calls = 64;
    if (execution.mesh != mesh) {
      execution.mesh_calls = execution.mesh ? 0 : stable_calls;
      execution.mesh = mesh;
      execution.invalidate();
    }
    if (execution.mesh_calls < stable_calls) {
      ++execution.mesh_calls;
      return false;
    }
    return true;
  }

  void submit(EnergySession& model) const {
    if (!model.program.canonical) {
      throw deepmd_exception(
          "compute_canonical_graph_gpu requires a compact canonical artifact.");
    }
    if (!model.device.is_cuda()) {
      throw deepmd_exception(
          "compute_canonical_graph_gpu requires a CUDA device.");
    }
    // The moment input remains mandatory when a spin caller supplies only
    // species metadata. Such a request returns forces through pointers.
    const bool native = model.program.spin_scheme == SpinScheme::Native;
    const auto* step = native && request && !request->consume &&
                               !request->fill && !request->bind_stream
                           ? nullptr
                           : request;
    const bool reads_halo = model.program.main_halo;
    const CanonicalSubmission submission(halo, step, atom_virial);
    check_canonical_halo(halo, reads_halo, local, total, submission.fold_force);

    std::vector<double> cell_values;
    bool long_range = false;
    bool replicated = false;
    if (!native) {
      long_range = model.program.long_range;
      if (long_range) {
        if (box) {
          cell_values.assign(box, box + 9);
        }
        check_long_range_box(cell_values, model.mesh_spacing.has_value());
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
      if (atom_virial && !model.program.do_atomic_virial) {
        throw deepmd_exception(
            "compute_canonical_graph_gpu: the per-atom virial was requested, "
            "but this .pt2 model was exported without it "
            "(do_atomic_virial=False).");
      }
      // An explicitly empty exchange identifies a complete replica domain.
      // All rows supply features. Only the owned prefix seeds the derivative.
      replicated = model.program.replicated_domain && step && !world && halo &&
                   !halo->nswap && !halo->collective &&
                   !halo->plan_generation && !halo->d_sendlist &&
                   !halo->d_required && local > 0;
    }
    const bool empty_domain = long_range && world && total == 0;
    validate(step, native, model.program.source_csr, empty_domain);

    const std::lock_guard<std::mutex> lock(model.mutex);
    const auto& device = model.device;
    const int gpu = device.index();
    const c10::DeviceGuard guard(device);
    const CallerStreamScope stream_scope(stream, gpu);
#ifndef DEEPMD_TORCH_HAS_CUDA
    check_device_buffers(
        device, {atype, source, edge_vec, destination_rows, source_rows,
                 source_order, spin, magnetic, long_range ? coord : nullptr,
                 atom_energy, force, virial, atom_virial});
    if (halo) {
      check_device_buffers(device, {halo->d_sendlist, halo->d_required});
    }
#endif
    const auto i64 = torch::TensorOptions().dtype(torch::kInt64).device(device);
    if (replicated &&
        (!model.global_count || model.global_count->value() < total)) {
      throw deepmd_exception(
          "A replicated canonical domain requires the full frame atom count");
    }
    if (!model.execution) {
      model.execution = std::make_unique<CanonicalExecution>();
    }
    auto& execution = *model.execution;
    execution.acquire();
    execution.prepare_species(request, model.condition_generation);
    execution.prepare(!halo && !long_range, local, total, stream, i64,
                      atom_energy != nullptr);
    const auto* exchange =
        halo && !replicated ? &execution.prepare_halo(*halo, device, world,
                                                      local, total, long_range)
                            : nullptr;
    at::Tensor cell;
    Mesh mesh{};
    bool allow_replay = !replicated;
    if (long_range) {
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
      cell = execution.hold_cell(cell_values);
      if (box) {
        mesh = meshDims(cell_values, *model.mesh_spacing);
      }
      allow_replay = stable_mesh(execution, mesh);
    }
    if (!source_rows && !execution.source_placeholder.defined()) {
      execution.source_placeholder = torch::zeros({2}, i64);
    }
    auto& program = model.select(total, edges);
    execution.prepare_workspace(&program, total, edges, gpu,
                                replicated || (halo && halo->nswap),
                                destination_rows, edge_vec, mesh);
    CanonicalWorkspace piece;
    piece.replicated = true;
    piece.panel_bytes = execution.replica_panel_bytes;
    auto* workspace = replicated ? &piece : &execution.workspace;
    const auto evaluate = [&] {
      if (step && step->fill) {
        step->fill(step->context);
      }
      const auto graph = wrap(execution, exchange, i64);
      const auto launch_rows = reads_halo ? total : execution.rows;
      const LocalNodeExtent extent(graph.n_local.data_ptr(), launch_rows,
                                   tally(), &execution.species);
      const CanonicalWorkspace::Binding storage(graph.n_local.data_ptr(),
                                                workspace);
      CanonicalInputs inputs{
          graph, model.canonical_charge_spin, world, exchange, {}, {}, cell};
      if (spin) {
        inputs.spin = torch::from_blob(const_cast<float*>(spin), {total, 3},
                                       i64.dtype(torch::kFloat32));
      }
      if (long_range) {
        inputs.coord = torch::from_blob(const_cast<double*>(coord), {total, 3},
                                        i64.dtype(torch::kFloat64));
      }
      std::map<std::string, at::Tensor> output;
      extract_outputs(
          output, model.output_keys,
          inputs.run(program, reads_halo, model.global_count.get()));
      execution.deliver(step, output, total, atom_energy, force, virial,
                        atom_virial, submission.fold_force ? exchange : nullptr,
                        magnetic);
    };

    if (allow_replay && execution.can_replay(local, total, halo)) {
      // The placeholders never move. Null keys distinguish them from a
      // caller's source ordering without performing a driver pointer query.
      auto key = execution.key(atom_energy, step ? nullptr : force, virial,
                               atom_virial, atype, source, edge_vec,
                               destination_rows, source_rows, source_order);
      key.insert(key.end(), {address_key(&program), model.condition_generation,
                             address_key(stream), step && step->fill});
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
                    halo, submission.retry);
    } else if (!submission.retry || !submission.retry->overflow()) {
      evaluate();
    }
    execution.copy_energy(atom_energy, local);
    if (replicated) {
      // All pieces use the same panel sizes and CSR reduction order.
      execution.replica_panel_bytes = piece.panel_bytes;
    }
    execution.finish(stream, gpu);
  }
};

}  // namespace deepmd::runtime
