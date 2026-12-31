// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <c10/core/DeviceGuard.h>

#include "execution/request.h"
#include "execution/workspace.h"
#include "graph/cell.h"
#include "graph/long_range.h"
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

  EnergyOutputs evaluate(EnergySession& model,
                         LocalNodeExtent::Tally tally,
                         Program* selected = nullptr) const {
    const auto nodes = graph.atype.size(0);
    const LocalNodeExtent extent(graph.n_local.data_ptr(), nodes, tally);
    auto& program =
        selected ? *selected : model.select(nodes, graph.source.size(0));
    return model.read_outputs(
        run(program, model.program.main_halo, model.global_count.get()), nodes);
  }

  // A rank without nodes participates in every long-range collective. The
  // single excluded type contributes no source or atom to the global frame.
  static void join(EnergySession& model,
                   const void* world,
                   const at::Tensor& condition,
                   const std::vector<double>& box,
                   LocalNodeExtent::Tally tally) {
    const auto i64 = torch::dtype(torch::kInt64).device(model.device);
    constexpr std::int64_t nodes = 1;
    const auto count = torch::full({1}, nodes, i64);
    const auto empty = pad_canonical_graph(
        {torch::full({nodes}, -1, i64), count, count,
         torch::empty({0}, i64.dtype(torch::kInt32)),
         torch::empty({0, 3}, i64.dtype(torch::kFloat32)),
         torch::zeros({nodes + 1}, i64), torch::zeros({nodes + 1}, i64),
         torch::empty({0}, i64)});
    const CanonicalInputs inputs{
        empty,
        condition,
        world,
        nullptr,
        {},
        torch::zeros({nodes, 3}, i64.dtype(torch::kFloat64)),
        cell_tensor(box)};
    // An empty participant needs no activation workspace.
    inputs.evaluate(model, tally, &model.select(0, 0));
  }

  std::vector<at::Tensor> run(Program& program,
                              bool reads_halo,
                              const GlobalAtomCount* count) const {
    std::vector<at::Tensor> inputs = {
        graph.atype,          graph.n_node,
        graph.n_local,        canonical_index_bytes(graph.source),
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
      count->append(inputs);
    }
    return program.run(inputs);
  }
};

inline void submit_canonical(EnergySession& model,
                             const CanonicalRequest& call) {
  const auto& graph = call.graph;
  const auto& outputs = call.outputs;
  const auto& context = call.context;
  const auto* coord = call.coord;
  const auto* box = call.box;
  if (!model.program.canonical) {
    throw deepmd_exception(
        "compute_canonical_graph_gpu requires a compact canonical artifact.");
  }
  if (!model.device.is_cuda()) {
    throw deepmd_exception(
        "compute_canonical_graph_gpu requires a CUDA device.");
  }
  const CanonicalSubmission submission(call, model.program);
  const auto* step = submission.step;
  const auto* halo = context.halo;
  const auto local = graph.local;
  const auto total = graph.total;
  const bool reads_halo = model.program.main_halo;
  const std::lock_guard<std::mutex> lock(model.mutex);
  const auto& device = model.device;
  const int gpu = device.index();
  const c10::DeviceGuard guard(device);
  std::optional<CallerStreamScope> stream_scope;
  const auto i64 = torch::TensorOptions().dtype(torch::kInt64).device(device);
  const bool cached =
      model.execution && model.execution->has_halo(halo, context.world);
  // Fixed-layout producers guarantee stable pointers on every participating
  // rank until their next collective transition.
  const bool fixed = cached && submission.epoch == halo->plan_generation;
  const bool collective = submission.long_range || (halo && halo->collective);
  std::vector<double> cell_values;
  at::Tensor cell;
  CanonicalExecution::Mesh mesh{};
  bool allow_replay = !submission.replicated;
  Program* selected = nullptr;
  const bool reuse =
      prepare_domain(collective && !fixed ? context.world : nullptr, [&] {
        submission.check(call, model.program);
        check_atomic_virial(outputs.atom_virial,
                            model.program.do_atomic_virial);
        model.check_condition({}, 1);
        stream_scope.emplace(context.stream, gpu);
        if (submission.long_range) {
          if (box) {
            cell_values.assign(box, box + 9);
          }
          check_long_range_box(cell_values, model.mesh_spacing.has_value());
          if (total > 0 && !coord) {
            throw deepmd_exception(
                "Long-range inference requires node positions in d_coord.");
          }
          if (!context.world && !box && total != local) {
            throw deepmd_exception(
                "A non-periodic long-range frame requires a complete system "
                "(nall_nodes == nloc) or a partition communicator.");
          }
        }
#ifndef DEEPMD_TORCH_HAS_CUDA
        check_device_buffers(
            device, {graph.atype, graph.source, graph.edge_vec,
                     graph.destination_row_ptr, graph.source_row_ptr,
                     graph.source_order, graph.spin,
                     submission.long_range ? coord : nullptr, outputs.magnetic,
                     outputs.atom_energy, outputs.force, outputs.virial,
                     outputs.atom_virial});
        if (halo) {
          check_device_buffers(device, {halo->d_sendlist, halo->d_required});
        }
#endif
        if (submission.replicated &&
            (!model.global_count || model.global_count->value() < total)) {
          throw deepmd_exception(
              "A replicated canonical domain requires the full frame atom "
              "count.");
        }
        if (!model.execution) {
          model.execution = std::make_unique<CanonicalExecution>();
        }
        auto& execution = *model.execution;
        execution.acquire();
        execution.prepare_species(context.request, model.condition_generation);
        execution.prepare(call, submission.long_range, i64);
        if (halo && !submission.replicated) {
          execution.check_halo(call, device, cached);
        }
        if (!submission.empty_domain) {
          if (submission.long_range) {
            cell = execution.hold_cell(cell_values);
            if (box) {
              mesh = mesh_dims(cell_values, *model.mesh_spacing);
            }
            allow_replay = execution.stable_mesh(mesh, context);
          }
          selected = &model.select(total, graph.edge_storage);
          execution.prepare_workspace(selected, call, gpu,
                                      submission.replicated, mesh);
        }
        return DomainCheck{true, false, cached};
      });
  auto& execution = *model.execution;
  const auto* exchange =
      halo && !submission.replicated
          ? &execution.bind_halo(call, device, reuse, submission.long_range)
          : nullptr;

  // Prepare every partition before an empty rank joins the long-range
  // collective with a masked node.
  if (submission.empty_domain) {
    if (!submission.retry || !submission.retry->overflow()) {
      CanonicalInputs::join(model, context.world, model.canonical_charge_spin,
                            cell_values, outputs.tally());
      if (outputs.virial) {
        torch::from_blob(outputs.virial, {9}, i64.dtype(torch::kFloat64))
            .zero_();
      }
    }
    execution.finish(context.stream, gpu);
    return;
  }

  CanonicalWorkspace piece;
  piece.replicated = true;
  piece.panel_bytes = execution.replica_panel_bytes;
  auto* workspace = submission.replicated ? &piece : &execution.workspace;
  const auto evaluate = [&] {
    if (step && step->fill) {
      step->fill(step->context);
    }
    const auto pack = execution.wrap(graph, exchange, i64);
    const auto launch_rows = reads_halo ? total : execution.rows;
    const LocalNodeExtent extent(pack.n_local.data_ptr(), launch_rows,
                                 outputs.tally(), &execution.species);
    const CanonicalWorkspace::Binding storage(pack.n_local.data_ptr(),
                                              workspace);
    CanonicalInputs inputs{
        pack, model.canonical_charge_spin, context.world, exchange, {}, {},
        cell};
    if (graph.spin) {
      inputs.spin = torch::from_blob(const_cast<float*>(graph.spin), {total, 3},
                                     i64.dtype(torch::kFloat32));
    }
    if (submission.long_range) {
      inputs.coord = torch::from_blob(const_cast<double*>(coord), {total, 3},
                                      i64.dtype(torch::kFloat64));
    }
    const auto output = model.read_outputs(
        inputs.run(*selected, reads_halo, model.global_count.get()), total);
    execution.deliver(step, output, total, outputs,
                      submission.fold_force ? exchange : nullptr);
  };

  if (allow_replay && execution.can_replay(local, total, halo)) {
    execution.run(call, submission, evaluate);
  } else if (!submission.retry || !submission.retry->overflow()) {
    evaluate();
  }
  execution.copy_energy(outputs.atom_energy, local);
  if (submission.replicated) {
    // All pieces use the same panel sizes and CSR reduction order.
    execution.replica_panel_bytes = piece.panel_bytes;
  }
  execution.finish(context.stream, gpu);
}

}  // namespace deepmd::runtime
