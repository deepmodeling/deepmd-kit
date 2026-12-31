// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <c10/core/DeviceGuard.h>

#include "execution/request.h"
#include "execution/workspace.h"
#include "graph/cell.h"
#include "graph/long_range.h"
#include "session/energy.h"

namespace deepmd::runtime {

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
                         LocalNodeExtent::Tally tally) const {
    auto args = pack(model);
    return model.run_prepared(
        model.select(graph.atype.size(0), graph.source.size(0)), args, tally);
  }

  // A rank without nodes participates in every long-range collective. The
  // single excluded type contributes no source or atom to the global frame.
  static std::vector<at::Tensor> empty_inputs(const EnergySession& model,
                                              const void* world,
                                              const at::Tensor& condition,
                                              const std::vector<double>& box) {
    const auto i64 = torch::dtype(torch::kInt64).device(model.device);
    constexpr std::int64_t nodes = 1;
    const auto count = torch::full({1}, nodes, i64);
    const auto empty = pad_canonical_graph(
        {torch::full({nodes}, -1, i64), count, count,
         torch::empty({0}, i64.dtype(torch::kInt32)),
         torch::empty({0, 3}, i64.dtype(torch::kFloat32)),
         torch::zeros({nodes + 1}, i64), torch::zeros({nodes + 1}, i64),
         torch::empty({0}, i64)});
    return CanonicalInputs{empty,
                           condition,
                           world,
                           nullptr,
                           {},
                           torch::zeros({nodes, 3}, i64.dtype(torch::kFloat64)),
                           cell_tensor(box)}
        .pack(model);
  }

  std::vector<at::Tensor> pack(const EnergySession& model) const {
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
    if (cell.defined() || model.program.main_halo) {
      inputs.push_back(exchange && exchange->communicator.defined()
                           ? exchange->communicator
                           : communicator_tensor(world));
    }
    if (cell.defined()) {
      inputs.push_back(cell);
    }
    if (model.program.main_halo) {
      const auto& halo =
          exchange ? *exchange : empty_halo(graph.atype.device());
      inputs.push_back(halo.send_nodes);
      inputs.push_back(halo.swaps);
    }
    if (model.global_count) {
      model.global_count->append(inputs);
    }
    return inputs;
  }
};

inline void EnergySession::submit_canonical(const CanonicalRequest& call) {
  if (!program.canonical) {
    throw deepmd_exception(
        "compute_canonical_graph_gpu requires a compact canonical artifact.");
  }
  if (!device.is_cuda()) {
    throw deepmd_exception(
        "compute_canonical_graph_gpu requires a CUDA device.");
  }
  const std::lock_guard<std::mutex> lock(mutex);
  const c10::DeviceGuard guard(device);
  CanonicalSubmission submission(call, program, device);
  const auto& graph = call.graph;
  const auto& context = call.context;
  const auto* halo = context.halo;
  const auto i64 = torch::TensorOptions().dtype(torch::kInt64).device(device);
  const bool cached = execution && execution->begin(submission);
  std::unique_ptr<CanonicalHalo> next;
  std::vector<double> cell_values;
  std::vector<at::Tensor> empty_inputs;
  // Destroy the stream scope before local tensors so error cleanup drains them.
  std::optional<CallerStreamScope> stream_scope;
  const auto agreement = prepare_domain(
      submission.collective() && !submission.retained ? context.world : nullptr,
      [&] {
        submission.check(program);
        check_atomic_virial(call.outputs.atom_virial, program.do_atomic_virial);
        check_condition({}, 1);
        stream_scope.emplace(context.stream, device.index());
        if (submission.long_range) {
          if (call.box) {
            cell_values.assign(call.box, call.box + 9);
          }
          check_long_range_box(cell_values, mesh_spacing.has_value());
          if (graph.total > 0 && !call.coord) {
            throw deepmd_exception(
                "Long-range inference requires node positions in d_coord.");
          }
          if (!context.world && !call.box && graph.total != graph.local) {
            throw deepmd_exception(
                "A non-periodic long-range frame requires a complete system "
                "(nall_nodes == nloc) or a partition communicator.");
          }
        }
    // CUDA normally checks storage when constructing graph views. For
    // a collective submission those checks would follow the domain vote.
    // A fixed layout retains the addresses validated at its first vote.
#ifdef DEEPMD_TORCH_HAS_CUDA
        const bool check_buffers =
            submission.collective() && context.world && !submission.retained;
#else
        constexpr bool check_buffers = true;
#endif
        if (check_buffers) {
          if (!submission.empty_domain) {
            check_device_buffers(
                device,
                {graph.atype, graph.source, graph.edge_vec,
                 graph.destination_row_ptr, graph.source_row_ptr,
                 graph.source_order, graph.spin,
                 submission.long_range ? call.coord : nullptr,
                 submission.targets.magnetic,
                 graph.local ? call.outputs.atom_energy : nullptr,
                 submission.targets.force, submission.targets.atom_virial});
          }
          check_device_buffers(device, {submission.targets.virial});
          if (halo) {
            check_device_buffers(device, {halo->d_sendlist, halo->d_required});
          }
        }
        if (submission.replicated &&
            (!global_count || global_count->value() < graph.total)) {
          throw deepmd_exception(
              "A replicated canonical domain requires the full frame atom "
              "count.");
        }
        if (!execution) {
          execution = std::make_unique<CanonicalExecution>();
        }
        execution->prepare_species(context.request, condition_generation,
                                   program.ntypes);
        execution->prepare(submission, i64);
        if (halo && !submission.replicated) {
          next = execution->stage_halo(submission, cached);
        }
        if (submission.empty_domain) {
          // An empty participant needs no activation workspace.
          empty_inputs = CanonicalInputs::empty_inputs(
              *this, context.world, canonical_charge_spin, cell_values);
          submission.selected = &select(0, 0);
        } else {
          if (submission.long_range) {
            submission.cell = execution->hold_cell(cell_values);
            if (call.box) {
              submission.mesh = mesh_dims(cell_values, *mesh_spacing);
            }
            submission.allow_replay =
                submission.allow_replay &&
                execution->stable_mesh(submission.mesh, context);
          }
          submission.selected = &select(graph.total, graph.edge_storage);
          execution->prepare_workspace(submission);
        }
        DomainCheck check{false, cached};
        if (halo && halo->collective) {
          check.exchange = submission.fold_force ? DomainCheck::Folded
                                                 : DomainCheck::Collective;
          check.fixed =
              submission.epoch && submission.epoch == halo->plan_generation;
        }
        return check;
      });

  if (halo && !submission.replicated) {
    execution->bind_halo(submission, std::move(next), agreement);
  }
  // Prepare every partition before an empty rank joins the long-range
  // collective with a masked node.
  if (submission.empty_domain) {
    if (!submission.rejected()) {
      run_prepared(*submission.selected, empty_inputs, call.outputs.tally());
      if (submission.targets.virial) {
        torch::from_blob(submission.targets.virial, {9},
                         i64.dtype(torch::kFloat64))
            .zero_();
      }
    }
  } else {
    const auto total = graph.total;
    const auto evaluate = [&] {
      if (submission.step && submission.step->fill) {
        submission.step->fill(submission.step->context);
      }
      const auto pack = execution->wrap(submission, i64);
      const LocalNodeExtent extent(pack.n_local.data_ptr(),
                                   program.main_halo ? total : submission.rows,
                                   call.outputs.tally(), &execution->species);
      const CanonicalWorkspace::Binding storage(pack.n_local.data_ptr(),
                                                &execution->workspace);
      CanonicalInputs inputs{
          pack, canonical_charge_spin, context.world, submission.exchange, {},
          {},   submission.cell};
      if (graph.spin) {
        inputs.spin = torch::from_blob(const_cast<float*>(graph.spin),
                                       {total, 3}, i64.dtype(torch::kFloat32));
      }
      if (submission.long_range) {
        inputs.coord = torch::from_blob(const_cast<double*>(call.coord),
                                        {total, 3}, i64.dtype(torch::kFloat64));
      }
      auto args = inputs.pack(*this);
      execution->deliver(submission,
                         read_outputs(submission.selected->run(args), total));
    };
    execution->execute(submission, evaluate);
  }
  execution->finish(*stream_scope);
}

}  // namespace deepmd::runtime
