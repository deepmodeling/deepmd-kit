// SPDX-License-Identifier: LGPL-3.0-or-later
#include "model/PotentialModel.h"

#include <torch/csrc/inductor/aoti_package/model_package_loader.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <tuple>
#include <type_traits>
#include <utility>

#include "common.h"
#include "errors.h"
#include "execution/halo.h"
#include "graph/ranked.h"
#include "graph/tensors.h"
#include "host/batch.h"
#include "host/frame.h"
#include "local_node_extent.h"
#include "neighbor_list.h"
#include "session/canonical.h"

namespace deepmd::runtime {

template <typename Graph>
std::vector<at::Tensor> PotentialModel::model_graph_inputs(
    const Graph& graph,
    const GraphConditions& conditions,
    const torch::Tensor& coord,
    const std::vector<double>& box) {
  const auto& program = session_.program;
  auto inputs = graph_inputs(graph, conditions);
  if (program.long_range) {
    // A periodic frame holds no pair; the mesh describes its interactions.
    const auto vec_dtype =
        program.edge_fp32 ? torch::kFloat32 : torch::kFloat64;
    const auto pairs =
        box.empty() ? build_all_pairs_topology(coord, graph.atype,
                                               session_.pair_keep_table,
                                               program.ntypes, vec_dtype)
                    : build_guard_pair_topology(coord.device(), vec_dtype);
    inputs.insert(inputs.end(), pairs.begin(), pairs.end());
    if (session_.mesh_spacing) {
      const auto mesh =
          build_mesh_topology(coord, box, *session_.mesh_spacing, vec_dtype);
      inputs.insert(inputs.end(), mesh.begin(), mesh.end());
    }
  }
  return inputs;
}

template <typename T>
std::vector<double> PotentialModel::prepare_frame_domain(
    const std::vector<T>& box,
    const std::vector<int>& types,
    int ghosts,
    int ranks) const {
  const auto& program = session_.program;
  if (program.molecular) {
    if (!box.empty() || ghosts || ranks > 1) {
      throw deepmd_exception(
          "Molecular inference requires a complete non-periodic frame on one "
          "rank, without ghost atoms.");
    }
    const auto atoms = std::count_if(types.begin(), types.end(),
                                     [](int type) { return type >= 0; });
    if (atoms < program.min_frame_size) {
      throw deepmd_exception("Molecular inference requires at least " +
                             std::to_string(program.min_frame_size) +
                             " atoms, got " + std::to_string(atoms) + ".");
    }
    if (program.max_frame_size && atoms > *program.max_frame_size) {
      throw deepmd_exception("Molecular inference accepts at most " +
                             std::to_string(*program.max_frame_size) +
                             " atoms, got " + std::to_string(atoms) + ".");
    }
  }
  if (!program.long_range) {
    return {};
  }
  std::vector<double> cell(box.begin(), box.end());
  check_long_range_box(cell, session_.mesh_spacing.has_value());
  // On a single rank, ghosts are periodic images. Across domains only
  // the compact program gathers the owned atoms of the complete frame.
  if (box.empty() && ranks <= 1 && ghosts > 0) {
    throw deepmd_exception(
        "Received " + std::to_string(ghosts) +
        " ghost atoms without a cell on one MPI rank. For periodic systems, "
        "provide the cell and use a model that supports periodic boundaries. "
        "For non-periodic systems, provide the complete frame without ghosts.");
  }
  if (ranks > 1 && !program.canonical) {
    throw deepmd_exception(
        "Received " + std::to_string(ranks) +
        " MPI ranks. Run this long-range model on one rank or use a compact "
        "canonical archive for multi-rank inference.");
  }
  return cell;
}

template <typename T>
void PotentialModel::compute_external(FrameResults<T> output,
                                      const FrameInputs<T>& input,
                                      int nghost,
                                      const InputNlist& list,
                                      int ago) {
  const auto& program = session_.program;
  const auto& device = session_.device;
  std::vector<double> long_range_box;
  ExternalDomain domain(
      session_, topology_, input, list, nghost, ago, output,
      [&](const auto& domain_frame, int) {
        check_inputs(input, output, 1);
        long_range_box = prepare_frame_domain(input.box, domain_frame.types,
                                              domain_frame.ghosts, list.nprocs);
      },
      [&](auto& ready) {
        if (ready.empty()) {
          // Long-range collectives include empty domains.
          if (program.long_range && ready.world) {
            ready.inputs = CanonicalInputs::empty_inputs(
                session_, ready.world,
                session_.condition_tensor(input.charge_spin), long_range_box);
            ready.selected = &session_.select(0, 0);
          }
          return;
        }
        auto& frame = ready.frame;
        const int nloc = frame.owned;
        const int count = ready.nodes;
        const auto dtype = program.coord_dtype();
        const auto condition = session_.condition_tensor(input.charge_spin);
        const auto positions = ready.compact ? ready.positions
                               : program.bounded || program.long_range
                                   ? cartesian_tensor(frame.coord, device)
                                   : at::Tensor();
        const auto node_coord =
            program.long_range ? positions.narrow(0, 0, count) : at::Tensor();
        const auto bind = [&](const auto& graph) {
          ready.inputs = model_graph_inputs(
              graph,
              {{},
               make_fparam_tensor(input.fparam, session_.default_fparam,
                                  session_.dfparam, device, dtype),
               make_aparam_tensor(frame.aparam, nloc, count, session_.daparam,
                                  device, dtype),
               condition},
              node_coord, long_range_box);
          ready.selected =
              &session_.prepare_graph(ready.inputs, ready.exchange.inputs());
        };
        if (program.bounded) {
          const RankedGraph ranked{program, session_.pair_keep_table};
          auto graph = ranked.assemble(
              topology_.index, topology_.images, positions,
              type_tensor(frame.types, count, device), count, nloc);
          graph.owner_index = topology_.owners;
          bind(graph);
        } else if (ready.compact) {
          const CanonicalInputs inputs{
              *ready.compact,
              condition,
              ready.world,
              ready.exchange.halo(),
              {},
              node_coord,
              program.long_range ? cell_tensor(long_range_box) : at::Tensor()};
          ready.inputs = inputs.pack(session_);
        } else {
          const HostGraph model{program, session_.pair_keep_host,
                                ready.separate || program.source_csr};
          bind(model.assemble(topology_.host, frame.coord, frame.types,
                              topology_.nodes, topology_.local));
        }
      });
  if (domain.empty()) {
    if (domain.selected) {
      domain.evaluate(session_, output.atomic.virial);
      // No host output copy follows the collective on an empty domain.
      if (device.is_cuda()) {
        current_accelerator_stream(device.index()).synchronize();
      }
    }
    return FrameOutputs::zero(input.atype.size(), output);
  }
  domain.copy(domain.evaluate(session_, output.atomic.virial), output);
}

template <typename T>
void PotentialModel::compute_frame(FrameResults<T> output,
                                   const FrameInputs<T>& input) {
  const auto& [coord, atype, box, fparam, aparam, charge_spin, spin] = input;
  const auto& program = session_.program;
  const auto long_range_box = prepare_frame_domain(box, atype);
  const auto& device = session_.device;
  // A purely molecular model reads positions directly, without a search.
  const double cutoff =
      program.molecular && program.selection_limit < 0 ? 0.0 : program.rcut;
  StandaloneFrame frame(coord, atype, box, program.ntypes, cutoff,
                        program.bounded);
  const int nloc = frame.owned;
  const auto dtype = program.coord_dtype();
  std::vector<T> local_aparam;
  const auto& params =
      frame.local_field("aparam", aparam, session_.daparam, local_aparam);
  if (!nloc) {
    return FrameOutputs::zero(atype.size(), output);
  }
  const auto fparam_tensor = make_fparam_tensor(
      fparam, session_.default_fparam, session_.dfparam, device, dtype);
  const auto aparam_tensor =
      make_aparam_tensor(params, nloc, nloc, session_.daparam, device, dtype);
  const auto condition = session_.condition_tensor(charge_spin);
  const auto positions = program.bounded || program.long_range
                             ? cartesian_tensor(frame.coord, device)
                             : at::Tensor();
  const auto node_coord =
      program.long_range ? positions.narrow(0, 0, nloc) : at::Tensor();
  const auto evaluate = [&](const auto& graph) {
    auto inputs =
        model_graph_inputs(graph, {{}, fparam_tensor, aparam_tensor, condition},
                           node_coord, long_range_box);
    return session_.run_prepared(session_.prepare_graph(inputs), inputs);
  };
  EnergyOutputs values;
  if (program.bounded) {
    const RankedGraph ranked{program, session_.pair_keep_table};
    values = evaluate(frame.ranked_graph(ranked, positions, device));
  } else {
    const HostGraph model{program, session_.pair_keep_host,
                          program.needs_source_csr(output.atomic.virial)};
    if (program.canonical) {
      const auto compact = frame.graph<CanonicalGraphTensorPack>(model, device);
      const CanonicalInputs inputs{
          compact,
          condition,
          nullptr,
          nullptr,
          {},
          node_coord,
          program.long_range ? cell_tensor(long_range_box) : at::Tensor()};
      values = inputs.evaluate(session_, host_tally(output.atomic.virial));
    } else {
      values = evaluate(frame.graph(model, device));
    }
  }

  const FrameOutputs outputs{values, nloc, nloc};
  outputs.copy({frame.mapping, atype.size()}, output);
}

template <typename T>
void PotentialModel::compute_batch(FrameResults<T> output,
                                   const FrameInputs<T>& input,
                                   std::optional<int> mixed_frames) {
  session_.run_synchronous([&] {
    // A mixed batch supplies one type row for each coordinate row.
    if (mixed_frames) {
      if (*mixed_frames <= 0 || input.atype.empty() ||
          input.atype.size() % static_cast<std::size_t>(*mixed_frames)) {
        throw deepmd_exception(
            "Mixed-type inference requires nframes >= 1, natoms >= 1, and "
            "atype.size() == nframes * natoms.");
      }
      if (input.coord.size() != input.atype.size() * 3) {
        throw deepmd_exception("coord size must equal nframes * natoms * 3.");
      }
    }
    const int frames = mixed_frames
                           ? *mixed_frames
                           : frame_count(input.coord, input.atype.size());
    check_inputs(input, output, frames);
    compute_frames(*this, frames, input, output,
                   [&](auto out, const auto& in) { compute_frame(out, in); });
  });
}

void PotentialModel::computew(std::vector<double>& ener,
                              std::vector<double>& force,
                              std::vector<double>& virial,
                              AtomicOutputs<double> atomic,
                              const std::vector<double>& coord,
                              const std::vector<int>& atype,
                              const std::vector<double>& box,
                              const std::vector<double>& fparam,
                              const std::vector<double>& aparam,
                              const std::vector<double>& charge_spin) {
  compute_batch<double>({ener, force, virial, atomic},
                        {coord, atype, box, fparam, aparam, charge_spin, {}});
}
void PotentialModel::computew(std::vector<double>& ener,
                              std::vector<float>& force,
                              std::vector<float>& virial,
                              AtomicOutputs<float> atomic,
                              const std::vector<float>& coord,
                              const std::vector<int>& atype,
                              const std::vector<float>& box,
                              const std::vector<float>& fparam,
                              const std::vector<float>& aparam,
                              const std::vector<double>& charge_spin) {
  compute_batch<float>({ener, force, virial, atomic},
                       {coord, atype, box, fparam, aparam, charge_spin, {}});
}
void PotentialModel::computew(std::vector<double>& ener,
                              std::vector<double>& force,
                              std::vector<double>& virial,
                              AtomicOutputs<double> atomic,
                              const std::vector<double>& coord,
                              const std::vector<int>& atype,
                              const std::vector<double>& box,
                              const int nghost,
                              const InputNlist& inlist,
                              const int& ago,
                              const std::vector<double>& fparam,
                              const std::vector<double>& aparam,
                              const std::vector<double>& charge_spin) {
  session_.run_synchronous([&] {
    compute_external<double>(
        {ener, force, virial, atomic},
        {coord, atype, box, fparam, aparam, charge_spin, {}}, nghost, inlist,
        ago);
  });
}
void PotentialModel::computew(std::vector<double>& ener,
                              std::vector<float>& force,
                              std::vector<float>& virial,
                              AtomicOutputs<float> atomic,
                              const std::vector<float>& coord,
                              const std::vector<int>& atype,
                              const std::vector<float>& box,
                              const int nghost,
                              const InputNlist& inlist,
                              const int& ago,
                              const std::vector<float>& fparam,
                              const std::vector<float>& aparam,
                              const std::vector<double>& charge_spin) {
  session_.run_synchronous([&] {
    compute_external<float>(
        {ener, force, virial, atomic},
        {coord, atype, box, fparam, aparam, charge_spin, {}}, nghost, inlist,
        ago);
  });
}
void PotentialModel::computew_mixed_type(
    std::vector<double>& ener,
    std::vector<double>& force,
    std::vector<double>& virial,
    AtomicOutputs<double> atomic,
    const int& nframes,
    const std::vector<double>& coord,
    const std::vector<int>& atype,
    const std::vector<double>& box,
    const std::vector<double>& fparam,
    const std::vector<double>& aparam,
    const std::vector<double>& charge_spin) {
  compute_batch<double>({ener, force, virial, atomic},
                        {coord, atype, box, fparam, aparam, charge_spin, {}},
                        nframes);
}
void PotentialModel::computew_mixed_type(
    std::vector<double>& ener,
    std::vector<float>& force,
    std::vector<float>& virial,
    AtomicOutputs<float> atomic,
    const int& nframes,
    const std::vector<float>& coord,
    const std::vector<int>& atype,
    const std::vector<float>& box,
    const std::vector<float>& fparam,
    const std::vector<float>& aparam,
    const std::vector<double>& charge_spin) {
  compute_batch<float>({ener, force, virial, atomic},
                       {coord, atype, box, fparam, aparam, charge_spin, {}},
                       nframes);
}

template <typename EDGE_TYPE>
void PotentialModel::compute_edges_gpu_impl(double* d_atom_energy,
                                            double* d_force,
                                            double* d_atom_virial,
                                            const double* d_coord,
                                            const int* d_atype,
                                            const int* d_edge_index,
                                            const EDGE_TYPE* d_edge_vec,
                                            const int nloc,
                                            const int nedge,
                                            const std::vector<double>& fparam,
                                            const std::vector<double>& aparam,
                                            const int nall_nodes,
                                            const InputNlist* comm_nlist) {
  const auto& program = session_.program;
  constexpr bool edge_fp32 = std::is_same_v<EDGE_TYPE, float>;
  // ``nall_nodes`` is the graph node count: ``nloc`` folds ghosts onto local
  // owners (single domain, minimum image); ``nall_nodes > nloc`` keeps the
  // extended (local + ghost) node set so a domain-decomposed run operates on
  // per-extended forces. The caller returns ghost force and atomic virial
  // contributions once. Message passing additionally exchanges intermediate
  // features and their adjoints through the program bound to comm_nlist.
  const int nnode = (nall_nodes > 0) ? nall_nodes : nloc;
  const bool extended = nnode != nloc;
  const bool exchange = session_.device_exchange(comm_nlist, extended);
  if (exchange && !comm_nlist) {
    throw deepmd_exception(
        "Feature exchange for extended device nodes requires comm_nlist.");
  }
  const auto validate = [&] {
    if (program.canonical) {
      throw deepmd_exception(
          "compute_edges_gpu cannot serve a compact canonical artifact; use "
          "compute_canonical_graph_gpu.");
    }
    if (program.bounded) {
      throw deepmd_exception(
          "compute_edges_gpu requires a complete neighbor graph. Use a host "
          "neighbor list for a model with bounded neighborhoods.");
    }
    if (edge_fp32 != program.edge_fp32) {
      throw deepmd::deepmd_exception(
          "compute_edges_gpu: edge-vector pointer precision does not match the "
          "graph_edge_dtype recorded by the .pt2 artifact.");
    }
    if (nloc < 0 || nedge < 0 || nall_nodes < 0 ||
        (nall_nodes > 0 && nall_nodes < nloc)) {
      throw deepmd::deepmd_exception(
          "compute_edges_gpu received nloc=" + std::to_string(nloc) +
          ", nall_nodes=" + std::to_string(nall_nodes) +
          ", nedge=" + std::to_string(nedge) +
          ". Expected nloc >= 0, nedge >= 0, and nall_nodes == 0 or "
          "nall_nodes >= nloc.");
    }
    if (!nnode && nedge > 0) {
      throw deepmd::deepmd_exception(
          "compute_edges_gpu received nedge=" + std::to_string(nedge) +
          " with zero nodes.");
    }
    if (program.long_range && (extended || comm_nlist != nullptr)) {
      throw deepmd::deepmd_exception(
          "Long-range device-edge inference requires a complete non-periodic "
          "system on one rank with nall_nodes == nloc and no comm_nlist. "
          "For periodic systems, provide a host neighbor list and cell. "
          "For multiple ranks, use a compact canonical archive.");
    }
    // A frame can have no nodes or only ghost nodes. Its frame parameters
    // still apply, while only owned rows supply atomic parameters.
    session_.check_fparam(fparam.size());
    check_frame_size("aparam", aparam.size(),
                     static_cast<std::size_t>(nloc) * session_.daparam);
    const auto require = [](const void* pointer, const char* name) {
      if (!pointer) {
        throw deepmd::deepmd_exception(
            std::string("compute_edges_gpu requires ") + name + ".");
      }
    };
    if (nnode > 0) {
      require(d_atype, "d_atype");
      require(d_force, "d_force");
      if (nloc > 0) {
        require(d_atom_energy, "d_atom_energy");
        if (program.long_range) {
          require(d_coord, "d_coord");
        }
      }
      if (nedge > 0) {
        require(d_edge_index, "d_edge_index");
        require(d_edge_vec, "d_edge_vec");
      }
    }
    if (!session_.device.is_cuda()) {
      throw deepmd::deepmd_exception(
          "compute_edges_gpu requires a CUDA device but the model was "
          "loaded on CPU.");
    }
    check_atomic_virial(d_atom_virial, program.do_atomic_virial);
  };
  session_.run_synchronous([&] {
    const auto& device = session_.device;
    const auto opt_f64 =
        torch::TensorOptions().dtype(torch::kFloat64).device(device);
    const auto opt_edge =
        torch::TensorOptions()
            .dtype(edge_fp32 ? torch::kFloat32 : torch::kFloat64)
            .device(device);
    const auto opt_i32 =
        torch::TensorOptions().dtype(torch::kInt32).device(device);
    const auto opt_i64 =
        torch::TensorOptions().dtype(torch::kInt64).device(device);
    const auto opt_bool =
        torch::TensorOptions().dtype(torch::kBool).device(device);

    // All borrowed inputs and outputs stay live until the calling stream
    // finishes, including when a peer rejects its own domain.
    std::optional<CallerStreamScope> stream_scope;
    at::Tensor energy, force, virial;
    const auto prepare_graph = [&](const GraphConditions& conditions) {
    // === Step 1. Wrap the caller's node and edge buffers ===
#ifndef DEEPMD_TORCH_HAS_CUDA
      check_device_buffers(device,
                           {d_atype, nedge ? d_edge_index : nullptr,
                            nedge ? d_edge_vec : nullptr, d_force,
                            nloc ? d_atom_energy : nullptr, d_atom_virial,
                            program.long_range ? d_coord : nullptr});
#endif
      const auto coord_t = program.long_range
                               ? torch::from_blob(const_cast<double*>(d_coord),
                                                  {nloc, 3}, opt_f64)
                               : at::Tensor();
      const auto atype_t =
          torch::from_blob(const_cast<int*>(d_atype), {nnode}, opt_i32)
              .to(torch::kInt64);
      at::Tensor edge_index_real =
          nedge > 0 ? torch::from_blob(const_cast<int*>(d_edge_index),
                                       {2, nedge}, opt_i32)
                          .to(torch::kInt64)
                    : torch::empty({2, 0}, opt_i64);
      at::Tensor edge_vec_real =
          nedge > 0 ? torch::from_blob(const_cast<EDGE_TYPE*>(d_edge_vec),
                                       {nedge, 3}, opt_edge)
                    : torch::empty({0, 3}, opt_edge);

      // === Step 2. Append two masked dummy edges (exported-graph contract) ===
      at::Tensor edge_index =
          torch::cat({edge_index_real, torch::zeros({2, 2}, opt_i64)}, 1);
      at::Tensor edge_vec =
          torch::cat({edge_vec_real, torch::zeros({2, 3}, opt_edge)}, 0);
      at::Tensor edge_mask = torch::cat(
          {torch::ones({nedge}, opt_bool), torch::zeros({2}, opt_bool)});

      // === Step 3. Build the two CSR views ===
      GraphTensorPack graph_pack;
      graph_pack.atype = atype_t;
      graph_pack.n_node = torch::full({1}, nnode, opt_i64);
      graph_pack.n_local = torch::full({1}, nloc, opt_i64);
      graph_pack.edge_index = edge_index;
      graph_pack.edge_vec = edge_vec;
      graph_pack.edge_mask =
          apply_pair_mask(edge_index, edge_mask, graph_pack.atype,
                          session_.pair_keep_table, program.ntypes);
#ifdef DEEPMD_TORCH_HAS_CUDA
      if (!session_.pair_keep_table.defined()) {
        std::tie(graph_pack.destination_order, graph_pack.destination_row_ptr,
                 graph_pack.source_order, graph_pack.source_row_ptr) =
            build_graph_csr(edge_index, nnode, nedge);
      } else
#endif
      {
        sort_edges_and_build_csr(graph_pack, nnode);
      }
      if (nloc) {
        energy = torch::from_blob(d_atom_energy, {nloc}, opt_f64);
      }
      force = torch::from_blob(d_force, {nnode, 3}, opt_f64);
      if (d_atom_virial) {
        virial = torch::from_blob(d_atom_virial, {nnode, 9}, opt_f64);
      }
      return model_graph_inputs(graph_pack, conditions, coord_t, {});
    };

    // All participating ranks validate the graph, condition rows and border
    // plan before any of them can enter the model's feature exchange.
    HostExchange comm;
    std::vector<at::Tensor> inputs;
    Program* selected = nullptr;
    prepare_domain(exchange ? comm_nlist->world : nullptr, [&] {
      validate();
      session_.check_condition({}, 1);
      if (exchange) {
        session_.check_exchange(*comm_nlist);
        comm.prepare(*comm_nlist, nloc, nnode - nloc);
      }
      if (nnode) {
        stream_scope.emplace(nullptr, device.index());
        inputs = prepare_graph(
            {{},
             make_fparam_tensor(fparam, session_.default_fparam,
                                session_.dfparam, device),
             make_aparam_tensor(aparam, nloc, nnode, session_.daparam, device),
             session_.condition_tensor({})});
        selected = &session_.prepare_graph(inputs, comm.inputs());
      }
      return DomainCheck{!nnode};
    });
    comm.packets.check("device border exchange");
    if (!nnode) {
      return;
    }

    const auto out = session_.run_prepared(*selected, inputs);
    if (nloc) {
      energy.copy_(out.atom_energy.reshape({nnode}).slice(0, 0, nloc));
    }
    force.copy_(out.force.reshape({nnode, 3}));
    if (d_atom_virial) {
      virial.copy_(out.atom_virial.reshape({nnode, 9}));
    }
    stream_scope->synchronize();
  });
}

void PotentialModel::compute_edges_gpu(double* d_atom_energy,
                                       double* d_force,
                                       double* d_atom_virial,
                                       const double* d_coord,
                                       const int* d_atype,
                                       const int* d_edge_index,
                                       const double* d_edge_vec,
                                       const int nloc,
                                       const int nedge) {
  compute_edges_gpu_impl(d_atom_energy, d_force, d_atom_virial, d_coord,
                         d_atype, d_edge_index, d_edge_vec, nloc, nedge,
                         /*fparam=*/{}, /*aparam=*/{}, /*nall_nodes=*/0,
                         /*comm_nlist=*/nullptr);
}

void PotentialModel::compute_edges_gpu(double* d_atom_energy,
                                       double* d_force,
                                       double* d_atom_virial,
                                       const double* d_coord,
                                       const int* d_atype,
                                       const int* d_edge_index,
                                       const double* d_edge_vec,
                                       const int nloc,
                                       const int nedge,
                                       const std::vector<double>& fparam,
                                       const std::vector<double>& aparam,
                                       const int nall_nodes,
                                       const InputNlist* comm_nlist) {
  compute_edges_gpu_impl(d_atom_energy, d_force, d_atom_virial, d_coord,
                         d_atype, d_edge_index, d_edge_vec, nloc, nedge, fparam,
                         aparam, nall_nodes, comm_nlist);
}

void PotentialModel::compute_edges_gpu(double* d_atom_energy,
                                       double* d_force,
                                       double* d_atom_virial,
                                       const double* d_coord,
                                       const int* d_atype,
                                       const int* d_edge_index,
                                       const float* d_edge_vec,
                                       const int nloc,
                                       const int nedge,
                                       const std::vector<double>& fparam,
                                       const std::vector<double>& aparam,
                                       const int nall_nodes,
                                       const InputNlist* comm_nlist) {
  compute_edges_gpu_impl(d_atom_energy, d_force, d_atom_virial, d_coord,
                         d_atype, d_edge_index, d_edge_vec, nloc, nedge, fparam,
                         aparam, nall_nodes, comm_nlist);
}

void PotentialModel::compute_canonical_graph_gpu(
    double* d_atom_energy,
    double* d_force,
    double* d_virial,
    double* d_atom_virial,
    const std::int64_t* d_atype,
    const void* d_source,
    DP_CanonicalIndexWidth index_width,
    const float* d_edge_vec,
    const std::int64_t* d_destination_row_ptr,
    const std::int64_t* d_source_row_ptr,
    const std::int64_t* d_source_order,
    const double* d_coord,
    void* world,
    const DP_HaloExchange* halo,
    const double* box,
    const std::int64_t nloc,
    const std::int64_t nall_nodes,
    const std::int64_t edge_storage,
    void* stream,
    const DP_CanonicalStep* step) {
  const CanonicalRequest call{
      {d_atype, d_source, index_width, d_edge_vec, d_destination_row_ptr,
       d_source_row_ptr, d_source_order, nloc, nall_nodes, edge_storage},
      {d_atom_energy, d_force, d_virial, d_atom_virial},
      {world, halo, stream, step},
      d_coord,
      box};
  translate_error([&] { session_.submit_canonical(call); });
}

bool PotentialModel::uses_fp32_edge_vectors() const {
  return supports_device_edge_inference() && session_.program.edge_fp32;
}

bool PotentialModel::supports_device_edge_inference() const {
  return session_.device.is_cuda() && !session_.program.bounded;
}

bool PotentialModel::has_long_range() const {
  return session_.program.long_range;
}

}  // namespace deepmd::runtime
