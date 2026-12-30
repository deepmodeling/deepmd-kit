// SPDX-License-Identifier: LGPL-3.0-or-later
#include "PotentialModel.h"

#include <ATen/core/dispatch/Dispatcher.h>
#include <c10/core/DeviceGuard.h>
#include <torch/csrc/inductor/aoti_package/model_package_loader.h>

#include <algorithm>
#include <cstdint>
#include <map>
#include <tuple>
#include <type_traits>
#include <utility>

#include "canonical.h"
#include "common.h"
#include "device.h"
#include "errors.h"
#include "graph_tensors.h"
#include "host.h"
#include "local_node_extent.h"
#include "neighbor_list.h"
#include "ranked.h"

namespace deepmd::runtime {

PotentialModel::PotentialModel(ModelPackage& package)
    : program_(package.program), device_(package.device()) {
  const auto& metadata = package.metadata;
  if (program_.spin_scheme != SpinScheme::None) {
    throw deepmd::deepmd_exception("Spin models require DeepSpin.");
  }
  // A model with a long-range module reads the all-pairs topology of the
  // frame after its other inputs, and, when the module serves periodic
  // systems, the mesh of the cell, sized by the spacing of the metadata.
  if (program_.long_range) {
    const auto topologies =
        metadata.at("topologies").get<std::vector<std::string>>();
    for (const auto& name : topologies) {
      if (name == "pme_mesh") {
        long_range_periodic_ = true;
      } else if (name != "all_pairs") {
        throw deepmd::deepmd_exception("unknown topology '" + name +
                                       "' in the .pt2 metadata; expected "
                                       "'all_pairs' or 'pme_mesh'.");
      }
    }
    if (long_range_periodic_) {
      mesh_spacing_ = metadata.at("topology_params")
                          .at("pme_mesh")
                          .at("spacing")
                          .get<double>();
    }
  }
  package.load(*this, /*single_threaded=*/true);
  package.load_comm(*this);
  package.load_graph(*this);
}

PotentialModel::~PotentialModel() = default;

bool PotentialModel::requires_global_natoms() const {
  const std::lock_guard<std::recursive_mutex> evaluation(evaluation_mutex_);
  return global_count_ && global_count_->required(default_chg_spin_);
}

void PotentialModel::set_global_natoms(std::int64_t count) {
  const std::lock_guard<std::recursive_mutex> evaluation(evaluation_mutex_);
  if (global_count_) {
    translate_error([&] { global_count_->set(count); });
  }
}

void PotentialModel::set_charge_spin(const std::vector<double>& charge_spin) {
  translate_error([&] { ModelPackage::set_condition(*this, charge_spin); });
}

template <typename Graph>
std::vector<torch::Tensor> PotentialModel::run_model_graph(
    const Graph& graph,
    const torch::Tensor& fparam,
    const torch::Tensor& aparam,
    const torch::Tensor& charge_spin,
    const torch::Tensor& coord,
    const std::vector<double>& box,
    const std::vector<at::Tensor>& comm) {
  check_graph_aparam_flat(aparam, daparam, "run_model_graph");
  auto inputs = graph_inputs(graph, {}, fparam, aparam, charge_spin);
  if (program_.long_range) {
    // A periodic frame holds no pair; the mesh describes its interactions.
    const auto vec_dtype =
        program_.edge_fp32 ? torch::kFloat32 : torch::kFloat64;
    const auto pairs =
        box.empty()
            ? buildAllPairsTopology(coord, graph.atype, pair_exclude_table_,
                                    program_.ntypes, vec_dtype)
            : buildGuardPairTopology(coord.device(), vec_dtype);
    inputs.insert(inputs.end(), pairs.begin(), pairs.end());
    if (long_range_periodic_) {
      const auto mesh = buildMeshTopology(coord, box, mesh_spacing_, vec_dtype);
      inputs.insert(inputs.end(), mesh.begin(), mesh.end());
    }
  }
  inputs.insert(inputs.end(), comm.begin(), comm.end());
  if (global_count_) {
    global_count_->append(inputs, graph.n_local);
  }
  const std::lock_guard<std::recursive_mutex> evaluation(evaluation_mutex_);
  return (comm.empty() ? loader : with_comm_loader)->run(inputs);
}

void PotentialModel::check_frame_domain(const std::vector<double>& box,
                                        const std::vector<int>& types,
                                        int ghosts,
                                        int ranks) const {
  if (program_.molecular) {
    if (!box.empty() || ghosts || ranks > 1) {
      throw deepmd_exception(
          "Molecular inference requires a complete non-periodic frame on one "
          "rank, without ghost atoms.");
    }
    const auto atoms = std::count_if(types.begin(), types.end(),
                                     [](int type) { return type >= 0; });
    if (atoms < program_.min_frame_size) {
      throw deepmd_exception("Molecular inference requires at least " +
                             std::to_string(program_.min_frame_size) +
                             " atoms, got " + std::to_string(atoms) + ".");
    }
    if (program_.max_frame_size && atoms > *program_.max_frame_size) {
      throw deepmd_exception("Molecular inference accepts at most " +
                             std::to_string(*program_.max_frame_size) +
                             " atoms, got " + std::to_string(atoms) + ".");
    }
  }
  if (!program_.long_range) {
    return;
  }
  check_long_range_box(box);
  // On a single rank, ghosts are periodic images. Across domains only
  // the compact program gathers the owned atoms of the complete frame.
  if (box.empty() && ranks <= 1 && ghosts > 0) {
    throw deepmd_exception(
        "a model with a long-range module evaluates a complete non-periodic "
        "system without a box, but this single-rank call carries " +
        std::to_string(ghosts) +
        " ghost atoms, the periodic images of a periodic cell; pass the cell "
        "of a periodic system to a model whose module serves one.");
  }
  if (ranks > 1 && !program_.canonical) {
    throw deepmd_exception(
        "a model with a long-range module evaluates a system decomposed over " +
        std::to_string(ranks) +
        " MPI ranks only through the compact canonical lower. Run this "
        "archive on a single rank.");
  }
}

void PotentialModel::check_long_range_box(
    const std::vector<double>& box) const {
  if (!box.empty() && box.size() != 9) {
    throw deepmd::deepmd_exception(
        "a model with a long-range module evaluates one frame with a cell of "
        "nine values, or without one, but got " +
        std::to_string(box.size()) + " values.");
  }
  if (!box.empty() && !long_range_periodic_) {
    throw deepmd::deepmd_exception(
        "the long-range module of this model serves complete non-periodic "
        "systems only; pass no cell (in LAMMPS, a non-periodic boundary f, s "
        "or m in every dimension), or train the module with periodic: true.");
  }
  if (!box.empty()) {
    checked_cell_volume(box);
  }
}

template <typename VALUETYPE, typename ENERGYVTYPE>
void PotentialModel::compute(ENERGYVTYPE& ener,
                             std::vector<VALUETYPE>& force,
                             std::vector<VALUETYPE>& virial,
                             std::vector<VALUETYPE>& atom_energy,
                             std::vector<VALUETYPE>& atom_virial,
                             const std::vector<VALUETYPE>& coord,
                             const std::vector<int>& atype,
                             const std::vector<VALUETYPE>& box,
                             const int nghost,
                             const InputNlist& lmp_list,
                             const int& ago,
                             const std::vector<VALUETYPE>& fparam,
                             const std::vector<VALUETYPE>& aparam,
                             const std::vector<double>& charge_spin,
                             const bool atomic) {
  check_atomic_virial(atomic, program_.do_atomic_virial);
  check_call_charge_spin(charge_spin, 1, settable_chgspin,
                         program_.dim_chg_spin > 0, default_chg_spin_,
                         chg_spin_table_ranges_);
  const auto& device = device_;
  check_frame_box(box.size());
  const bool multi_rank = lmp_list.nprocs > 1;
  const bool bounded = program_.bounded;
  const bool exchange =
      use_communication(lmp_list, program_, with_comm_loader != nullptr);
  if (canonical_graph_requires_halo() && multi_rank &&
      lmp_list.world == nullptr) {
    throw deepmd::deepmd_exception(
        "a model with further message-passing blocks exchanges the features "
        "of ghost atoms between the ranks of a decomposed system through "
        "their communicator, but the neighbor list carries none "
        "(InputNlist::world).");
  }
  if (program_.long_range && multi_rank && lmp_list.world == nullptr) {
    throw deepmd::deepmd_exception(
        "a model with a long-range module evaluates a system decomposed over "
        "several MPI ranks through their communicator, but the neighbor list "
        "carries none (InputNlist::world).");
  }
  const void* const world = multi_rank ? lmp_list.world : nullptr;
  const bool collective =
      exchange ||
      (multi_rank && (canonical_graph_requires_halo() || program_.long_range));
  ExternalFrame<VALUETYPE> frame(coord, atype, aparam, nghost, program_.ntypes,
                                 daparam, collective);
  const int nloc = frame.owned;
  // A ranked graph keeps image rows for the host's reverse communication.
  // Messages on a single domain read owner features at those images.
  const bool fold = !bounded && !multi_rank;
  const std::vector<double> long_range_box(box.begin(), box.end());
  check_frame_domain(long_range_box, frame.types, frame.ghosts,
                     lmp_list.nprocs);
  Communication comm;
  if (exchange) {
    comm.prepare(lmp_list, nloc, frame.ghosts, &frame.selected);
    // The node count is invariant until the next synchronized rebuild.
    if (!bounded && (ago == 0 || !graph_comm_preflight_done_)) {
      graph_comm_preflight_done_ = false;
      comm.check_graph_size(frame.total, frame.finite);
      graph_comm_preflight_done_ = true;
    }
  }
  if (!frame.total && !exchange) {
    check_fparam_size(fparam, default_fparam_, dfparam);
    // Long-range collectives include empty domains.
    if (program_.long_range && multi_rank) {
      CanonicalInputs::join(*this, world, long_range_box, host_tally(atomic));
    }
    return FrameOutputs::zero(atype.size(), ener, force, virial, atom_energy,
                              atom_virial, atomic);
  }

  // Only the candidate indices and ownership survive between rebuilds.
  // Distances, exclusions and neighbor ranks depend on the current frame.
  const bool device_compact = program_.canonical && device_.is_cuda();
  const RankedGraph ranked{program_, pair_exclude_table_};
  if (ago == 0) {
    const auto layout = fold ? SourceRows::Folded : SourceRows::Extended;
    auto topology = frame.skin(lmp_list, nghost, layout, program_.reciprocal);
    if (bounded) {
      std::tie(edge_index_tensor, edge_index_ext_tensor) =
          ranked.upload(std::move(topology), device);
      if (program_.reads_owner && !exchange) {
        owner_tensor_ = frame.owner_index(lmp_list, device);
      }
    } else if (device_compact) {
      std::tie(edge_index_tensor, edge_index_ext_tensor) =
          uploadSkinTopology(topology, device);
    } else {
      skin_topology_ = std::move(topology);
    }
  }

  const auto dtype = program_.coord_dtype();
  const auto fparam_tensor =
      make_fparam_tensor(fparam, default_fparam_, dfparam, device, dtype);
  const auto aparam_tensor =
      make_aparam_tensor(frame.aparam, nloc, daparam, device, dtype);
  const auto condition = make_chg_spin_tensor(
      charge_spin.empty() ? default_chg_spin_ : charge_spin,
      program_.dim_chg_spin, device, dtype);
  const int count = fold ? nloc : frame.total;
  const auto positions = bounded || device_compact || program_.long_range
                             ? cartesian_tensor(frame.coord, device)
                             : at::Tensor();
  const auto node_coord =
      program_.long_range ? positions.narrow(0, 0, count) : at::Tensor();
  const auto evaluate = [&](const auto& graph) {
    return run_model_graph(
        graph, fparam_tensor,
        extend_graph_aparam(aparam_tensor, count, nloc, daparam), condition,
        node_coord, long_range_box, comm.tensors);
  };
  std::vector<at::Tensor> values;
  if (bounded) {
    auto graph =
        ranked.assemble(edge_index_tensor, edge_index_ext_tensor, positions,
                        type_tensor(frame.types, count, device), count, nloc);
    if (program_.reads_owner && !exchange) {
      graph.owner_index = owner_tensor_;
    }
    values = evaluate(graph);
  } else {
    const auto options = torch::dtype(torch::kInt64).device(device);
    const auto nodes = torch::full({1}, count, options);
    const auto owned = multi_rank ? torch::full({1}, nloc, options) : nodes;
    const HostGraph model{
        pair_exclude_host_, program_.ntypes, program_.rcut, program_.edge_fp32,
        program_.source_csr || program_.canonical || exchange};
    const auto assemble_host = [&]() {
      return model.assemble(skin_topology_, frame.coord, frame.types, nodes,
                            owned);
    };
    if (program_.canonical) {
      const auto compact =
          device_compact
              ? assembleCanonicalGraph(
                    edge_index_tensor, edge_index_ext_tensor, positions,
                    type_tensor(frame.types, count, device), nodes, owned,
                    pair_exclude_table_, program_.ntypes, program_.rcut,
                    atomic || program_.source_csr)
              : compactCanonicalGraph(assemble_host());
      std::optional<HaloTensors> halo;
      if (canonical_graph_requires_halo() && multi_rank) {
        halo = halo_tensors(lmp_list, frame.selected, nloc, device);
      }
      const CanonicalInputs inputs{
          compact,
          condition,
          world,
          halo ? &*halo : nullptr,
          {},
          node_coord,
          program_.long_range ? cell_tensor(long_range_box) : at::Tensor()};
      values = inputs.evaluate(*this, host_tally(atomic));
    } else {
      values = evaluate(assemble_host());
    }
  }

  std::map<std::string, torch::Tensor> output_map;
  extract_outputs(output_map, output_keys, values);
  const FrameOutputs outputs{output_map, nloc, multi_rank && !bounded};
  outputs.copy({frame.original, atype.size()}, ener, force, virial, atom_energy,
               atom_virial, atomic);
}

template void PotentialModel::compute<double, std::vector<ENERGYTYPE>>(
    std::vector<ENERGYTYPE>& ener,
    std::vector<double>& force,
    std::vector<double>& virial,
    std::vector<double>& atom_energy,
    std::vector<double>& atom_virial,
    const std::vector<double>& coord,
    const std::vector<int>& atype,
    const std::vector<double>& box,
    const int nghost,
    const InputNlist& lmp_list,
    const int& ago,
    const std::vector<double>& fparam,
    const std::vector<double>& aparam,
    const std::vector<double>& charge_spin,
    const bool atomic);
template void PotentialModel::compute<float, std::vector<ENERGYTYPE>>(
    std::vector<ENERGYTYPE>& ener,
    std::vector<float>& force,
    std::vector<float>& virial,
    std::vector<float>& atom_energy,
    std::vector<float>& atom_virial,
    const std::vector<float>& coord,
    const std::vector<int>& atype,
    const std::vector<float>& box,
    const int nghost,
    const InputNlist& lmp_list,
    const int& ago,
    const std::vector<float>& fparam,
    const std::vector<float>& aparam,
    const std::vector<double>& charge_spin,
    const bool atomic);

template <typename VALUETYPE, typename ENERGYVTYPE>
void PotentialModel::compute(ENERGYVTYPE& ener,
                             std::vector<VALUETYPE>& force,
                             std::vector<VALUETYPE>& virial,
                             std::vector<VALUETYPE>& atom_energy,
                             std::vector<VALUETYPE>& atom_virial,
                             const std::vector<VALUETYPE>& coord,
                             const std::vector<int>& atype,
                             const std::vector<VALUETYPE>& box,
                             const std::vector<VALUETYPE>& fparam,
                             const std::vector<VALUETYPE>& aparam,
                             const std::vector<double>& charge_spin,
                             const bool atomic) {
  check_atomic_virial(atomic, program_.do_atomic_virial);
  const int nframes = frame_count(coord, atype.size());
  if (nframes > 1) {
    // Multi-frame: loop over frames and concatenate
    compute_nframes(ener, force, virial, atom_energy, atom_virial, nframes,
                    coord, atype, box, fparam, aparam, charge_spin, atomic);
    return;
  }
  // A single-frame call names at most one charge state, and only one this
  // model can serve.
  check_call_charge_spin(charge_spin, /*nframes=*/1, settable_chgspin,
                         program_.dim_chg_spin > 0, default_chg_spin_,
                         chg_spin_table_ranges_);
  const std::vector<double> long_range_box(box.begin(), box.end());
  check_frame_domain(long_range_box, atype);
  const auto& device = device_;
  // A purely molecular model reads positions directly, without a search.
  const double cutoff =
      program_.molecular && program_.selection_limit < 0 ? 0.0 : program_.rcut;
  StandaloneFrame frame(coord, atype, box, program_.ntypes, cutoff,
                        program_.bounded);
  const int nloc = frame.owned;
  const auto dtype = program_.coord_dtype();
  const auto fparam_tensor =
      make_fparam_tensor(fparam, default_fparam_, dfparam, device, dtype);
  std::vector<VALUETYPE> local_aparam;
  const auto& params =
      frame.local_field("aparam", aparam, daparam, local_aparam);
  if (!nloc) {
    return FrameOutputs::zero(atype.size(), ener, force, virial, atom_energy,
                              atom_virial, atomic);
  }
  const auto aparam_tensor =
      make_aparam_tensor(params, nloc, daparam, device, dtype);
  const auto condition = make_chg_spin_tensor(
      charge_spin.empty() ? default_chg_spin_ : charge_spin,
      program_.dim_chg_spin, device, dtype);
  const auto positions = program_.bounded || program_.long_range
                             ? cartesian_tensor(frame.coord, device)
                             : at::Tensor();
  const auto node_coord =
      program_.long_range ? positions.narrow(0, 0, nloc) : at::Tensor();
  const auto evaluate = [&](const auto& graph) {
    return run_model_graph(
        graph, fparam_tensor,
        extend_graph_aparam(aparam_tensor, nloc, nloc, daparam), condition,
        node_coord, long_range_box);
  };
  std::vector<at::Tensor> values;
  if (program_.bounded) {
    const RankedGraph ranked{program_, pair_exclude_table_};
    values = evaluate(ranked.standalone(frame, positions, device));
  } else {
    const HostGraph model{pair_exclude_host_, program_.ntypes, program_.rcut,
                          program_.edge_fp32,
                          program_.source_csr || program_.canonical};
    const auto pack = frame.graph(model, device);
    if (program_.canonical) {
      const auto compact = compactCanonicalGraph(pack);
      const CanonicalInputs inputs{
          compact,
          condition,
          nullptr,
          nullptr,
          {},
          node_coord,
          program_.long_range ? cell_tensor(long_range_box) : at::Tensor()};
      values = inputs.evaluate(*this, host_tally(atomic));
    } else {
      values = evaluate(pack);
    }
  }

  std::map<std::string, torch::Tensor> output_map;
  extract_outputs(output_map, output_keys, values);
  const FrameOutputs outputs{output_map, nloc};
  outputs.copy({frame.mapping, atype.size()}, ener, force, virial, atom_energy,
               atom_virial, atomic);
}

template <typename VALUETYPE, typename ENERGYVTYPE>
void PotentialModel::compute_nframes(ENERGYVTYPE& ener,
                                     std::vector<VALUETYPE>& force,
                                     std::vector<VALUETYPE>& virial,
                                     std::vector<VALUETYPE>& atom_energy,
                                     std::vector<VALUETYPE>& atom_virial,
                                     const int nframes,
                                     const std::vector<VALUETYPE>& coord,
                                     const std::vector<int>& atype,
                                     const std::vector<VALUETYPE>& box,
                                     const std::vector<VALUETYPE>& fparam,
                                     const std::vector<VALUETYPE>& aparam,
                                     const std::vector<double>& charge_spin,
                                     const bool atomic) {
  check_call_charge_spin(charge_spin, nframes, settable_chgspin,
                         program_.dim_chg_spin > 0, default_chg_spin_,
                         chg_spin_table_ranges_);
  compute_frames(
      *this, nframes, {coord, atype, box, fparam, aparam, charge_spin, {}},
      [&](auto& out, const auto& in) {
        compute(out.energy, out.force, out.virial, out.atom_energy,
                out.atom_virial, in.coord, in.atype, in.box, in.fparam,
                in.aparam, in.charge_spin, atomic);
      },
      ener, force, virial, atom_energy, atom_virial, atomic);
}

template void PotentialModel::compute<double, std::vector<ENERGYTYPE>>(
    std::vector<ENERGYTYPE>& ener,
    std::vector<double>& force,
    std::vector<double>& virial,
    std::vector<double>& atom_energy,
    std::vector<double>& atom_virial,
    const std::vector<double>& coord,
    const std::vector<int>& atype,
    const std::vector<double>& box,
    const std::vector<double>& fparam,
    const std::vector<double>& aparam,
    const std::vector<double>& charge_spin,
    const bool atomic);
template void PotentialModel::compute<float, std::vector<ENERGYTYPE>>(
    std::vector<ENERGYTYPE>& ener,
    std::vector<float>& force,
    std::vector<float>& virial,
    std::vector<float>& atom_energy,
    std::vector<float>& atom_virial,
    const std::vector<float>& coord,
    const std::vector<int>& atype,
    const std::vector<float>& box,
    const std::vector<float>& fparam,
    const std::vector<float>& aparam,
    const std::vector<double>& charge_spin,
    const bool atomic);

template <typename VALUETYPE>
void PotentialModel::compute_mixed_type_impl(
    std::vector<double>& ener,
    std::vector<VALUETYPE>& force,
    std::vector<VALUETYPE>& virial,
    std::vector<VALUETYPE>& atom_energy,
    std::vector<VALUETYPE>& atom_virial,
    const int& nframes,
    const std::vector<VALUETYPE>& coord,
    const std::vector<int>& atype,
    const std::vector<VALUETYPE>& box,
    const std::vector<VALUETYPE>& fparam,
    const std::vector<VALUETYPE>& aparam,
    const std::vector<double>& charge_spin,
    const bool atomic) {
  // Mixed-type: atype has nframes * natoms elements.
  // Loop over frames, each with its own atype slice.
  if (nframes <= 0 || atype.empty() ||
      atype.size() % static_cast<std::size_t>(nframes) != 0) {
    throw deepmd::deepmd_exception(
        "Mixed-type inference requires nframes >= 1, natoms >= 1, and "
        "atype.size() == nframes * natoms.");
  }
  if (coord.size() != atype.size() * 3) {
    throw deepmd_exception("coord size must equal nframes * natoms * 3.");
  }
  compute_nframes(ener, force, virial, atom_energy, atom_virial, nframes, coord,
                  atype, box, fparam, aparam, charge_spin, atomic);
}

void PotentialModel::computew(std::vector<double>& ener,
                              std::vector<double>& force,
                              std::vector<double>& virial,
                              std::vector<double>& atom_energy,
                              std::vector<double>& atom_virial,
                              const std::vector<double>& coord,
                              const std::vector<int>& atype,
                              const std::vector<double>& box,
                              const std::vector<double>& fparam,
                              const std::vector<double>& aparam,
                              const std::vector<double>& charge_spin,
                              const bool atomic) {
  translate_error([&] {
    compute(ener, force, virial, atom_energy, atom_virial, coord, atype, box,
            fparam, aparam, charge_spin, atomic);
  });
}
void PotentialModel::computew(std::vector<double>& ener,
                              std::vector<float>& force,
                              std::vector<float>& virial,
                              std::vector<float>& atom_energy,
                              std::vector<float>& atom_virial,
                              const std::vector<float>& coord,
                              const std::vector<int>& atype,
                              const std::vector<float>& box,
                              const std::vector<float>& fparam,
                              const std::vector<float>& aparam,
                              const std::vector<double>& charge_spin,
                              const bool atomic) {
  translate_error([&] {
    compute(ener, force, virial, atom_energy, atom_virial, coord, atype, box,
            fparam, aparam, charge_spin, atomic);
  });
}
void PotentialModel::computew(std::vector<double>& ener,
                              std::vector<double>& force,
                              std::vector<double>& virial,
                              std::vector<double>& atom_energy,
                              std::vector<double>& atom_virial,
                              const std::vector<double>& coord,
                              const std::vector<int>& atype,
                              const std::vector<double>& box,
                              const int nghost,
                              const InputNlist& inlist,
                              const int& ago,
                              const std::vector<double>& fparam,
                              const std::vector<double>& aparam,
                              const std::vector<double>& charge_spin,
                              const bool atomic) {
  translate_error([&] {
    compute(ener, force, virial, atom_energy, atom_virial, coord, atype, box,
            nghost, inlist, ago, fparam, aparam, charge_spin, atomic);
  });
}
void PotentialModel::computew(std::vector<double>& ener,
                              std::vector<float>& force,
                              std::vector<float>& virial,
                              std::vector<float>& atom_energy,
                              std::vector<float>& atom_virial,
                              const std::vector<float>& coord,
                              const std::vector<int>& atype,
                              const std::vector<float>& box,
                              const int nghost,
                              const InputNlist& inlist,
                              const int& ago,
                              const std::vector<float>& fparam,
                              const std::vector<float>& aparam,
                              const std::vector<double>& charge_spin,
                              const bool atomic) {
  translate_error([&] {
    compute(ener, force, virial, atom_energy, atom_virial, coord, atype, box,
            nghost, inlist, ago, fparam, aparam, charge_spin, atomic);
  });
}
void PotentialModel::computew_mixed_type(std::vector<double>& ener,
                                         std::vector<double>& force,
                                         std::vector<double>& virial,
                                         std::vector<double>& atom_energy,
                                         std::vector<double>& atom_virial,
                                         const int& nframes,
                                         const std::vector<double>& coord,
                                         const std::vector<int>& atype,
                                         const std::vector<double>& box,
                                         const std::vector<double>& fparam,
                                         const std::vector<double>& aparam,
                                         const std::vector<double>& charge_spin,
                                         const bool atomic) {
  translate_error([&] {
    compute_mixed_type_impl(ener, force, virial, atom_energy, atom_virial,
                            nframes, coord, atype, box, fparam, aparam,
                            charge_spin, atomic);
  });
}
void PotentialModel::computew_mixed_type(std::vector<double>& ener,
                                         std::vector<float>& force,
                                         std::vector<float>& virial,
                                         std::vector<float>& atom_energy,
                                         std::vector<float>& atom_virial,
                                         const int& nframes,
                                         const std::vector<float>& coord,
                                         const std::vector<int>& atype,
                                         const std::vector<float>& box,
                                         const std::vector<float>& fparam,
                                         const std::vector<float>& aparam,
                                         const std::vector<double>& charge_spin,
                                         const bool atomic) {
  translate_error([&] {
    compute_mixed_type_impl(ener, force, virial, atom_energy, atom_virial,
                            nframes, coord, atype, box, fparam, aparam,
                            charge_spin, atomic);
  });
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
  if (program_.canonical) {
    throw deepmd::deepmd_exception(
        "compute_edges_gpu cannot serve a compact canonical artifact; use "
        "compute_canonical_graph_gpu.");
  }
  if (!supports_device_edge_inference()) {
    throw deepmd_exception(
        "compute_edges_gpu requires a complete neighbor graph. Use a host "
        "neighbor list for a model with bounded neighborhoods.");
  }
  constexpr bool edge_fp32 = std::is_same_v<EDGE_TYPE, float>;
  if (edge_fp32 != program_.edge_fp32) {
    throw deepmd::deepmd_exception(
        "compute_edges_gpu: edge-vector pointer precision does not match the "
        "graph_edge_dtype recorded by the .pt2 artifact.");
  }
  // ``nall_nodes`` is the graph node count: ``nloc`` folds ghosts onto local
  // owners (single domain, minimum image); ``nall_nodes > nloc`` keeps the
  // extended (local + ghost) node set so a domain-decomposed run operates on
  // per-extended forces. A non-message-passing graph then reverse-communicates
  // ghost forces to their owners (the caller's responsibility); a
  // message-passing model instead exchanges ghost features across ranks inside
  // the forward pass, which requires ``comm_nlist`` and the with-comm artifact.
  const int nnode = (nall_nodes > 0) ? nall_nodes : nloc;
  const bool extended = nnode != nloc;
  // A domain can send features even if its own graph has no ghost nodes.
  const bool multi_rank = comm_nlist && comm_nlist->nprocs > 1;
  const bool needs_exchange =
      program_.has_message_passing && (extended || multi_rank);
  const bool use_with_comm = program_.has_comm_artifact && comm_nlist;
  if (program_.long_range && (extended || comm_nlist != nullptr)) {
    throw deepmd::deepmd_exception(
        "compute_edges_gpu: a model with a long-range module evaluates a "
        "complete non-periodic system on a single rank (nall_nodes == nloc and "
        "no comm_nlist); periodic systems and several ranks require the "
        "compact canonical lower or evaluation from a neighbor list "
        "(pair_style deepmd).");
  }
  if ((needs_exchange && !use_with_comm) ||
      (use_with_comm &&
       (!with_comm_loader || (multi_rank && !comm_nlist->world)))) {
    throw deepmd_exception(
        "Distributed graph inference requires a communication neighbor list "
        "and a loaded with-comm program.");
  }
  if (!device_.is_cuda()) {
    throw deepmd::deepmd_exception(
        "compute_edges_gpu requires a CUDA device but the model was loaded on "
        "CPU.");
  }
  if (!program_.do_atomic_virial) {
    throw deepmd::deepmd_exception(
        "compute_edges_gpu always returns the per-atom virial, but this .pt2 "
        "model was exported without it (do_atomic_virial=False).");
  }
  translate_error([&] {
    const auto& device = device_;
    const c10::DeviceGuard device_guard(device);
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

    Communication comm;
    if (use_with_comm) {
      comm.prepare(*comm_nlist, nloc, nnode - nloc);
      comm.check_graph_size(nnode);
    }
    if (!nnode) {
      return;
    }

    // === Step 1. Wrap the caller's node and edge buffers ===
    const auto coord_t =
        program_.long_range
            ? torch::from_blob(const_cast<double*>(d_coord), {nloc, 3}, opt_f64)
            : at::Tensor();
    const auto atype_t =
        torch::from_blob(const_cast<int*>(d_atype), {nnode}, opt_i32)
            .to(torch::kInt64);
    at::Tensor edge_index_real =
        nedge > 0 ? torch::from_blob(const_cast<int*>(d_edge_index), {2, nedge},
                                     opt_i32)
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

    // === Step 3. Optional model inputs (runtime fparam/aparam or defaults) ===
    // A non-empty runtime ``fparam`` overrides the stored default; an empty one
    // falls back to the ``.pt2`` metadata default. ``aparam`` is per-atom and
    // has no metadata default, so it must contain exactly ``nloc * daparam``
    // values. An empty owned partition therefore carries a valid empty tensor
    // with shape ``(0, daparam)``.
    const auto fparam_tensor =
        make_fparam_tensor(fparam, default_fparam_, dfparam, device);
    const auto aparam_tensor =
        make_aparam_tensor(aparam, nloc, daparam, device);
    const auto charge_spin_tensor =
        make_chg_spin_tensor(default_chg_spin_, program_.dim_chg_spin, device);

    // === Step 4. Build the two CSR views and evaluate the graph ===
    GraphTensorPack graph_pack;
    graph_pack.atype = atype_t;
    graph_pack.n_node = torch::full({1}, nnode, opt_i64);
    graph_pack.n_local = torch::full({1}, nloc, opt_i64);
    graph_pack.edge_index = edge_index;
    graph_pack.edge_vec = edge_vec;
    graph_pack.edge_mask =
        deepmd::applyPairExclusion(edge_index, edge_mask, graph_pack.atype,
                                   pair_exclude_table_, program_.ntypes);
    if (pair_exclude_table_.defined()) {
      canonicalizeGraphPayload(graph_pack, nnode);
    } else {
      // The device-edge API requires a destination-major physical-edge
      // prefix. The Kokkos producer satisfies this contract, so the exported
      // graph's destination-sorted specialization can use identity order.
      using BuildGraphCSR =
          std::tuple<torch::Tensor, torch::Tensor, torch::Tensor,
                     torch::Tensor>(torch::Tensor, c10::SymInt, c10::SymInt);
      static const auto build_graph_csr =
          c10::Dispatcher::singleton()
              .findSchemaOrThrow("deepmd::build_graph_csr", "")
              .typed<BuildGraphCSR>();
      std::tie(graph_pack.destination_order, graph_pack.destination_row_ptr,
               graph_pack.source_order, graph_pack.source_row_ptr) =
          build_graph_csr.call(edge_index, c10::SymInt(nnode),
                               c10::SymInt(nedge));
    }
    std::map<std::string, torch::Tensor> out;
    extract_outputs(
        out, output_keys,
        run_model_graph(
            graph_pack, fparam_tensor,
            extend_graph_aparam(aparam_tensor, nnode, nloc, daparam),
            charge_spin_tensor, coord_t, {}, comm.tensors));
    const auto ae = out.at("atom_energy").reshape({nnode}).slice(0, 0, nloc);
    const auto force_t = out.at("force").reshape({nnode, 3});
    const auto av = out.at("atom_virial").reshape({nnode, 9});

    // === Step 5. Copy outputs into caller GPU buffers (D2D) ===
    // Energy is per local atom (nloc); force and per-atom virial span the node
    // set (nnode == nloc folded, or nall extended).
    if (nloc > 0) {
      torch::from_blob(d_atom_energy, {nloc}, opt_f64).copy_(ae);
    }
    torch::from_blob(d_force, {nnode, 3}, opt_f64).copy_(force_t);
    if (d_atom_virial) {
      torch::from_blob(d_atom_virial, {nnode, 9}, opt_f64).copy_(av);
    }
    synchronize_current_accelerator_stream(device_.index());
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
  const CanonicalRequest call{d_atom_energy,
                              d_force,
                              d_virial,
                              d_atom_virial,
                              d_atype,
                              d_source,
                              index_width,
                              d_edge_vec,
                              d_destination_row_ptr,
                              d_source_row_ptr,
                              d_source_order,
                              world,
                              halo,
                              nloc,
                              nall_nodes,
                              edge_storage,
                              stream,
                              step,
                              d_coord,
                              box};
  translate_error([&] { call.submit(*this); });
}

bool PotentialModel::uses_fp32_edge_vectors() const {
  return supports_device_edge_inference() && program_.edge_fp32;
}

bool PotentialModel::supports_device_edge_inference() const {
  return !program_.bounded;
}

bool PotentialModel::uses_canonical_graph_inference() const {
  return program_.canonical;
}

bool PotentialModel::canonical_graph_requires_source_csr() const {
  return program_.canonical && program_.source_csr;
}

bool PotentialModel::canonical_graph_requires_halo() const {
  return program_.canonical && program_.main_halo;
}

bool PotentialModel::has_long_range() const { return program_.long_range; }

}  // namespace deepmd::runtime
