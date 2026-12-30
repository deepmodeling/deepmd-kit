// SPDX-License-Identifier: LGPL-3.0-or-later
#include "DeepPotPTExpt.h"

#if defined(BUILD_PYTORCH) && BUILD_PT_EXPT
#include <ATen/core/dispatch/Dispatcher.h>
#include <c10/core/DeviceGuard.h>
#include <torch/csrc/inductor/aoti_package/model_package_loader.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <map>
#include <tuple>
#include <type_traits>

#include "canonicalPTExpt.h"
#include "common.h"
#include "commonPT.h"
#include "device.h"
#include "errors.h"
#include "hostPTExpt.h"
#include "local_node_extent.h"
#include "neighbor_list.h"

using deepmd::ptexpt::check_call_charge_spin;
using deepmd::ptexpt::extract_outputs;
using deepmd::ptexpt::translate_error;

using namespace deepmd;

DeepPotPTExpt::DeepPotPTExpt() : inited(false) {}

DeepPotPTExpt::DeepPotPTExpt(const std::string& model,
                             const int& gpu_rank,
                             const std::string& file_content)
    : inited(false) {
  translate_error([&] { init(model, gpu_rank, file_content); });
}

void DeepPotPTExpt::init(const std::string& model,
                         const int& gpu_rank,
                         const std::string& file_content) {
  if (inited) {
    std::cerr << "WARNING: deepmd-kit should not be initialized twice, do "
                 "nothing at the second call of initializer"
              << std::endl;
    return;
  }

  ptexpt::ModelPackage package(model, gpu_rank, file_content);
  const auto& metadata = package.metadata;
  if (package.program.spin_scheme != ptexpt::SpinScheme::None) {
    throw deepmd::deepmd_exception("Spin models require DeepSpin.");
  }
  lower_input_is_graph_ = package.program.kind == "graph";
  lower_input_is_canonical_ =
      package.program.kind == ptexpt::kCanonicalLowerKind;
  long_range_ = lower_input_is_canonical_ ? package.program.long_range
                                          : metadata.contains("topologies");
  // A model with a long-range module reads the all-pairs topology of the
  // frame after its other inputs, and, when the module serves periodic
  // systems, the mesh of the cell, sized by the spacing of the metadata.
  long_range_periodic_ = false;
  if (long_range_) {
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
    if (!lower_input_is_graph_ && !lower_input_is_canonical_) {
      throw deepmd::deepmd_exception(
          "a model with a long-range module requires the graph or the "
          "compact canonical lower.");
    }
  }
  graph_reads_source_csr_ = lower_input_is_graph_ && package.program.source_csr;
  canonical_replicated_domain_ = package.program.replicated_domain;
  package.load(*this, /*single_threaded=*/true);
  package.load_comm(*this);
  package.load_graph(*this);
#ifdef DEEPMD_TORCH_HAS_CUDA
  packed_images_ = gpu_enabled && lower_input_is_canonical_ &&
                   metadata.value("canonical_evaluator", "") == "dpa4c" &&
                   !long_range_ && !canonical_requires_source_csr_ &&
                   (!canonical_requires_reciprocal_ || has_message_passing_) &&
                   pair_exclude_host_.empty();
#endif
  inited = true;
}

DeepPotPTExpt::~DeepPotPTExpt() {}

bool DeepPotPTExpt::requires_global_natoms() const {
  const std::lock_guard<std::recursive_mutex> evaluation(evaluation_mutex_);
  return global_count_ && global_count_->required(default_chg_spin_);
}

void DeepPotPTExpt::set_global_natoms(std::int64_t count) {
  const std::lock_guard<std::recursive_mutex> evaluation(evaluation_mutex_);
  if (global_count_) {
    translate_error([&] { global_count_->set(count); });
  }
}

void DeepPotPTExpt::set_charge_spin(const std::vector<double>& charge_spin) {
  translate_error(
      [&] { ptexpt::ModelPackage::set_condition(*this, charge_spin); });
}

std::vector<torch::Tensor> DeepPotPTExpt::run_model_graph(
    const GraphTensorPack& graph,
    const torch::Tensor& fparam,
    const torch::Tensor& aparam,
    const torch::Tensor& charge_spin,
    const torch::Tensor& coord,
    const std::vector<double>& box,
    const std::vector<at::Tensor>& comm) {
  check_graph_aparam_flat(aparam, daparam, "run_model_graph");
  auto inputs = ptexpt::graph_inputs(graph, {}, fparam, aparam, charge_spin);
  if (long_range_) {
    // A periodic frame holds no pair; the mesh describes its interactions.
    const auto vec_dtype = graph_edge_fp32_ ? torch::kFloat32 : torch::kFloat64;
    const auto pairs =
        box.empty()
            ? deepmd::ptexpt::buildAllPairsTopology(
                  coord, graph.atype, pair_exclude_table_, ntypes, vec_dtype)
            : deepmd::ptexpt::buildGuardPairTopology(coord.device(), vec_dtype);
    inputs.insert(inputs.end(), pairs.begin(), pairs.end());
    if (long_range_periodic_) {
      const auto mesh = deepmd::ptexpt::buildMeshTopology(
          coord, box, mesh_spacing_, vec_dtype);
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

void DeepPotPTExpt::check_frame_domain(const std::vector<double>& box,
                                       int ghosts,
                                       int ranks) const {
  if (!long_range_) {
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
  if (ranks > 1 && !lower_input_is_canonical_) {
    throw deepmd_exception(
        "a model with a long-range module evaluates a system decomposed over " +
        std::to_string(ranks) +
        " MPI ranks only through the compact canonical lower. Run this "
        "archive on a single rank.");
  }
}

void DeepPotPTExpt::check_long_range_box(const std::vector<double>& box) const {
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
    // A cell whose volume is a vanishing fraction of the product of the
    // lengths of its lattice vectors, or not finite, spans no lattice.
    const double volume =
        std::abs(box[0] * (box[4] * box[8] - box[5] * box[7]) -
                 box[1] * (box[3] * box[8] - box[5] * box[6]) +
                 box[2] * (box[3] * box[7] - box[4] * box[6]));
    double lengths = 1.0;
    for (int d = 0; d < 3; ++d) {
      lengths *=
          std::sqrt(box[3 * d] * box[3 * d] + box[3 * d + 1] * box[3 * d + 1] +
                    box[3 * d + 2] * box[3 * d + 2]);
    }
    if (!(volume > 1e-6 * lengths)) {
      throw deepmd::deepmd_exception(
          "the cell of a periodic system needs three independent lattice "
          "vectors, but its volume is " +
          std::to_string(volume) + "; pass no cell for a non-periodic system.");
    }
  }
}

template <typename VALUETYPE, typename ENERGYVTYPE>
void DeepPotPTExpt::compute(ENERGYVTYPE& ener,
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
  ptexpt::check_atomic_virial(atomic, do_atomic_virial);
  check_call_charge_spin(charge_spin, 1, settable_chgspin, dchgspin > 0,
                         default_chg_spin_, chg_spin_table_ranges_);
  const auto device = gpu_enabled ? torch::Device(torch::kCUDA, gpu_id)
                                  : torch::Device(torch::kCPU);
  ptexpt::check_frame_box(box.size());
  ptexpt::ExternalFrame<VALUETYPE> frame(coord, atype, aparam, nghost, ntypes,
                                         daparam);
  const bool multi_rank = lmp_list.nprocs > 1;
  const bool graph = lower_input_is_graph_ || lower_input_is_canonical_;
  const bool exchange = ptexpt::use_communication(
      lmp_list, frame.ghosts,
      !lower_input_is_canonical_ && has_message_passing_, graph,
      has_comm_artifact_, with_comm_loader != nullptr);

  const std::vector<double> long_range_box(box.begin(), box.end());
  check_frame_domain(long_range_box, frame.ghosts, lmp_list.nprocs);
  if (canonical_graph_requires_halo() && multi_rank &&
      lmp_list.world == nullptr) {
    throw deepmd::deepmd_exception(
        "a model with further message-passing blocks exchanges the features "
        "of ghost atoms between the ranks of a decomposed system through "
        "their communicator, but the neighbor list carries none "
        "(InputNlist::world).");
  }
  if (long_range_ && multi_rank && lmp_list.world == nullptr) {
    throw deepmd::deepmd_exception(
        "a model with a long-range module evaluates a system decomposed over "
        "several MPI ranks through their communicator, but the neighbor list "
        "carries none (InputNlist::world).");
  }
  const void* const world = multi_rank ? lmp_list.world : nullptr;
  if (!frame.total && !exchange) {
    ptexpt::check_fparam_size(fparam, default_fparam_, dfparam);
    // Long-range collectives include empty domains.
    if (long_range_ && multi_rank) {
      ptexpt::CanonicalInputs::join(*this, world, long_range_box,
                                    ptexpt::host_tally(atomic));
    }
    return ptexpt::FrameOutputs::zero(atype.size(), ener, force, virial,
                                      atom_energy, atom_virial, atomic);
  }

  if (!graph) {
    frame.pad_empty_partition(daparam);
  }
  const int nloc = frame.owned;
  ptexpt::Communication comm;
  if (exchange) {
    comm.prepare(lmp_list, nloc, frame.ghosts, &frame.selected, frame.phantoms);
    // The node count is invariant until the next synchronized rebuild.
    if (graph && (ago == 0 || !graph_comm_preflight_done_)) {
      graph_comm_preflight_done_ = false;
      comm.check_graph_size(frame.total);
      graph_comm_preflight_done_ = true;
    }
  }

  // A dense program consumes the owner table. Graph builders use it only
  // when folding single-rank image indices onto their local owners.
  const bool device_compact = lower_input_is_canonical_ && gpu_enabled;
  if (ago == 0) {
    if (graph) {
      auto topology =
          frame.skin(lmp_list, nghost, canonical_requires_reciprocal_);
      if (device_compact) {
        std::tie(edge_index_tensor, edge_index_ext_tensor) =
            uploadSkinTopology(topology, device);
      } else {
        skin_topology_ = std::move(topology);
      }
    } else {
      frame.rebuild(nlist_data, lmp_list, nghost, mapping_,
                    has_message_passing_ && !exchange);
      std::tie(mapping_tensor, firstneigh_tensor) = ptexpt::dense_topology(
          nlist_data.jlist, mapping_, nnei, device, frame.phantoms);
    }
  }

  const auto fparam_tensor =
      ptexpt::make_fparam_tensor(fparam, default_fparam_, dfparam, device);
  const auto aparam_tensor =
      ptexpt::make_aparam_tensor(frame.aparam, nloc, daparam, device);
  const auto condition = ptexpt::make_chg_spin_tensor(
      charge_spin.empty() ? default_chg_spin_ : charge_spin, dchgspin, device);
  std::vector<at::Tensor> values;
  if (!graph) {
    const std::lock_guard<std::recursive_mutex> evaluation(evaluation_mutex_);
    values = ptexpt::run_dense(
        exchange ? *with_comm_loader : *loader,
        ptexpt::cartesian_tensor(frame.coord, device),
        ptexpt::type_tensor(frame.types, frame.total, device), {},
        firstneigh_tensor, mapping_tensor, pair_exclude_table_, ntypes,
        fparam_tensor, aparam_tensor, condition, comm.tensors);
  } else {
    // The host assembler consumes displacements directly. Only long-range
    // programs and the device assembler need a coordinate tensor.
    const auto positions = device_compact || long_range_
                               ? ptexpt::cartesian_tensor(frame.coord, device)
                               : at::Tensor();
    const std::int64_t count = multi_rank ? frame.total : nloc;
    const auto node_coord =
        long_range_ ? positions.narrow(0, 0, count) : at::Tensor();
    const auto options = torch::dtype(torch::kInt64).device(device);
    const auto nodes = torch::full({1}, count, options);
    const auto owned = multi_rank ? torch::full({1}, nloc, options) : nodes;
    const ptexpt::HostGraph model{
        pair_exclude_host_, ntypes, rcut, graph_edge_fp32_,
        graph_reads_source_csr_ || lower_input_is_canonical_ || exchange};
    const auto assemble_host = [&]() {
      return model.assemble(skin_topology_, frame.coord, frame.types, nodes,
                            owned);
    };
    if (lower_input_is_canonical_) {
      const auto compact =
          device_compact
              ? assembleCanonicalGraph(
                    edge_index_tensor, edge_index_ext_tensor, positions,
                    ptexpt::type_tensor(frame.types, count, device), nodes,
                    owned, pair_exclude_table_, ntypes, rcut,
                    atomic || canonical_requires_source_csr_)
              : compactCanonicalGraph(assemble_host());
      std::optional<ptexpt::HaloTensors> halo;
      if (canonical_graph_requires_halo() && multi_rank) {
        halo = ptexpt::halo_tensors(lmp_list, frame.selected, nloc, device);
      }
      const ptexpt::CanonicalInputs inputs{
          compact,
          condition,
          world,
          halo ? &*halo : nullptr,
          {},
          node_coord,
          long_range_ ? ptexpt::cell_tensor(long_range_box) : at::Tensor()};
      values = inputs.evaluate(*this, ptexpt::host_tally(atomic));
    } else {
      values = run_model_graph(
          assemble_host(), fparam_tensor,
          extend_graph_aparam(aparam_tensor, count, nloc, daparam), condition,
          node_coord, long_range_box, comm.tensors);
    }
  }

  std::map<std::string, torch::Tensor> output_map;
  extract_outputs(output_map, output_keys, values);
  const ptexpt::FrameOutputs outputs{output_map, nloc, graph, multi_rank};
  outputs.copy({frame.original, atype.size(), frame.phantoms, false}, ener,
               force, virial, atom_energy, atom_virial, atomic);
}

template void DeepPotPTExpt::compute<double, std::vector<ENERGYTYPE>>(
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
template void DeepPotPTExpt::compute<float, std::vector<ENERGYTYPE>>(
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
void DeepPotPTExpt::compute(ENERGYVTYPE& ener,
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
  ptexpt::check_atomic_virial(atomic, do_atomic_virial);
  const int nframes = ptexpt::frame_count(coord, atype.size());
  if (nframes > 1) {
    // Multi-frame: loop over frames and concatenate
    compute_nframes(ener, force, virial, atom_energy, atom_virial, nframes,
                    coord, atype, box, fparam, aparam, charge_spin, atomic);
    return;
  }
  // A single-frame call names at most one charge state, and only one this
  // model can serve.
  check_call_charge_spin(charge_spin, /*nframes=*/1, settable_chgspin,
                         dchgspin > 0, default_chg_spin_,
                         chg_spin_table_ranges_);
  const std::vector<double> long_range_box(box.begin(), box.end());
  check_frame_domain(long_range_box);
  const auto device = gpu_enabled ? torch::Device(torch::kCUDA, gpu_id)
                                  : torch::Device(torch::kCPU);
  ptexpt::StandaloneFrame frame(coord, atype, box, ntypes, rcut);
  const int nloc = frame.owned;
  const auto fparam_tensor =
      ptexpt::make_fparam_tensor(fparam, default_fparam_, dfparam, device);
  std::vector<VALUETYPE> local_aparam;
  const auto& params =
      frame.local_field("aparam", aparam, daparam, local_aparam);
  if (!nloc) {
    return ptexpt::FrameOutputs::zero(atype.size(), ener, force, virial,
                                      atom_energy, atom_virial, atomic);
  }
  const auto aparam_tensor =
      ptexpt::make_aparam_tensor(params, nloc, daparam, device);
  const auto charge_spin_tensor = ptexpt::make_chg_spin_tensor(
      charge_spin.empty() ? default_chg_spin_ : charge_spin, dchgspin, device);

  const bool graph = lower_input_is_graph_ || lower_input_is_canonical_;
  std::vector<at::Tensor> values;
  if (graph) {
    const ptexpt::HostGraph model{
        pair_exclude_host_, ntypes, rcut, graph_edge_fp32_,
        graph_reads_source_csr_ || lower_input_is_canonical_};
    const auto pack = frame.graph(model, device);
    const auto node_coord =
        long_range_
            ? ptexpt::cartesian_tensor(frame.coord, device).narrow(0, 0, nloc)
            : at::Tensor();
    if (lower_input_is_canonical_) {
      const auto compact = compactCanonicalGraph(pack);
      const ptexpt::CanonicalInputs inputs{
          compact,
          charge_spin_tensor,
          nullptr,
          nullptr,
          {},
          node_coord,
          long_range_ ? ptexpt::cell_tensor(long_range_box) : at::Tensor()};
      values = inputs.evaluate(*this, ptexpt::host_tally(atomic));
    } else {
      values = run_model_graph(
          pack, fparam_tensor,
          extend_graph_aparam(aparam_tensor, nloc, nloc, daparam),
          charge_spin_tensor, node_coord, long_range_box);
    }
  } else {
    const auto [mapping, neighbors] =
        ptexpt::dense_topology(frame.neighbors, frame.owners, nnei, device);
    const std::lock_guard<std::recursive_mutex> evaluation(evaluation_mutex_);
    values = ptexpt::run_dense(
        *loader, ptexpt::cartesian_tensor(frame.coord, device),
        ptexpt::type_tensor(frame.types, frame.types.size(), device), {},
        neighbors, mapping, pair_exclude_table_, ntypes, fparam_tensor,
        aparam_tensor, charge_spin_tensor);
  }

  std::map<std::string, torch::Tensor> output_map;
  extract_outputs(output_map, output_keys, values);
  const ptexpt::FrameOutputs outputs{output_map, nloc, graph};
  outputs.copy({frame.mapping, atype.size(), 0, true}, ener, force, virial,
               atom_energy, atom_virial, atomic);
}

template <typename VALUETYPE, typename ENERGYVTYPE>
void DeepPotPTExpt::compute_nframes(ENERGYVTYPE& ener,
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
  check_call_charge_spin(charge_spin, nframes, settable_chgspin, dchgspin > 0,
                         default_chg_spin_, chg_spin_table_ranges_);
  ptexpt::compute_frames(
      *this, nframes, {coord, atype, box, fparam, aparam, charge_spin, {}},
      [&](auto& out, const auto& in) {
        compute(out.energy, out.force, out.virial, out.atom_energy,
                out.atom_virial, in.coord, in.atype, in.box, in.fparam,
                in.aparam, in.charge_spin, atomic);
      },
      ener, force, virial, atom_energy, atom_virial, atomic);
}

template void DeepPotPTExpt::compute<double, std::vector<ENERGYTYPE>>(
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
template void DeepPotPTExpt::compute<float, std::vector<ENERGYTYPE>>(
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

void DeepPotPTExpt::get_type_map(std::string& type_map_str) {
  type_map_str.clear();
  for (const auto& t : type_map) {
    if (!type_map_str.empty()) {
      type_map_str += " ";
    }
    type_map_str += t;
  }
}

// forward to template method (no runtime charge_spin — uses default_chg_spin_)
void DeepPotPTExpt::computew(std::vector<double>& ener,
                             std::vector<double>& force,
                             std::vector<double>& virial,
                             std::vector<double>& atom_energy,
                             std::vector<double>& atom_virial,
                             const std::vector<double>& coord,
                             const std::vector<int>& atype,
                             const std::vector<double>& box,
                             const std::vector<double>& fparam,
                             const std::vector<double>& aparam,
                             const bool atomic) {
  translate_error([&] {
    compute(ener, force, virial, atom_energy, atom_virial, coord, atype, box,
            fparam, aparam, {}, atomic);
  });
}
void DeepPotPTExpt::computew(std::vector<double>& ener,
                             std::vector<float>& force,
                             std::vector<float>& virial,
                             std::vector<float>& atom_energy,
                             std::vector<float>& atom_virial,
                             const std::vector<float>& coord,
                             const std::vector<int>& atype,
                             const std::vector<float>& box,
                             const std::vector<float>& fparam,
                             const std::vector<float>& aparam,
                             const bool atomic) {
  translate_error([&] {
    compute(ener, force, virial, atom_energy, atom_virial, coord, atype, box,
            fparam, aparam, {}, atomic);
  });
}
void DeepPotPTExpt::computew(std::vector<double>& ener,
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
                             const bool atomic) {
  translate_error([&] {
    compute(ener, force, virial, atom_energy, atom_virial, coord, atype, box,
            nghost, inlist, ago, fparam, aparam, {}, atomic);
  });
}
void DeepPotPTExpt::computew(std::vector<double>& ener,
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
                             const bool atomic) {
  translate_error([&] {
    compute(ener, force, virial, atom_energy, atom_virial, coord, atype, box,
            nghost, inlist, ago, fparam, aparam, {}, atomic);
  });
}
template <typename VALUETYPE>
void DeepPotPTExpt::compute_mixed_type_impl(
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

void DeepPotPTExpt::computew_mixed_type(std::vector<double>& ener,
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
                                        const bool atomic) {
  translate_error([&] {
    compute_mixed_type_impl(ener, force, virial, atom_energy, atom_virial,
                            nframes, coord, atype, box, fparam, aparam, {},
                            atomic);
  });
}
void DeepPotPTExpt::computew_mixed_type(std::vector<double>& ener,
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
                                        const bool atomic) {
  translate_error([&] {
    compute_mixed_type_impl(ener, force, virial, atom_energy, atom_virial,
                            nframes, coord, atype, box, fparam, aparam, {},
                            atomic);
  });
}

// charge_spin overloads — pass runtime charge/spin value through to compute()
void DeepPotPTExpt::computew(std::vector<double>& ener,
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
void DeepPotPTExpt::computew(std::vector<double>& ener,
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
void DeepPotPTExpt::computew(std::vector<double>& ener,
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
void DeepPotPTExpt::computew(std::vector<double>& ener,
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
void DeepPotPTExpt::computew_mixed_type(std::vector<double>& ener,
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
void DeepPotPTExpt::computew_mixed_type(std::vector<double>& ener,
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
void DeepPotPTExpt::compute_edges_gpu_impl(double* d_atom_energy,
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
  if (lower_input_is_canonical_) {
    throw deepmd::deepmd_exception(
        "compute_edges_gpu cannot serve a compact canonical artifact; use "
        "compute_canonical_graph_gpu.");
  }
  if (!lower_input_is_graph_) {
    throw deepmd_exception(
        "compute_edges_gpu requires a graph-input .pt2 model.");
  }
  constexpr bool edge_fp32 = std::is_same_v<EDGE_TYPE, float>;
  if (edge_fp32 != graph_edge_fp32_) {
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
  const bool needs_exchange = has_message_passing_ && (extended || multi_rank);
  const bool use_with_comm = has_comm_artifact_ && comm_nlist;
  if (long_range_ && (extended || comm_nlist != nullptr)) {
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
  if (!gpu_enabled) {
    throw deepmd::deepmd_exception(
        "compute_edges_gpu requires a CUDA device but the model was loaded on "
        "CPU.");
  }
  if (!do_atomic_virial) {
    throw deepmd::deepmd_exception(
        "compute_edges_gpu always returns the per-atom virial, but this .pt2 "
        "model was exported without it (do_atomic_virial=False).");
  }
  translate_error([&] {
    const torch::Device device(torch::kCUDA, gpu_id);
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

    ptexpt::Communication comm;
    if (use_with_comm) {
      comm.prepare(*comm_nlist, nloc, nnode - nloc);
      comm.check_graph_size(nnode);
    }
    if (!nnode) {
      return;
    }

    // === Step 1. Wrap the caller's node and edge buffers ===
    const auto coord_t =
        long_range_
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
        ptexpt::make_fparam_tensor(fparam, default_fparam_, dfparam, device);
    const auto aparam_tensor =
        ptexpt::make_aparam_tensor(aparam, nloc, daparam, device);
    const auto charge_spin_tensor =
        ptexpt::make_chg_spin_tensor(default_chg_spin_, dchgspin, device);

    // === Step 4. Build the two CSR views and evaluate the graph ===
    GraphTensorPack graph_pack;
    graph_pack.atype = atype_t;
    graph_pack.n_node = torch::full({1}, nnode, opt_i64);
    graph_pack.n_local = torch::full({1}, nloc, opt_i64);
    graph_pack.edge_index = edge_index;
    graph_pack.edge_vec = edge_vec;
    graph_pack.edge_mask = deepmd::applyPairExclusion(
        edge_index, edge_mask, graph_pack.atype, pair_exclude_table_, ntypes);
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
    ptexpt::synchronize_current_accelerator_stream(gpu_id);
  });
}

void DeepPotPTExpt::compute_edges_gpu(double* d_atom_energy,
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

void DeepPotPTExpt::compute_edges_gpu(double* d_atom_energy,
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

void DeepPotPTExpt::compute_edges_gpu(double* d_atom_energy,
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

void DeepPotPTExpt::compute_canonical_graph_gpu(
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
  const ptexpt::CanonicalRequest call{d_atom_energy,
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

bool DeepPotPTExpt::uses_fp32_edge_vectors() const {
  return (lower_input_is_graph_ || lower_input_is_canonical_) &&
         graph_edge_fp32_;
}

bool DeepPotPTExpt::supports_device_edge_inference() const {
  return lower_input_is_graph_ || lower_input_is_canonical_;
}

bool DeepPotPTExpt::uses_canonical_graph_inference() const {
  return lower_input_is_canonical_;
}

bool DeepPotPTExpt::canonical_graph_requires_source_csr() const {
  return canonical_requires_source_csr_;
}

bool DeepPotPTExpt::canonical_graph_requires_halo() const {
  return lower_input_is_canonical_ && graph_main_halo_;
}

bool DeepPotPTExpt::has_long_range() const { return long_range_; }

#endif
