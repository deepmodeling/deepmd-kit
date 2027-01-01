// SPDX-License-Identifier: LGPL-3.0-or-later
#include "NativeSpinPTExpt.h"

#if defined(BUILD_PYTORCH) && BUILD_PT_EXPT_NATIVE_SPIN
#include <c10/core/DeviceGuard.h>
#include <torch/csrc/inductor/aoti_package/model_package_loader.h>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <map>
#include <string>
#include <tuple>
#include <vector>

#include "canonicalPTExpt.h"
#include "common.h"
#include "commonPT.h"
#include "device.h"
#include "errors.h"
#include "graph_assembly.h"
#include "hostPTExpt.h"
#include "local_node_extent.h"
#include "neighbor_list.h"

using deepmd::ptexpt::check_call_charge_spin;
using deepmd::ptexpt::extract_outputs;
using deepmd::ptexpt::frame_count;
using deepmd::ptexpt::translate_error;

using namespace deepmd;

namespace {

/**
 * @brief Reject conditioning inputs the loaded artifact has no slot for.
 *
 * A declared width of zero means the traced lower carries no such slot, so
 * silently dropping a value the caller supplied would hide a configuration
 * error rather than surface it.
 */
template <typename VALUETYPE>
void reject_unsupported_parametric_inputs(const std::vector<VALUETYPE>& fparam,
                                          const std::vector<VALUETYPE>& aparam,
                                          const int dim_fparam,
                                          const int dim_aparam) {
  if (dim_fparam == 0 && !fparam.empty()) {
    throw deepmd::deepmd_exception(
        "a frame parameter was supplied, but this native-spin artifact "
        "declares dim_fparam=0 and its forward has no slot for one.");
  }
  if (dim_aparam == 0 && !aparam.empty()) {
    throw deepmd::deepmd_exception(
        "an atomic parameter was supplied, but this native-spin artifact "
        "declares dim_aparam=0 and its forward has no slot for one.");
  }
}

}  // namespace

NativeSpinPTExpt::NativeSpinPTExpt() : inited(false) {}

NativeSpinPTExpt::NativeSpinPTExpt(const std::string& model,
                                   const int& gpu_rank,
                                   const std::string& file_content)
    : inited(false) {
  translate_error([&] { init(model, gpu_rank, file_content); });
}

NativeSpinPTExpt::~NativeSpinPTExpt() {}

void NativeSpinPTExpt::init(const std::string& model,
                            const int& gpu_rank,
                            const std::string& file_content) {
  if (inited) {
    std::cerr << "WARNING: deepmd-kit should not be initialized twice, do "
                 "nothing at the second call of initializer"
              << std::endl;
    return;
  }

  ptexpt::ModelPackage package(model, gpu_rank, file_content);
  load_package(package);
}

void NativeSpinPTExpt::load_package(ptexpt::ModelPackage& package) {
  if (package.program.spin_scheme != ptexpt::SpinScheme::Native) {
    throw deepmd_exception(
        "NativeSpinPTExpt requires a model with spin_scheme 'native'.");
  }
  canonical_abi_ = package.program.kind == ptexpt::kCanonicalLowerKind;
  if (!canonical_abi_ && package.program.kind != "graph") {
    throw deepmd_exception(
        std::string("a native-spin artifact must declare lower_input_kind "
                    "'graph' or '") +
        ptexpt::kCanonicalLowerKind + "', but this archive declares '" +
        package.program.kind + "'.");
  }
  if (!package.program.do_atomic_virial) {
    throw deepmd_exception(
        "native-spin graph artifacts must be exported with the per-atom "
        "virial.");
  }
  graph_reads_source_csr_ = !canonical_abi_ && package.program.source_csr;
  package.load(*this, /*single_threaded=*/true);
  if (canonical_abi_ && (dfparam > 0 || daparam > 0)) {
    throw deepmd_exception(
        "the compact canonical native-spin ABI has no fparam or aparam "
        "slot, but this model declares dim_fparam=" +
        std::to_string(dfparam) + ", dim_aparam=" + std::to_string(daparam) +
        "; freeze it with the graph lower instead.");
  }
  package.load_spin(*this);
  package.load_graph(*this);
  inited = true;
}

bool NativeSpinPTExpt::requires_global_natoms() const {
  const std::lock_guard<std::recursive_mutex> evaluation(evaluation_mutex_);
  return global_count_ && global_count_->required(default_chg_spin_);
}

void NativeSpinPTExpt::set_global_natoms(std::int64_t count) {
  const std::lock_guard<std::recursive_mutex> evaluation(evaluation_mutex_);
  if (global_count_) {
    translate_error([&] { global_count_->set(count); });
  }
}

void NativeSpinPTExpt::set_charge_spin(const std::vector<double>& charge_spin) {
  translate_error(
      [&] { ptexpt::ModelPackage::set_condition(*this, charge_spin); });
}

void NativeSpinPTExpt::get_type_map(std::string& type_map_str) {
  type_map_str.clear();
  for (const auto& t : type_map) {
    if (!type_map_str.empty()) {
      type_map_str += " ";
    }
    type_map_str += t;
  }
}

std::vector<torch::Tensor> NativeSpinPTExpt::run_model_graph(
    const GraphTensorPack& graph,
    const torch::Tensor& spin,
    const torch::Tensor& fparam,
    const torch::Tensor& aparam,
    const torch::Tensor& charge_spin,
    const void* world,
    const ptexpt::HaloTensors& halo) {
  deepmd::check_graph_aparam_flat(aparam, daparam,
                                  "NativeSpinPTExpt::run_model_graph");
  auto inputs = ptexpt::graph_inputs(graph, spin, fparam, aparam, charge_spin);
  if (graph_main_halo_) {
    inputs.push_back(ptexpt::communicator_tensor(world));
    inputs.push_back(halo.send_nodes);
    inputs.push_back(halo.swaps);
  }
  if (global_count_) {
    global_count_->append(inputs, graph.n_local);
  }
  return loader->run(inputs);
}

template <typename T>
std::map<std::string, torch::Tensor> NativeSpinPTExpt::run_graph_payload(
    const GraphTensorPack& graph,
    const std::int64_t node_count,
    const std::int64_t nloc,
    const torch::Tensor& spin,
    const std::vector<T>& fparam,
    const std::vector<T>& aparam,
    const std::vector<double>& charge_spin,
    bool atomic,
    const void* world,
    const ptexpt::HaloTensors* halo) {
  std::map<std::string, torch::Tensor> output_map;
  const torch::Device device = graph.atype.device();
  // A lower that reads the condition as an ordinary input lets a call name the
  // state it wants; the state in force stands in for a call that names none.
  const std::vector<double>& served =
      charge_spin.empty() ? default_chg_spin_ : charge_spin;
  const auto condition = ptexpt::make_chg_spin_tensor(served, dchgspin, device);
  if (canonical_abi_) {
    const auto compact = compactCanonicalGraph(graph);
    const ptexpt::CanonicalInputs inputs{compact, condition, world, halo,
                                         spin,    {},        {}};
    extract_outputs(output_map, output_keys,
                    inputs.evaluate(*this, ptexpt::host_tally(atomic)));
  } else {
    extract_outputs(
        output_map, output_keys,
        run_model_graph(
            graph, spin,
            ptexpt::make_fparam_tensor(fparam, default_fparam_, dfparam,
                                       device),
            extend_graph_aparam(
                ptexpt::make_aparam_tensor(aparam, nloc, daparam, device),
                node_count, nloc, daparam),
            condition, world, halo ? *halo : ptexpt::empty_halo(device)));
  }
  return output_map;
}

// ============================================================================
// LAMMPS path: compute with a pre-built neighbor list
// ============================================================================

template <typename VALUETYPE, typename ENERGYVTYPE>
void NativeSpinPTExpt::compute(ENERGYVTYPE& ener,
                               std::vector<VALUETYPE>& force,
                               std::vector<VALUETYPE>& force_mag,
                               std::vector<VALUETYPE>& virial,
                               std::vector<VALUETYPE>& atom_energy,
                               std::vector<VALUETYPE>& atom_virial,
                               const std::vector<VALUETYPE>& coord,
                               const std::vector<VALUETYPE>& spin,
                               const std::vector<int>& atype,
                               const int nghost,
                               const InputNlist& lmp_list,
                               const int& ago,
                               const std::vector<VALUETYPE>& fparam,
                               const std::vector<VALUETYPE>& aparam,
                               const std::vector<double>& charge_spin,
                               const bool atomic) {
  const torch::Device device = gpu_enabled ? torch::Device(torch::kCUDA, gpu_id)
                                           : torch::Device(torch::kCPU);
  ptexpt::check_frame_size("spin", spin.size(), atype.size() * 3);
  ptexpt::ExternalFrame<VALUETYPE> frame(coord, atype, aparam, nghost, ntypes,
                                         daparam);
  const int nloc = frame.owned;
  const int nall_real = frame.total;

  // Domain decomposition keeps the extended local-plus-ghost node set so that
  // ghost force and magnetic force rows survive for the reverse
  // communication; a single rank folds ghosts onto their local owners, which
  // needs the LAMMPS atom map to resolve an owner.
  const bool multi_rank = (lmp_list.nprocs > 1);
  if (!multi_rank && frame.ghosts > 0 && !lmp_list.mapping) {
    throw deepmd_exception(
        "Single-rank inference with ghosts requires 'atom_modify map yes' "
        "or an explicit InputNlist.mapping to resolve their local owners.");
  }
  if (multi_rank && graph_main_halo_ && lmp_list.world == nullptr) {
    throw deepmd::deepmd_exception(
        "a model with further message-passing blocks exchanges the features "
        "of ghost atoms between the ranks of a decomposed system through "
        "their communicator, but the neighbor list carries none "
        "(InputNlist::world).");
  }

  if (nall_real == 0) {
    // A rank holding neither a real local atom nor a real ghost contributes
    // nothing, while the exported graph requires at least one node.
    return ptexpt::FrameOutputs::zero(atype.size(), ener, force, virial,
                                      atom_energy, atom_virial, atomic,
                                      &force_mag);
  }

  // Only the geometry uses image rows on a single rank. Types and moments
  // follow the model node axis, which also includes ghosts across ranks.
  const std::int64_t node_count = multi_rank ? nall_real : nloc;
  const bool device_compact = canonical_abi_ && gpu_enabled;
  auto moments = ptexpt::gather_rows(spin, frame.original, node_count, 3);
  const auto spin_tensor = ptexpt::cartesian_tensor(
      moments, device, canonical_abi_ ? torch::kFloat32 : torch::kFloat64);
  if (ago == 0) {
    auto topology =
        frame.skin(lmp_list, nghost, canonical_requires_reciprocal_);
    if (device_compact) {
      std::tie(edge_index_tensor, edge_index_ext_tensor) =
          uploadSkinTopology(topology, device);
    } else {
      skin_topology_ = std::move(topology);
    }
    const auto options = torch::dtype(torch::kInt64).device(device);
    node_count_tensor_ = torch::full({1}, node_count, options);
    owned_count_tensor_ =
        multi_rank ? torch::full({1}, nloc, options) : node_count_tensor_;
  }
  const bool exchange = multi_rank && graph_main_halo_;
  const auto* world = exchange ? lmp_list.world : nullptr;
  std::optional<ptexpt::HaloTensors> halo;
  if (exchange) {
    halo = ptexpt::halo_tensors(lmp_list, frame.selected, nloc, device);
  }
  std::map<std::string, torch::Tensor> output_map;
  if (device_compact) {
    const auto graph = assembleCanonicalGraph(
        edge_index_tensor, edge_index_ext_tensor,
        ptexpt::cartesian_tensor(frame.coord, device),
        ptexpt::type_tensor(frame.types, node_count, device),
        node_count_tensor_, owned_count_tensor_, pair_exclude_table_, ntypes,
        rcut, atomic || canonical_requires_source_csr_);
    const auto condition = ptexpt::make_chg_spin_tensor(
        charge_spin.empty() ? default_chg_spin_ : charge_spin, dchgspin,
        device);
    const ptexpt::CanonicalInputs inputs{
        graph, condition, world, halo ? &*halo : nullptr, spin_tensor, {}, {}};
    extract_outputs(output_map, output_keys,
                    inputs.evaluate(*this, ptexpt::host_tally(atomic)));
  } else {
    const ptexpt::HostGraph model{pair_exclude_host_, ntypes, rcut,
                                  graph_edge_fp32_,
                                  graph_reads_source_csr_ || canonical_abi_};
    const auto graph = model.assemble(skin_topology_, frame.coord, frame.types,
                                      node_count_tensor_, owned_count_tensor_);
    output_map = run_graph_payload(graph, node_count, nloc, spin_tensor, fparam,
                                   frame.aparam, charge_spin, atomic, world,
                                   halo ? &*halo : nullptr);
  }

  const ptexpt::FrameOutputs outputs{output_map, nloc, true, multi_rank};
  outputs.copy({frame.original, atype.size(), 0, /*fold=*/false}, ener, force,
               virial, atom_energy, atom_virial, atomic, &force_mag);
}

template void NativeSpinPTExpt::compute<double, std::vector<ENERGYTYPE>>(
    std::vector<ENERGYTYPE>& ener,
    std::vector<double>& force,
    std::vector<double>& force_mag,
    std::vector<double>& virial,
    std::vector<double>& atom_energy,
    std::vector<double>& atom_virial,
    const std::vector<double>& coord,
    const std::vector<double>& spin,
    const std::vector<int>& atype,
    const int nghost,
    const InputNlist& lmp_list,
    const int& ago,
    const std::vector<double>& fparam,
    const std::vector<double>& aparam,
    const std::vector<double>& charge_spin,
    const bool atomic);
template void NativeSpinPTExpt::compute<float, std::vector<ENERGYTYPE>>(
    std::vector<ENERGYTYPE>& ener,
    std::vector<float>& force,
    std::vector<float>& force_mag,
    std::vector<float>& virial,
    std::vector<float>& atom_energy,
    std::vector<float>& atom_virial,
    const std::vector<float>& coord,
    const std::vector<float>& spin,
    const std::vector<int>& atype,
    const int nghost,
    const InputNlist& lmp_list,
    const int& ago,
    const std::vector<float>& fparam,
    const std::vector<float>& aparam,
    const std::vector<double>& charge_spin,
    const bool atomic);

// ============================================================================
// Standalone path: compute without a pre-built neighbor list
// ============================================================================

template <typename VALUETYPE, typename ENERGYVTYPE>
void NativeSpinPTExpt::compute(ENERGYVTYPE& ener,
                               std::vector<VALUETYPE>& force,
                               std::vector<VALUETYPE>& force_mag,
                               std::vector<VALUETYPE>& virial,
                               std::vector<VALUETYPE>& atom_energy,
                               std::vector<VALUETYPE>& atom_virial,
                               const std::vector<VALUETYPE>& coord,
                               const std::vector<VALUETYPE>& spin,
                               const std::vector<int>& atype,
                               const std::vector<VALUETYPE>& box,
                               const std::vector<VALUETYPE>& fparam,
                               const std::vector<VALUETYPE>& aparam,
                               const std::vector<double>& charge_spin,
                               const bool atomic) {
  const int nframes = frame_count(coord, atype.size());
  if (nframes == 1) {
    compute_frame(ener, force, force_mag, virial, atom_energy, atom_virial,
                  coord, spin, atype, box, fparam, aparam, charge_spin, atomic);
    return;
  }
  ptexpt::compute_frames(
      *this, nframes, {coord, atype, box, fparam, aparam, charge_spin, spin},
      [&](auto& out, const auto& in) {
        compute_frame(out.energy, out.force, out.magnetic, out.virial,
                      out.atom_energy, out.atom_virial, in.coord, in.spin,
                      in.atype, in.box, in.fparam, in.aparam, in.charge_spin,
                      atomic);
      },
      ener, force, virial, atom_energy, atom_virial, atomic, &force_mag);
}

template <typename VALUETYPE, typename ENERGYVTYPE>
void NativeSpinPTExpt::compute_frame(ENERGYVTYPE& ener,
                                     std::vector<VALUETYPE>& force,
                                     std::vector<VALUETYPE>& force_mag,
                                     std::vector<VALUETYPE>& virial,
                                     std::vector<VALUETYPE>& atom_energy,
                                     std::vector<VALUETYPE>& atom_virial,
                                     const std::vector<VALUETYPE>& coord,
                                     const std::vector<VALUETYPE>& spin,
                                     const std::vector<int>& atype,
                                     const std::vector<VALUETYPE>& box,
                                     const std::vector<VALUETYPE>& fparam,
                                     const std::vector<VALUETYPE>& aparam,
                                     const std::vector<double>& charge_spin,
                                     const bool atomic) {
  const torch::Device device = gpu_enabled ? torch::Device(torch::kCUDA, gpu_id)
                                           : torch::Device(torch::kCPU);
  ptexpt::StandaloneFrame frame(coord, atype, box, ntypes, rcut);
  const int nloc = frame.owned;
  std::vector<VALUETYPE> local_spin, local_aparam;
  const auto& moments = frame.local_field("spin", spin, 3, local_spin);
  const auto& params =
      frame.local_field("aparam", aparam, daparam, local_aparam);
  if (!nloc) {
    ptexpt::check_fparam_size(fparam, default_fparam_, dfparam);
    return ptexpt::FrameOutputs::zero(atype.size(), ener, force, virial,
                                      atom_energy, atom_virial, atomic,
                                      &force_mag);
  }
  const ptexpt::HostGraph model{pair_exclude_host_, ntypes, rcut,
                                graph_edge_fp32_,
                                graph_reads_source_csr_ || canonical_abi_};
  const auto graph = frame.graph(model, device);
  const auto spin_tensor =
      torch::from_blob(const_cast<VALUETYPE*>(moments.data()), {nloc, 3},
                       c10::CppTypeToScalarType<VALUETYPE>::value)
          .to(device, canonical_abi_ ? torch::kFloat32 : torch::kFloat64);
  const auto output_map = run_graph_payload(
      graph, nloc, nloc, spin_tensor, fparam, params, charge_spin, atomic);

  const ptexpt::FrameOutputs outputs{output_map, nloc, true};
  outputs.copy({frame.mapping, atype.size(), 0, /*fold=*/true}, ener, force,
               virial, atom_energy, atom_virial, atomic, &force_mag);
}

template void NativeSpinPTExpt::compute<double, std::vector<ENERGYTYPE>>(
    std::vector<ENERGYTYPE>& ener,
    std::vector<double>& force,
    std::vector<double>& force_mag,
    std::vector<double>& virial,
    std::vector<double>& atom_energy,
    std::vector<double>& atom_virial,
    const std::vector<double>& coord,
    const std::vector<double>& spin,
    const std::vector<int>& atype,
    const std::vector<double>& box,
    const std::vector<double>& fparam,
    const std::vector<double>& aparam,
    const std::vector<double>& charge_spin,
    const bool atomic);
template void NativeSpinPTExpt::compute<float, std::vector<ENERGYTYPE>>(
    std::vector<ENERGYTYPE>& ener,
    std::vector<float>& force,
    std::vector<float>& force_mag,
    std::vector<float>& virial,
    std::vector<float>& atom_energy,
    std::vector<float>& atom_virial,
    const std::vector<float>& coord,
    const std::vector<float>& spin,
    const std::vector<int>& atype,
    const std::vector<float>& box,
    const std::vector<float>& fparam,
    const std::vector<float>& aparam,
    const std::vector<double>& charge_spin,
    const bool atomic);

// ============================================================================
// Public wrappers
// ============================================================================

void NativeSpinPTExpt::computew(std::vector<double>& ener,
                                std::vector<double>& force,
                                std::vector<double>& force_mag,
                                std::vector<double>& virial,
                                std::vector<double>& atom_energy,
                                std::vector<double>& atom_virial,
                                const std::vector<double>& coord,
                                const std::vector<double>& spin,
                                const std::vector<int>& atype,
                                const std::vector<double>& box,
                                const std::vector<double>& fparam,
                                const std::vector<double>& aparam,
                                const bool atomic) {
  computew(ener, force, force_mag, virial, atom_energy, atom_virial, coord,
           spin, atype, box, fparam, aparam, std::vector<double>(), atomic);
}

void NativeSpinPTExpt::computew(std::vector<double>& ener,
                                std::vector<float>& force,
                                std::vector<float>& force_mag,
                                std::vector<float>& virial,
                                std::vector<float>& atom_energy,
                                std::vector<float>& atom_virial,
                                const std::vector<float>& coord,
                                const std::vector<float>& spin,
                                const std::vector<int>& atype,
                                const std::vector<float>& box,
                                const std::vector<float>& fparam,
                                const std::vector<float>& aparam,
                                const bool atomic) {
  computew(ener, force, force_mag, virial, atom_energy, atom_virial, coord,
           spin, atype, box, fparam, aparam, std::vector<double>(), atomic);
}

void NativeSpinPTExpt::computew(std::vector<double>& ener,
                                std::vector<double>& force,
                                std::vector<double>& force_mag,
                                std::vector<double>& virial,
                                std::vector<double>& atom_energy,
                                std::vector<double>& atom_virial,
                                const std::vector<double>& coord,
                                const std::vector<double>& spin,
                                const std::vector<int>& atype,
                                const std::vector<double>& box,
                                const int nghost,
                                const InputNlist& inlist,
                                const int& ago,
                                const std::vector<double>& fparam,
                                const std::vector<double>& aparam,
                                const bool atomic) {
  computew(ener, force, force_mag, virial, atom_energy, atom_virial, coord,
           spin, atype, box, nghost, inlist, ago, fparam, aparam,
           std::vector<double>(), atomic);
}

void NativeSpinPTExpt::computew(std::vector<double>& ener,
                                std::vector<float>& force,
                                std::vector<float>& force_mag,
                                std::vector<float>& virial,
                                std::vector<float>& atom_energy,
                                std::vector<float>& atom_virial,
                                const std::vector<float>& coord,
                                const std::vector<float>& spin,
                                const std::vector<int>& atype,
                                const std::vector<float>& box,
                                const int nghost,
                                const InputNlist& inlist,
                                const int& ago,
                                const std::vector<float>& fparam,
                                const std::vector<float>& aparam,
                                const bool atomic) {
  computew(ener, force, force_mag, virial, atom_energy, atom_virial, coord,
           spin, atype, box, nghost, inlist, ago, fparam, aparam,
           std::vector<double>(), atomic);
}

void NativeSpinPTExpt::computew(std::vector<double>& ener,
                                std::vector<double>& force,
                                std::vector<double>& force_mag,
                                std::vector<double>& virial,
                                std::vector<double>& atom_energy,
                                std::vector<double>& atom_virial,
                                const std::vector<double>& coord,
                                const std::vector<double>& spin,
                                const std::vector<int>& atype,
                                const std::vector<double>& box,
                                const std::vector<double>& fparam,
                                const std::vector<double>& aparam,
                                const std::vector<double>& charge_spin,
                                const bool atomic) {
  translate_error([&] {
    reject_unsupported_parametric_inputs(fparam, aparam, dfparam, daparam);
    const std::lock_guard<std::recursive_mutex> evaluation(evaluation_mutex_);
    check_call_charge_spin(charge_spin, frame_count(coord, atype.size()),
                           settable_chgspin, reads_charge_spin_per_call(),
                           default_chg_spin_, chg_spin_table_ranges_);
    compute(ener, force, force_mag, virial, atom_energy, atom_virial, coord,
            spin, atype, box, fparam, aparam, charge_spin, atomic);
  });
}

void NativeSpinPTExpt::computew(std::vector<double>& ener,
                                std::vector<float>& force,
                                std::vector<float>& force_mag,
                                std::vector<float>& virial,
                                std::vector<float>& atom_energy,
                                std::vector<float>& atom_virial,
                                const std::vector<float>& coord,
                                const std::vector<float>& spin,
                                const std::vector<int>& atype,
                                const std::vector<float>& box,
                                const std::vector<float>& fparam,
                                const std::vector<float>& aparam,
                                const std::vector<double>& charge_spin,
                                const bool atomic) {
  translate_error([&] {
    reject_unsupported_parametric_inputs(fparam, aparam, dfparam, daparam);
    const std::lock_guard<std::recursive_mutex> evaluation(evaluation_mutex_);
    check_call_charge_spin(charge_spin, frame_count(coord, atype.size()),
                           settable_chgspin, reads_charge_spin_per_call(),
                           default_chg_spin_, chg_spin_table_ranges_);
    compute(ener, force, force_mag, virial, atom_energy, atom_virial, coord,
            spin, atype, box, fparam, aparam, charge_spin, atomic);
  });
}

void NativeSpinPTExpt::computew(std::vector<double>& ener,
                                std::vector<double>& force,
                                std::vector<double>& force_mag,
                                std::vector<double>& virial,
                                std::vector<double>& atom_energy,
                                std::vector<double>& atom_virial,
                                const std::vector<double>& coord,
                                const std::vector<double>& spin,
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
    reject_unsupported_parametric_inputs(fparam, aparam, dfparam, daparam);
    const std::lock_guard<std::recursive_mutex> evaluation(evaluation_mutex_);
    ptexpt::check_frame_box(box.size());
    check_call_charge_spin(charge_spin, 1, settable_chgspin,
                           reads_charge_spin_per_call(), default_chg_spin_,
                           chg_spin_table_ranges_);
    compute(ener, force, force_mag, virial, atom_energy, atom_virial, coord,
            spin, atype, nghost, inlist, ago, fparam, aparam, charge_spin,
            atomic);
  });
}

void NativeSpinPTExpt::computew(std::vector<double>& ener,
                                std::vector<float>& force,
                                std::vector<float>& force_mag,
                                std::vector<float>& virial,
                                std::vector<float>& atom_energy,
                                std::vector<float>& atom_virial,
                                const std::vector<float>& coord,
                                const std::vector<float>& spin,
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
    reject_unsupported_parametric_inputs(fparam, aparam, dfparam, daparam);
    const std::lock_guard<std::recursive_mutex> evaluation(evaluation_mutex_);
    ptexpt::check_frame_box(box.size());
    check_call_charge_spin(charge_spin, 1, settable_chgspin,
                           reads_charge_spin_per_call(), default_chg_spin_,
                           chg_spin_table_ranges_);
    compute(ener, force, force_mag, virial, atom_energy, atom_virial, coord,
            spin, atype, nghost, inlist, ago, fparam, aparam, charge_spin,
            atomic);
  });
}

void NativeSpinPTExpt::compute_canonical_graph_gpu(
    double* d_atom_energy,
    double* d_force,
    double* d_force_mag,
    double* d_virial,
    double* d_atom_virial,
    const std::int64_t* d_atype,
    const void* d_source,
    DP_CanonicalIndexWidth index_width,
    const float* d_edge_vec,
    const std::int64_t* d_destination_row_ptr,
    const std::int64_t* d_source_row_ptr,
    const std::int64_t* d_source_order,
    const float* d_spin,
    void* world,
    const DP_HaloExchange* halo,
    const std::int64_t nloc,
    const std::int64_t nall_nodes,
    const std::int64_t edge_storage,
    void* stream,
    const DP_CanonicalStep* request) {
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
                                      request,
                                      nullptr,
                                      nullptr,
                                      d_spin,
                                      d_force_mag};
  translate_error([&] { call.submit(*this); });
}

bool NativeSpinPTExpt::uses_canonical_graph_inference() const {
  return canonical_abi_;
}

bool NativeSpinPTExpt::canonical_graph_requires_source_csr() const {
  return canonical_requires_source_csr_;
}

bool NativeSpinPTExpt::canonical_graph_requires_halo() const {
  return canonical_abi_ && graph_main_halo_;
}

// The archive reaches this class only through the scheme dispatch, which
// admits nothing but ``spin_scheme == "native"``; both schemas served here
// belong to that scheme.
bool NativeSpinPTExpt::uses_native_spin_scheme() const { return true; }

#endif
