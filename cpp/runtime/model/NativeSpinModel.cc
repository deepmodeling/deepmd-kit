// SPDX-License-Identifier: LGPL-3.0-or-later
#include "model/NativeSpinModel.h"

#include <c10/core/DeviceGuard.h>
#include <torch/csrc/inductor/aoti_package/model_package_loader.h>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <map>
#include <string>
#include <tuple>
#include <vector>

#include "common.h"
#include "errors.h"
#include "execution/canonical.h"
#include "graph/assembly.h"
#include "graph/tensors.h"
#include "host/batch.h"
#include "host/frame.h"
#include "local_node_extent.h"
#include "neighbor_list.h"

namespace deepmd::runtime {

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

std::vector<torch::Tensor> NativeSpinModel::run_model_graph(
    const GraphTensorPack& graph,
    const torch::Tensor& spin,
    const torch::Tensor& fparam,
    const torch::Tensor& aparam,
    const torch::Tensor& charge_spin,
    const void* world,
    const HaloTensors& halo) {
  auto inputs = graph_inputs(graph, spin, fparam, aparam, charge_spin);
  if (session_.program.main_halo) {
    inputs.push_back(communicator_tensor(world));
    inputs.push_back(halo.send_nodes);
    inputs.push_back(halo.swaps);
  }
  if (session_.global_count) {
    session_.global_count->append(inputs, graph.n_local);
  }
  return session_.loader->run(inputs);
}

template <typename T>
std::map<std::string, torch::Tensor> NativeSpinModel::run_graph_payload(
    const GraphTensorPack& graph,
    const std::int64_t node_count,
    const std::int64_t nloc,
    const torch::Tensor& spin,
    const std::vector<T>& fparam,
    const std::vector<T>& aparam,
    const std::vector<double>& charge_spin,
    bool atomic_virial,
    const void* world,
    const HaloTensors* halo) {
  std::map<std::string, torch::Tensor> output_map;
  const torch::Device device = graph.atype.device();
  const auto condition = session_.condition_tensor(charge_spin);
  if (session_.program.canonical) {
    const auto compact = compactCanonicalGraph(graph);
    const CanonicalInputs inputs{compact, condition, world, halo, spin, {}, {}};
    extract_outputs(output_map, session_.output_keys,
                    inputs.evaluate(session_, host_tally(atomic_virial)));
  } else {
    extract_outputs(
        output_map, session_.output_keys,
        run_model_graph(graph, spin,
                        make_fparam_tensor(fparam, session_.default_fparam,
                                           session_.dfparam, device),
                        make_aparam_tensor(aparam, nloc, node_count,
                                           session_.daparam, device),
                        condition, world, halo ? *halo : empty_halo(device)));
  }
  return output_map;
}

template <typename VALUETYPE>
void NativeSpinModel::compute(std::vector<double>& ener,
                              std::vector<VALUETYPE>& force,
                              std::vector<VALUETYPE>& force_mag,
                              std::vector<VALUETYPE>& virial,
                              AtomicOutputs<VALUETYPE> atomic,
                              const std::vector<VALUETYPE>& coord,
                              const std::vector<VALUETYPE>& spin,
                              const std::vector<int>& atype,
                              const std::vector<VALUETYPE>& box,
                              const int nghost,
                              const InputNlist& lmp_list,
                              const int& ago,
                              const std::vector<VALUETYPE>& fparam,
                              const std::vector<VALUETYPE>& aparam,
                              const std::vector<double>& charge_spin) {
  const auto& program = session_.program;
  reject_unsupported_parametric_inputs(fparam, aparam, session_.dfparam,
                                       session_.daparam);
  check_frame_box(box.size());
  session_.check_condition(charge_spin, 1);
  const auto& device = session_.device;
  check_frame_size("spin", spin.size(), atype.size() * 3);
  const bool multi_rank = (lmp_list.nprocs > 1);
  const bool exchange = multi_rank && program.main_halo;
  const auto* world = exchange ? lmp_list.world : nullptr;
  ExternalFrame<VALUETYPE> frame(coord, atype, aparam, nghost, program.ntypes,
                                 session_.daparam, exchange);
  const int nloc = frame.owned;
  const int nall_real = frame.total;

  // Domain decomposition keeps the extended local-plus-ghost node set so that
  // ghost force and magnetic force rows survive for the reverse
  // communication; a single rank folds ghosts onto their local owners, which
  // needs the LAMMPS atom map to resolve an owner.
  if (!multi_rank && frame.ghosts > 0 && !lmp_list.mapping) {
    throw deepmd_exception(
        "Single-rank inference with ghosts requires 'atom_modify map yes' "
        "or an explicit InputNlist.mapping to resolve their local owners.");
  }
  if (exchange && !world) {
    throw deepmd::deepmd_exception(
        "a model with further message-passing blocks exchanges the features "
        "of ghost atoms between the ranks of a decomposed system through "
        "their communicator, but the neighbor list carries none "
        "(InputNlist::world).");
  }

  if (nall_real == 0) {
    // A rank holding neither a real local atom nor a real ghost contributes
    // nothing, while the exported graph requires at least one node.
    return FrameOutputs::zero(atype.size(), ener, force, virial, atomic,
                              &force_mag);
  }

  // Only the geometry uses image rows on a single rank. Types and moments
  // follow the model node axis, which also includes ghosts across ranks.
  const std::int64_t node_count = multi_rank ? nall_real : nloc;
  const bool device_compact = program.canonical && device.is_cuda();
  auto moments = gather_rows(spin, frame.original, node_count, 3);
  const auto spin_tensor = cartesian_tensor(
      moments, device, program.canonical ? torch::kFloat32 : torch::kFloat64);
  if (ago == 0) {
    const auto layout = multi_rank ? SourceRows::Extended : SourceRows::Folded;
    auto topology = frame.skin(lmp_list, nghost, layout, program.reciprocal);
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
  std::optional<HaloTensors> halo;
  if (exchange) {
    halo = halo_tensors(lmp_list, frame.selected, nloc, device);
  }
  std::map<std::string, torch::Tensor> output_map;
  if (device_compact) {
    const auto graph = assembleCanonicalGraph(
        edge_index_tensor, edge_index_ext_tensor,
        cartesian_tensor(frame.coord, device),
        type_tensor(frame.types, node_count, device), node_count_tensor_,
        owned_count_tensor_, session_.pair_exclude_table, program.ntypes,
        program.rcut, atomic.virial || program.source_csr);
    const auto condition = session_.condition_tensor(charge_spin);
    const CanonicalInputs inputs{
        graph, condition, world, halo ? &*halo : nullptr, spin_tensor, {}, {}};
    extract_outputs(output_map, session_.output_keys,
                    inputs.evaluate(session_, host_tally(atomic.virial)));
  } else {
    const HostGraph model{session_.pair_exclude_host, program.ntypes,
                          program.rcut, program.edge_fp32,
                          program.source_csr || program.canonical};
    const auto graph = model.assemble(skin_topology_, frame.coord, frame.types,
                                      node_count_tensor_, owned_count_tensor_);
    output_map = run_graph_payload(graph, node_count, nloc, spin_tensor, fparam,
                                   frame.aparam, charge_spin, atomic.virial,
                                   world, halo ? &*halo : nullptr);
  }

  const FrameOutputs outputs{output_map, nloc, multi_rank};
  outputs.copy({frame.original, atype.size()}, ener, force, virial, atomic,
               &force_mag);
}

template <typename VALUETYPE>
void NativeSpinModel::compute(std::vector<double>& ener,
                              std::vector<VALUETYPE>& force,
                              std::vector<VALUETYPE>& force_mag,
                              std::vector<VALUETYPE>& virial,
                              AtomicOutputs<VALUETYPE> atomic,
                              const std::vector<VALUETYPE>& coord,
                              const std::vector<VALUETYPE>& spin,
                              const std::vector<int>& atype,
                              const std::vector<VALUETYPE>& box,
                              const std::vector<VALUETYPE>& fparam,
                              const std::vector<VALUETYPE>& aparam,
                              const std::vector<double>& charge_spin) {
  reject_unsupported_parametric_inputs(fparam, aparam, session_.dfparam,
                                       session_.daparam);
  const int nframes = frame_count(coord, atype.size());
  session_.check_condition(charge_spin, nframes);
  if (nframes == 1) {
    compute_frame(ener, force, force_mag, virial, atomic, coord, spin, atype,
                  box, fparam, aparam, charge_spin);
    return;
  }
  compute_frames(
      *this, nframes, {coord, atype, box, fparam, aparam, charge_spin, spin},
      [&](auto& out, const auto& in) {
        compute_frame(out.energy, out.force, out.magnetic, out.virial,
                      out.atomic, in.coord, in.spin, in.atype, in.box,
                      in.fparam, in.aparam, in.charge_spin);
      },
      ener, force, virial, atomic, &force_mag);
}

template <typename VALUETYPE>
void NativeSpinModel::compute_frame(std::vector<double>& ener,
                                    std::vector<VALUETYPE>& force,
                                    std::vector<VALUETYPE>& force_mag,
                                    std::vector<VALUETYPE>& virial,
                                    AtomicOutputs<VALUETYPE> atomic,
                                    const std::vector<VALUETYPE>& coord,
                                    const std::vector<VALUETYPE>& spin,
                                    const std::vector<int>& atype,
                                    const std::vector<VALUETYPE>& box,
                                    const std::vector<VALUETYPE>& fparam,
                                    const std::vector<VALUETYPE>& aparam,
                                    const std::vector<double>& charge_spin) {
  const auto& program = session_.program;
  const auto& device = session_.device;
  StandaloneFrame frame(coord, atype, box, program.ntypes, program.rcut,
                        /*ranked=*/false);
  const int nloc = frame.owned;
  std::vector<VALUETYPE> local_spin, local_aparam;
  const auto& moments = frame.local_field("spin", spin, 3, local_spin);
  const auto& params =
      frame.local_field("aparam", aparam, session_.daparam, local_aparam);
  if (!nloc) {
    check_fparam_size(fparam, session_.default_fparam, session_.dfparam);
    return FrameOutputs::zero(atype.size(), ener, force, virial, atomic,
                              &force_mag);
  }
  const HostGraph model{session_.pair_exclude_host, program.ntypes,
                        program.rcut, program.edge_fp32,
                        program.source_csr || program.canonical};
  const auto graph = frame.graph(model, device);
  const auto spin_tensor =
      torch::from_blob(const_cast<VALUETYPE*>(moments.data()), {nloc, 3},
                       c10::CppTypeToScalarType<VALUETYPE>::value)
          .to(device, program.canonical ? torch::kFloat32 : torch::kFloat64);
  const auto output_map =
      run_graph_payload(graph, nloc, nloc, spin_tensor, fparam, params,
                        charge_spin, atomic.virial);

  const FrameOutputs outputs{output_map, nloc};
  outputs.copy({frame.mapping, atype.size()}, ener, force, virial, atomic,
               &force_mag);
}

void NativeSpinModel::computew(std::vector<double>& ener,
                               std::vector<double>& force,
                               std::vector<double>& force_mag,
                               std::vector<double>& virial,
                               AtomicOutputs<double> atomic,
                               const std::vector<double>& coord,
                               const std::vector<double>& spin,
                               const std::vector<int>& atype,
                               const std::vector<double>& box,
                               const std::vector<double>& fparam,
                               const std::vector<double>& aparam,
                               const std::vector<double>& charge_spin) {
  session_.run_synchronous([&] {
    compute(ener, force, force_mag, virial, atomic, coord, spin, atype, box,
            fparam, aparam, charge_spin);
  });
}

void NativeSpinModel::computew(std::vector<double>& ener,
                               std::vector<float>& force,
                               std::vector<float>& force_mag,
                               std::vector<float>& virial,
                               AtomicOutputs<float> atomic,
                               const std::vector<float>& coord,
                               const std::vector<float>& spin,
                               const std::vector<int>& atype,
                               const std::vector<float>& box,
                               const std::vector<float>& fparam,
                               const std::vector<float>& aparam,
                               const std::vector<double>& charge_spin) {
  session_.run_synchronous([&] {
    compute(ener, force, force_mag, virial, atomic, coord, spin, atype, box,
            fparam, aparam, charge_spin);
  });
}

void NativeSpinModel::computew(std::vector<double>& ener,
                               std::vector<double>& force,
                               std::vector<double>& force_mag,
                               std::vector<double>& virial,
                               AtomicOutputs<double> atomic,
                               const std::vector<double>& coord,
                               const std::vector<double>& spin,
                               const std::vector<int>& atype,
                               const std::vector<double>& box,
                               const int nghost,
                               const InputNlist& inlist,
                               const int& ago,
                               const std::vector<double>& fparam,
                               const std::vector<double>& aparam,
                               const std::vector<double>& charge_spin) {
  session_.run_synchronous([&] {
    compute(ener, force, force_mag, virial, atomic, coord, spin, atype, box,
            nghost, inlist, ago, fparam, aparam, charge_spin);
  });
}

void NativeSpinModel::computew(std::vector<double>& ener,
                               std::vector<float>& force,
                               std::vector<float>& force_mag,
                               std::vector<float>& virial,
                               AtomicOutputs<float> atomic,
                               const std::vector<float>& coord,
                               const std::vector<float>& spin,
                               const std::vector<int>& atype,
                               const std::vector<float>& box,
                               const int nghost,
                               const InputNlist& inlist,
                               const int& ago,
                               const std::vector<float>& fparam,
                               const std::vector<float>& aparam,
                               const std::vector<double>& charge_spin) {
  session_.run_synchronous([&] {
    compute(ener, force, force_mag, virial, atomic, coord, spin, atype, box,
            nghost, inlist, ago, fparam, aparam, charge_spin);
  });
}

void NativeSpinModel::compute_canonical_graph_gpu(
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
                              request,
                              nullptr,
                              nullptr,
                              d_spin,
                              d_force_mag};
  translate_error([&] { call.submit(session_); });
}

}  // namespace deepmd::runtime
