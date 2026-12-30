// SPDX-License-Identifier: LGPL-3.0-or-later
#include "model/NativeSpinModel.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "common.h"
#include "errors.h"
#include "execution/canonical.h"
#include "execution/halo.h"
#include "graph/assembly.h"
#include "graph/tensors.h"
#include "host/batch.h"
#include "host/frame.h"
#include "local_node_extent.h"
#include "neighbor_list.h"

namespace deepmd::runtime {

template <typename T>
EnergyOutputs NativeSpinModel::run_graph_payload(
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
  const torch::Device device = graph.atype.device();
  const auto condition = session_.condition_tensor(charge_spin);
  if (session_.program.canonical) {
    const auto compact = compactCanonicalGraph(graph);
    const CanonicalInputs inputs{compact, condition, world, halo, spin, {}, {}};
    return inputs.evaluate(session_, host_tally(atomic_virial));
  }
  auto inputs = graph_inputs(
      graph,
      {spin,
       make_fparam_tensor(fparam, session_.default_fparam, session_.dfparam,
                          device),
       make_aparam_tensor(aparam, nloc, node_count, session_.daparam, device),
       condition});
  if (session_.program.main_halo) {
    const auto& exchange = halo ? *halo : empty_halo(device);
    inputs.push_back(communicator_tensor(world));
    inputs.push_back(exchange.send_nodes);
    inputs.push_back(exchange.swaps);
  }
  return session_.run_graph(inputs);
}

template <typename T>
void NativeSpinModel::compute_external(FrameResults<T> output,
                                       const FrameInputs<T>& input,
                                       int nghost,
                                       const InputNlist& list,
                                       int ago) {
  const auto& [coord, atype, box, fparam, aparam, charge_spin, spin] = input;
  const auto& program = session_.program;
  const auto& device = session_.device;
  const bool multi_rank = list.nprocs > 1;
  if (session_.host_exchange(list)) {
    throw deepmd_exception(
        "Native-spin inference requires main-halo feature exchange.");
  }
  const bool exchange = multi_rank && program.main_halo;
  const auto* world = exchange ? list.world : nullptr;
  ExternalFrame<T> frame(coord, atype, aparam, nghost, program.ntypes,
                         session_.daparam, exchange);
  const int nloc = frame.owned;
  const int nall_real = frame.total;

  check_fparam_size(fparam, session_.default_fparam, session_.dfparam);
  std::optional<HaloTensors> halo;
  prepare_domain(world, frame.finite, false, [&] {
    if (exchange && nall_real) {
      halo = halo_tensors(list, frame.selected, nloc, nghost, device);
    }
    topology_.prepare(frame, list, nghost, ago, program, device, exchange);
  });
  if (nall_real == 0) {
    // A rank holding neither a real local atom nor a real ghost contributes
    // nothing, while the exported graph requires at least one node.
    return FrameOutputs::zero(atype.size(), output);
  }

  // Only the geometry uses image rows on a single rank. Types and moments
  // follow the model node axis, which also includes ghosts across ranks.
  const std::int64_t node_count = multi_rank ? nall_real : nloc;
  const bool device_compact = program.canonical && device.is_cuda();
  auto moments = gather_rows(spin, frame.original, node_count, 3);
  const auto spin_tensor = cartesian_tensor(
      moments, device, program.canonical ? torch::kFloat32 : torch::kFloat64);
  EnergyOutputs values;
  if (device_compact) {
    const auto graph = assembleCanonicalGraph(
        topology_.index, topology_.images,
        cartesian_tensor(frame.coord, device),
        type_tensor(frame.types, node_count, device), topology_.nodes,
        topology_.local, session_.pair_exclude_table, program.ntypes,
        program.rcut, program.needs_source_csr(output.atomic.virial));
    const auto condition = session_.condition_tensor(charge_spin);
    const CanonicalInputs inputs{
        graph, condition, world, halo ? &*halo : nullptr, spin_tensor, {}, {}};
    values = inputs.evaluate(session_, host_tally(output.atomic.virial));
  } else {
    const HostGraph model{program, session_.pair_exclude_host,
                          program.needs_source_csr(output.atomic.virial)};
    const auto graph = model.assemble(topology_.host, frame.coord, frame.types,
                                      topology_.nodes, topology_.local);
    values = run_graph_payload(graph, node_count, nloc, spin_tensor, fparam,
                               frame.aparam, charge_spin, output.atomic.virial,
                               world, halo ? &*halo : nullptr);
  }

  const FrameOutputs outputs{values, nloc, node_count, multi_rank};
  outputs.copy({frame.original, atype.size()}, output);
}

template <typename T>
void NativeSpinModel::compute_frame(FrameResults<T> output,
                                    const FrameInputs<T>& input) {
  const auto& [coord, atype, box, fparam, aparam, charge_spin, spin] = input;
  const auto& program = session_.program;
  const auto& device = session_.device;
  StandaloneFrame frame(coord, atype, box, program.ntypes, program.rcut,
                        /*ranked=*/false);
  const int nloc = frame.owned;
  std::vector<T> local_spin, local_aparam;
  const auto& moments = frame.local_field("spin", spin, 3, local_spin);
  const auto& params =
      frame.local_field("aparam", aparam, session_.daparam, local_aparam);
  if (!nloc) {
    check_fparam_size(fparam, session_.default_fparam, session_.dfparam);
    return FrameOutputs::zero(atype.size(), output);
  }
  const HostGraph model{program, session_.pair_exclude_host,
                        program.needs_source_csr(output.atomic.virial)};
  const auto graph = frame.graph(model, device);
  const auto spin_tensor =
      torch::from_blob(const_cast<T*>(moments.data()), {nloc, 3},
                       c10::CppTypeToScalarType<T>::value)
          .to(device, program.canonical ? torch::kFloat32 : torch::kFloat64);
  const auto values =
      run_graph_payload(graph, nloc, nloc, spin_tensor, fparam, params,
                        charge_spin, output.atomic.virial);

  const FrameOutputs outputs{values, nloc, nloc};
  outputs.copy({frame.mapping, atype.size()}, output);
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
  const CanonicalRequest call{
      {d_atype, d_source, index_width, d_edge_vec, d_destination_row_ptr,
       d_source_row_ptr, d_source_order, nloc, nall_nodes, edge_storage,
       d_spin},
      {d_atom_energy, d_force, d_virial, d_atom_virial, d_force_mag},
      {world, halo, stream, request}};
  translate_error([&] { call.submit(session_); });
}

template class SpinModel<NativeSpinModel>;

}  // namespace deepmd::runtime
