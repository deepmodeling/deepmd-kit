// SPDX-License-Identifier: LGPL-3.0-or-later
#include "model/NativeSpinModel.h"

#include <cstdint>
#include <string>
#include <vector>

#include "common.h"
#include "errors.h"
#include "execution/halo.h"
#include "graph/assembly.h"
#include "graph/tensors.h"
#include "host/batch.h"
#include "host/frame.h"
#include "local_node_extent.h"
#include "neighbor_list.h"
#include "session/canonical.h"

namespace deepmd::runtime {

template <typename T>
Program& NativeSpinModel::prepare_graph_payload(
    std::vector<at::Tensor>& inputs,
    const GraphTensorPack& graph,
    const std::int64_t node_count,
    const std::int64_t nloc,
    const torch::Tensor& spin,
    const std::vector<T>& fparam,
    const std::vector<T>& aparam,
    const std::vector<double>& charge_spin,
    const void* world,
    const HaloTensors* halo) {
  const torch::Device device = graph.atype.device();
  const auto condition = session_.condition_tensor(charge_spin);
  inputs = graph_inputs(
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
  return session_.prepare_graph(inputs);
}

template <typename T>
void NativeSpinModel::prepare_external(ExternalDomain<T>& domain,
                                       const FrameInputs<T>& input,
                                       bool atomic_virial) {
  const auto& program = session_.program;
  const auto& device = session_.device;
  auto& frame = domain.frame;
  const int nloc = frame.owned;
  // Only the geometry uses image rows on a single rank. Types and moments
  // follow the model node axis, which also includes ghosts across ranks.
  const std::int64_t node_count = domain.nodes;
  domain.moments = gather_rows(input.spin, frame.original, node_count, 3);
  const auto spin_tensor =
      cartesian_tensor(domain.moments, device,
                       program.canonical ? torch::kFloat32 : torch::kFloat64);
  if (domain.compact) {
    const auto condition = session_.condition_tensor(input.charge_spin);
    const CanonicalInputs inputs{*domain.compact,
                                 condition,
                                 domain.world,
                                 domain.exchange.halo(),
                                 spin_tensor,
                                 {},
                                 {}};
    domain.inputs = inputs.pack(session_);
  } else {
    const HostGraph model{program, session_.pair_keep_host,
                          program.needs_source_csr(atomic_virial)};
    const auto graph = model.assemble(topology_.host, frame.coord, frame.types,
                                      topology_.nodes, topology_.local);
    domain.selected = &prepare_graph_payload(
        domain.inputs, graph, node_count, nloc, spin_tensor, input.fparam,
        frame.aparam, input.charge_spin, domain.world, domain.exchange.halo());
  }
}

template <typename T>
void NativeSpinModel::compute_frame(FrameResults<T> output,
                                    const FrameInputs<T>& input) {
  const auto& [coord, atype, box, fparam, aparam, charge_spin, spin] = input;
  const auto& program = session_.program;
  const auto& device = session_.device;
  StandaloneFrame frame(coord, atype, box, program.ntypes, program.rcut,
                        /*ranked=*/false, spin.data());
  const int nloc = frame.owned;
  std::vector<T> local_spin, local_aparam;
  const auto& moments = frame.local_field("spin", spin, 3, local_spin);
  const auto& params =
      frame.local_field("aparam", aparam, session_.daparam, local_aparam);
  if (!nloc) {
    check_fparam_size(fparam, session_.default_fparam, session_.dfparam);
    return FrameOutputs::zero(atype.size(), output);
  }
  const HostGraph model{program, session_.pair_keep_host,
                        program.needs_source_csr(output.atomic.virial)};
  const auto spin_tensor =
      torch::from_blob(const_cast<T*>(moments.data()), {nloc, 3},
                       c10::CppTypeToScalarType<T>::value)
          .to(device, program.canonical ? torch::kFloat32 : torch::kFloat64);
  EnergyOutputs values;
  if (program.canonical) {
    const auto graph = frame.graph<CanonicalGraphTensorPack>(model, device);
    const auto condition = session_.condition_tensor(charge_spin);
    const CanonicalInputs inputs{graph,       condition, nullptr, nullptr,
                                 spin_tensor, {},        {}};
    values = inputs.evaluate(session_, host_tally(output.atomic.virial));
  } else {
    std::vector<at::Tensor> inputs;
    auto& prog =
        prepare_graph_payload(inputs, frame.graph(model, device), nloc, nloc,
                              spin_tensor, fparam, params, charge_spin);
    values = session_.run_prepared(prog, inputs);
  }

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
  translate_error([&] { session_.submit_canonical(call); });
}

template class SpinModel<NativeSpinModel>;

}  // namespace deepmd::runtime
