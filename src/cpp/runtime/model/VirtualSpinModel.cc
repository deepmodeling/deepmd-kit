// SPDX-License-Identifier: LGPL-3.0-or-later
#include "model/VirtualSpinModel.h"

#include "execution/halo.h"
#include "graph/ranked.h"
#include "host/batch.h"
#include "host/frame.h"

namespace deepmd::runtime {

VirtualSpinModel::VirtualSpinModel(ModelPackage& package)
    : SpinModel(package),
      virtual_scale_(
          torch::tensor(session_.program.virtual_scale, torch::kFloat64)
              .to(session_.device)) {}

template <typename Frame, typename T>
EnergyOutputs VirtualSpinModel::run_graph(
    Frame& frame,
    int count,
    const std::vector<int>& image_rows,
    const at::Tensor& index,
    const at::Tensor& source_ext,
    const at::Tensor& owners,
    const FrameInputs<T>& input,
    const std::vector<T>& aparam,
    const std::vector<at::Tensor>& comm,
    const std::vector<std::int64_t>* shift_rank) {
  const auto& program = session_.program;
  const auto device = index.device();
  const auto dtype = program.coord_dtype();
  // Selection uses displaced image coordinates in double precision. The
  // graph carries paired sites, while conditions and exchange use atoms.
  auto moments = gather_rows(input.spin, image_rows, image_rows.size(), 3);
  const auto extended_spin = cartesian_tensor(moments, device);
  const RankedGraph model{program, session_.pair_exclude_table};
  auto graph = model.assemble(
      index, source_ext, cartesian_tensor(frame.coord, device),
      type_tensor(frame.types, frame.types.size(), device), count, frame.owned,
      shift_rank, extended_spin, virtual_scale_);
  graph.owner_index = owners;
  auto inputs = graph_inputs(
      graph, {extended_spin.narrow(0, 0, count).to(dtype),
              make_fparam_tensor(input.fparam, session_.default_fparam,
                                 session_.dfparam, device, dtype),
              make_aparam_tensor(aparam, frame.owned, count, session_.daparam,
                                 device, dtype),
              session_.condition_tensor(input.charge_spin)});
  return session_.run_graph(inputs, comm);
}

template <typename T>
void VirtualSpinModel::compute_external(FrameResults<T> output,
                                        const FrameInputs<T>& input,
                                        int nghost,
                                        const InputNlist& list,
                                        int ago) {
  const auto& program = session_.program;
  const auto& device = session_.device;
  const bool exchange = session_.host_exchange(list);
  ExternalFrame<T> frame(input.coord, input.atype, input.aparam, nghost,
                         program.ntypes, session_.daparam, exchange);
  Communication comm;
  prepare_domain(exchange ? list.world : nullptr, frame.finite, false, [&] {
    if (exchange) {
      session_.check_exchange(list);
      comm.prepare(list, frame.owned, frame.ghosts, &frame.selected, nghost);
    }
    topology_.prepare(frame, list, nghost, ago, program, device, exchange);
  });
  if (!frame.total && !exchange) {
    check_fparam_size(input.fparam, session_.default_fparam, session_.dfparam);
    return FrameOutputs::zero(input.atype.size(), output);
  }
  const auto values = run_graph(
      frame, frame.total, frame.original, topology_.index, topology_.images,
      topology_.owners, input, frame.aparam, comm.inputs(), nullptr);
  const FrameOutputs outputs{values, frame.owned, frame.total};
  outputs.copy({frame.original, input.atype.size()}, output);
}

template <typename T>
void VirtualSpinModel::compute_frame(FrameResults<T> output,
                                     const FrameInputs<T>& input) {
  const auto& [coord, atype, box, fparam, aparam, charge_spin, spin] = input;
  const auto& program = session_.program;
  const auto& device = session_.device;
  check_frame_size("spin", spin.size(), atype.size() * 3);
  StandaloneFrame frame(coord, atype, box, program.ntypes, program.rcut,
                        program.bounded, spin.data(),
                        program.virtual_scale.data());
  std::vector<T> local_aparam;
  const auto& params =
      frame.local_field("aparam", aparam, session_.daparam, local_aparam);
  if (!frame.owned) {
    check_fparam_size(fparam, session_.default_fparam, session_.dfparam);
    return FrameOutputs::zero(atype.size(), output);
  }

  const auto [index, source_ext] = RankedGraph::upload(
      frame.skin(), device, frame.owned, frame.types.size());
  const auto owners = program.reads_owner
                          ? torch::arange(frame.owned, index.options())
                          : at::Tensor();
  const auto values =
      run_graph(frame, frame.owned, frame.mapping, index, source_ext, owners,
                input, params, {}, &frame.shift_rank);
  const FrameOutputs outputs{values, frame.owned, frame.owned};
  outputs.copy({frame.mapping, atype.size()}, output);
}

template class SpinModel<VirtualSpinModel>;

}  // namespace deepmd::runtime
