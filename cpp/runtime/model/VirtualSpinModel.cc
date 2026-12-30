// SPDX-License-Identifier: LGPL-3.0-or-later
#include "model/VirtualSpinModel.h"

#include <map>
#include <tuple>
#include <type_traits>

#include "execution/halo.h"
#include "graph/ranked.h"
#include "host/batch.h"
#include "host/frame.h"

namespace deepmd::runtime {

VirtualSpinModel::VirtualSpinModel(ModelPackage& package)
    : EnergyModel(package),
      virtual_scale_(
          torch::tensor(session_.program.virtual_scale, torch::kFloat64)
              .to(session_.device)) {}

template <typename Frame, typename T>
std::map<std::string, at::Tensor> VirtualSpinModel::run_graph(
    Frame& frame,
    int count,
    const std::vector<int>& image_rows,
    const at::Tensor& index,
    const at::Tensor& source_ext,
    const at::Tensor& owners,
    const std::vector<T>& spin,
    const std::vector<T>& fparam,
    const std::vector<T>& aparam,
    const std::vector<double>& charge_spin,
    const std::vector<at::Tensor>& comm) {
  const auto& program = session_.program;
  const auto device = index.device();
  const auto dtype = program.coord_dtype();
  // Selection uses displaced image coordinates in double precision. The
  // graph carries paired sites, while conditions and exchange use atoms.
  auto moments = gather_rows(spin, image_rows, image_rows.size(), 3);
  const auto extended_spin = cartesian_tensor(moments, device);
  StandaloneFrame* standalone = nullptr;
  if constexpr (std::is_same_v<Frame, StandaloneFrame>) {
    standalone = &frame;
  }
  const RankedGraph model{program, session_.pair_exclude_table};
  auto graph = model.assemble(
      index, source_ext, cartesian_tensor(frame.coord, device),
      type_tensor(frame.types, frame.types.size(), device), count, frame.owned,
      standalone, extended_spin, virtual_scale_);
  graph.owner_index = owners;
  auto inputs =
      graph_inputs(graph, extended_spin.narrow(0, 0, count).to(dtype),
                   make_fparam_tensor(fparam, session_.default_fparam,
                                      session_.dfparam, device, dtype),
                   make_aparam_tensor(aparam, frame.owned, count,
                                      session_.daparam, device, dtype),
                   session_.condition_tensor(charge_spin));
  inputs.insert(inputs.end(), comm.begin(), comm.end());
  std::map<std::string, at::Tensor> outputs;
  const auto& loader =
      comm.empty() ? session_.loader : session_.with_comm_loader;
  extract_outputs(outputs, session_.output_keys, loader->run(inputs));
  return outputs;
}

template <typename VALUETYPE>
void VirtualSpinModel::compute(std::vector<double>& ener,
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
  check_atomic_virial(atomic.virial, program.do_atomic_virial);
  session_.check_condition(charge_spin, 1);
  const auto& device = session_.device;
  check_frame_size("spin", spin.size(), atype.size() * 3);
  check_frame_box(box.size());
  const bool exchange = session_.use_communication(lmp_list);
  ExternalFrame<VALUETYPE> frame(coord, atype, aparam, nghost, program.ntypes,
                                 session_.daparam, exchange);
  if (!frame.total && !exchange) {
    check_fparam_size(fparam, session_.default_fparam, session_.dfparam);
    return FrameOutputs::zero(atype.size(), ener, force, virial, atomic,
                              &force_mag);
  }
  if (ago == 0) {
    // A message-passing layer can read an owner's features for an image.
    // The geometry and all physical derivatives retain the image index.
    std::tie(edge_index_tensor, edge_index_ext_tensor) =
        RankedGraph::upload(frame.skin(lmp_list, nghost, SourceRows::Paired),
                            device, frame.owned, frame.total);
    if (program.reads_owner && !exchange) {
      owner_tensor_ = frame.owner_index(lmp_list, device);
    }
  }

  Communication comm;
  if (exchange) {
    comm.prepare(lmp_list, frame.owned, frame.ghosts, &frame.selected);
  }
  const auto output_map =
      run_graph(frame, frame.total, frame.original, edge_index_tensor,
                edge_index_ext_tensor, exchange ? at::Tensor() : owner_tensor_,
                spin, fparam, frame.aparam, charge_spin, comm.tensors);
  const FrameOutputs outputs{output_map, frame.owned};
  outputs.copy({frame.original, atype.size()}, ener, force, virial, atomic,
               &force_mag);
}

template <typename VALUETYPE>
void VirtualSpinModel::compute(std::vector<double>& ener,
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
  check_atomic_virial(atomic.virial, program.do_atomic_virial);
  const int nframes = frame_count(coord, atype.size());
  session_.check_condition(charge_spin, nframes);
  if (nframes > 1) {
    compute_frames(
        *this, nframes, {coord, atype, box, fparam, aparam, charge_spin, spin},
        [&](auto& out, const auto& in) {
          compute(out.energy, out.force, out.magnetic, out.virial, out.atomic,
                  in.coord, in.spin, in.atype, in.box, in.fparam, in.aparam,
                  in.charge_spin);
        },
        ener, force, virial, atomic, &force_mag);
    return;
  }
  const auto& device = session_.device;
  check_frame_size("spin", spin.size(), atype.size() * 3);
  StandaloneFrame frame(coord, atype, box, program.ntypes, program.rcut,
                        program.bounded, spin.data(),
                        program.virtual_scale.data());
  std::vector<VALUETYPE> local_aparam;
  const auto& params =
      frame.local_field("aparam", aparam, session_.daparam, local_aparam);
  if (!frame.owned) {
    check_fparam_size(fparam, session_.default_fparam, session_.dfparam);
    return FrameOutputs::zero(atype.size(), ener, force, virial, atomic,
                              &force_mag);
  }

  const auto [index, source_ext] = RankedGraph::upload(
      frame.skin(), device, frame.owned, frame.types.size());
  const auto owners = program.reads_owner
                          ? torch::arange(frame.owned, index.options())
                          : at::Tensor();
  const auto output_map =
      run_graph(frame, frame.owned, frame.mapping, index, source_ext, owners,
                spin, fparam, params, charge_spin);
  const FrameOutputs outputs{output_map, frame.owned};
  outputs.copy({frame.mapping, atype.size()}, ener, force, virial, atomic,
               &force_mag);
}

void VirtualSpinModel::computew(std::vector<double>& ener,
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
void VirtualSpinModel::computew(std::vector<double>& ener,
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

void VirtualSpinModel::computew(std::vector<double>& ener,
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
void VirtualSpinModel::computew(std::vector<double>& ener,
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

}  // namespace deepmd::runtime
