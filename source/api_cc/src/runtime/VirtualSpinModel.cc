// SPDX-License-Identifier: LGPL-3.0-or-later
#include "VirtualSpinModel.h"

#include <map>
#include <tuple>
#include <type_traits>

#include "host.h"
#include "model_package.h"
#include "ranked.h"

namespace deepmd::runtime {

VirtualSpinModel::VirtualSpinModel(ModelPackage& package)
    : program_(package.program), device_(package.device()) {
  package.load(*this, /*single_threaded=*/false);
  package.load_spin(*this);
  package.load_comm(*this);
  package.load_condition(*this, program_.dim_chg_spin);
  virtual_scale_ = torch::tensor(program_.virtual_scale, torch::kFloat64)
                       .to(package.device());
  package.load_pair_exclusions(pair_exclude_table_);
}

VirtualSpinModel::~VirtualSpinModel() = default;

void VirtualSpinModel::set_charge_spin(const std::vector<double>& charge_spin) {
  ModelPackage::validate_condition(charge_spin, program_.dim_chg_spin,
                                   chg_spin_table_ranges_);
  default_chg_spin_ = charge_spin;
}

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
  const auto device = index.device();
  const auto dtype = program_.coord_dtype();
  // Selection uses displaced image coordinates in double precision. The
  // graph carries paired sites, while conditions and exchange use atoms.
  auto moments = gather_rows(spin, image_rows, image_rows.size(), 3);
  const auto extended_spin = cartesian_tensor(moments, device);
  StandaloneFrame* standalone = nullptr;
  if constexpr (std::is_same_v<Frame, StandaloneFrame>) {
    standalone = &frame;
  }
  const RankedGraph model{program_, pair_exclude_table_};
  auto graph = model.assemble(
      index, source_ext, cartesian_tensor(frame.coord, device),
      type_tensor(frame.types, frame.types.size(), device), count, frame.owned,
      standalone, extended_spin, virtual_scale_);
  graph.owner_index = owners;
  auto inputs = graph_inputs(
      graph, extended_spin.narrow(0, 0, count).to(dtype),
      make_fparam_tensor(fparam, default_fparam_, dfparam, device, dtype),
      extend_graph_aparam(
          make_aparam_tensor(aparam, frame.owned, daparam, device, dtype),
          count, frame.owned, daparam),
      make_chg_spin_tensor(
          charge_spin.empty() ? default_chg_spin_ : charge_spin,
          program_.dim_chg_spin, device, dtype));
  inputs.insert(inputs.end(), comm.begin(), comm.end());
  std::map<std::string, at::Tensor> outputs;
  extract_outputs(outputs, output_keys,
                  (comm.empty() ? loader : with_comm_loader)->run(inputs));
  return outputs;
}

template <typename VALUETYPE, typename ENERGYVTYPE>
void VirtualSpinModel::compute(ENERGYVTYPE& ener,
                               std::vector<VALUETYPE>& force,
                               std::vector<VALUETYPE>& force_mag,
                               std::vector<VALUETYPE>& virial,
                               std::vector<VALUETYPE>& atom_energy,
                               std::vector<VALUETYPE>& atom_virial,
                               const std::vector<VALUETYPE>& coord,
                               const std::vector<VALUETYPE>& spin,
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
  check_call_charge_spin(charge_spin, 1, program_.dim_chg_spin,
                         program_.dim_chg_spin > 0, default_chg_spin_,
                         chg_spin_table_ranges_);
  const auto& device = device_;
  check_frame_size("spin", spin.size(), atype.size() * 3);
  check_frame_box(box.size());
  const bool exchange =
      use_communication(lmp_list, program_, with_comm_loader != nullptr);
  ExternalFrame<VALUETYPE> frame(coord, atype, aparam, nghost, program_.ntypes,
                                 daparam, exchange);
  if (!frame.total && !exchange) {
    check_fparam_size(fparam, default_fparam_, dfparam);
    return FrameOutputs::zero(atype.size(), ener, force, virial, atom_energy,
                              atom_virial, atomic, &force_mag);
  }
  if (ago == 0) {
    // A message-passing layer can read an owner's features for an image.
    // The geometry and all physical derivatives retain the image index.
    std::tie(edge_index_tensor, edge_index_ext_tensor) =
        RankedGraph::upload(frame.skin(lmp_list, nghost, SourceRows::Paired),
                            device, frame.owned, frame.total);
    if (program_.reads_owner && !exchange) {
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
  outputs.copy({frame.original, atype.size()}, ener, force, virial, atom_energy,
               atom_virial, atomic, &force_mag);
}

template void VirtualSpinModel::compute<double, std::vector<ENERGYTYPE>>(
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
    const int nghost,
    const InputNlist& lmp_list,
    const int& ago,
    const std::vector<double>& fparam,
    const std::vector<double>& aparam,
    const std::vector<double>& charge_spin,
    const bool atomic);
template void VirtualSpinModel::compute<float, std::vector<ENERGYTYPE>>(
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
    const int nghost,
    const InputNlist& lmp_list,
    const int& ago,
    const std::vector<float>& fparam,
    const std::vector<float>& aparam,
    const std::vector<double>& charge_spin,
    const bool atomic);

// ============================================================================
// Standalone path: compute without pre-built neighbor list
// ============================================================================

template <typename VALUETYPE, typename ENERGYVTYPE>
void VirtualSpinModel::compute(ENERGYVTYPE& ener,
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
  check_atomic_virial(atomic, program_.do_atomic_virial);
  const int nframes = frame_count(coord, atype.size());
  check_call_charge_spin(charge_spin, nframes, program_.dim_chg_spin,
                         program_.dim_chg_spin > 0, default_chg_spin_,
                         chg_spin_table_ranges_);
  if (nframes > 1) {
    compute_frames(
        *this, nframes, {coord, atype, box, fparam, aparam, charge_spin, spin},
        [&](auto& out, const auto& in) {
          compute(out.energy, out.force, out.magnetic, out.virial,
                  out.atom_energy, out.atom_virial, in.coord, in.spin, in.atype,
                  in.box, in.fparam, in.aparam, in.charge_spin, atomic);
        },
        ener, force, virial, atom_energy, atom_virial, atomic, &force_mag);
    return;
  }
  const auto& device = device_;
  check_frame_size("spin", spin.size(), atype.size() * 3);
  StandaloneFrame frame(coord, atype, box, program_.ntypes, program_.rcut,
                        program_.bounded, spin.data(),
                        program_.virtual_scale.data());
  std::vector<VALUETYPE> local_aparam;
  const auto& params =
      frame.local_field("aparam", aparam, daparam, local_aparam);
  if (!frame.owned) {
    check_fparam_size(fparam, default_fparam_, dfparam);
    return FrameOutputs::zero(atype.size(), ener, force, virial, atom_energy,
                              atom_virial, atomic, &force_mag);
  }

  const auto [index, source_ext] = RankedGraph::upload(
      frame.skin(), device, frame.owned, frame.types.size());
  const auto owners = program_.reads_owner
                          ? torch::arange(frame.owned, index.options())
                          : at::Tensor();
  const auto output_map =
      run_graph(frame, frame.owned, frame.mapping, index, source_ext, owners,
                spin, fparam, params, charge_spin);
  const FrameOutputs outputs{output_map, frame.owned};
  outputs.copy({frame.mapping, atype.size()}, ener, force, virial, atom_energy,
               atom_virial, atomic, &force_mag);
}

template void VirtualSpinModel::compute<double, std::vector<ENERGYTYPE>>(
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
template void VirtualSpinModel::compute<float, std::vector<ENERGYTYPE>>(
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

void VirtualSpinModel::computew(std::vector<double>& ener,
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
    compute(ener, force, force_mag, virial, atom_energy, atom_virial, coord,
            spin, atype, box, fparam, aparam, charge_spin, atomic);
  });
}
void VirtualSpinModel::computew(std::vector<double>& ener,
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
    compute(ener, force, force_mag, virial, atom_energy, atom_virial, coord,
            spin, atype, box, nghost, inlist, ago, fparam, aparam, charge_spin,
            atomic);
  });
}

void VirtualSpinModel::computew(std::vector<double>& ener,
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
    compute(ener, force, force_mag, virial, atom_energy, atom_virial, coord,
            spin, atype, box, fparam, aparam, charge_spin, atomic);
  });
}
void VirtualSpinModel::computew(std::vector<double>& ener,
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
    compute(ener, force, force_mag, virial, atom_energy, atom_virial, coord,
            spin, atype, box, nghost, inlist, ago, fparam, aparam, charge_spin,
            atomic);
  });
}

}  // namespace deepmd::runtime
