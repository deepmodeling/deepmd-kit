// SPDX-License-Identifier: LGPL-3.0-or-later
#include "DeepSpinPTExpt.h"

#if defined(BUILD_PYTORCH) && BUILD_PT_EXPT_SPIN
#include <iostream>
#include <map>
#include <tuple>

#include "hostPTExpt.h"
#include "modelPTExpt.h"

using deepmd::ptexpt::check_call_charge_spin;
using deepmd::ptexpt::extract_outputs;
using deepmd::ptexpt::translate_error;

using namespace deepmd;

DeepSpinPTExpt::DeepSpinPTExpt() : inited(false) {}

DeepSpinPTExpt::DeepSpinPTExpt(const std::string& model,
                               const int& gpu_rank,
                               const std::string& file_content)
    : inited(false) {
  translate_error([&] { init(model, gpu_rank, file_content); });
}

void DeepSpinPTExpt::init(const std::string& model,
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

void DeepSpinPTExpt::load_package(ptexpt::ModelPackage& package) {
  if (package.program.spin_scheme != ptexpt::SpinScheme::Virtual) {
    throw deepmd_exception(
        "DeepSpinPTExpt requires a model with spin_scheme 'deepspin'.");
  }
  if (package.program.kind != "nlist") {
    throw deepmd_exception(
        "DeepSpinPTExpt requires a physical neighbor list program.");
  }
  package.load(*this, /*single_threaded=*/false);
  package.load_spin(*this);
  const auto scale =
      package.metadata.at("virtual_scale").get<std::vector<double>>();
  virtual_scale_ = torch::tensor(scale, torch::kFloat64);

  package.load_comm(*this);
  package.load_condition(*this, dchgspin);
  inited = true;
}

DeepSpinPTExpt::~DeepSpinPTExpt() {}

void DeepSpinPTExpt::set_charge_spin(const std::vector<double>& charge_spin) {
  assert(inited);
  ptexpt::ModelPackage::validate_condition(charge_spin, dchgspin,
                                           chg_spin_table_ranges_);
  default_chg_spin_ = charge_spin;
}

template <typename VALUETYPE, typename ENERGYVTYPE>
void DeepSpinPTExpt::compute(ENERGYVTYPE& ener,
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
  ptexpt::check_atomic_virial(atomic, do_atomic_virial);
  check_call_charge_spin(charge_spin, 1, dchgspin, dchgspin > 0,
                         default_chg_spin_, chg_spin_table_ranges_);
  const auto device = gpu_enabled ? torch::Device(torch::kCUDA, gpu_id)
                                  : torch::Device(torch::kCPU);
  ptexpt::check_frame_size("spin", spin.size(), atype.size() * 3);
  ptexpt::check_frame_box(box.size());
  ptexpt::ExternalFrame<VALUETYPE> frame(coord, atype, aparam, nghost, ntypes,
                                         daparam);
  const bool exchange = ptexpt::use_communication(
      lmp_list, frame.ghosts, has_message_passing_, false, has_comm_artifact_,
      with_comm_loader != nullptr);
  if (!frame.total && !exchange) {
    ptexpt::check_fparam_size(fparam, default_fparam_, dfparam);
    return ptexpt::FrameOutputs::zero(atype.size(), ener, force, virial,
                                      atom_energy, atom_virial, atomic,
                                      &force_mag);
  }
  frame.pad_empty_partition(daparam);
  if (ago == 0) {
    std::vector<std::int64_t> owners;
    frame.rebuild(nlist_data, lmp_list, nghost, owners,
                  has_message_passing_ && !exchange);
    std::tie(mapping_tensor, firstneigh_tensor) = ptexpt::dense_topology(
        nlist_data.jlist, owners, nnei, device, frame.phantoms);
  }

  ptexpt::Communication comm;
  if (exchange) {
    comm.prepare(lmp_list, frame.owned, frame.ghosts, &frame.selected,
                 frame.phantoms);
  }
  auto moments = ptexpt::gather_rows(spin, frame.original,
                                     frame.original.size(), 3, frame.phantoms);
  const auto values = ptexpt::run_dense(
      exchange ? *with_comm_loader : *loader,
      ptexpt::cartesian_tensor(frame.coord, device),
      ptexpt::type_tensor(frame.types, frame.total, device),
      ptexpt::cartesian_tensor(moments, device), firstneigh_tensor,
      mapping_tensor, {}, ntypes,
      ptexpt::make_fparam_tensor(fparam, default_fparam_, dfparam, device),
      ptexpt::make_aparam_tensor(frame.aparam, frame.owned, daparam, device),
      ptexpt::make_chg_spin_tensor(
          charge_spin.empty() ? default_chg_spin_ : charge_spin, dchgspin,
          device),
      comm.tensors);
  std::map<std::string, torch::Tensor> output_map;
  extract_outputs(output_map, output_keys, values);
  const ptexpt::FrameOutputs outputs{output_map, frame.owned, false};
  outputs.copy({frame.original, frame.selected.size(), frame.phantoms, false},
               ener, force, virial, atom_energy, atom_virial, atomic,
               &force_mag);
}

template void DeepSpinPTExpt::compute<double, std::vector<ENERGYTYPE>>(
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
template void DeepSpinPTExpt::compute<float, std::vector<ENERGYTYPE>>(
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
void DeepSpinPTExpt::compute(ENERGYVTYPE& ener,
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
  ptexpt::check_atomic_virial(atomic, do_atomic_virial);
  const int nframes = ptexpt::frame_count(coord, atype.size());
  check_call_charge_spin(charge_spin, nframes, dchgspin, dchgspin > 0,
                         default_chg_spin_, chg_spin_table_ranges_);
  if (nframes > 1) {
    ptexpt::compute_frames(
        *this, nframes, {coord, atype, box, fparam, aparam, charge_spin, spin},
        [&](auto& out, const auto& in) {
          compute(out.energy, out.force, out.magnetic, out.virial,
                  out.atom_energy, out.atom_virial, in.coord, in.spin, in.atype,
                  in.box, in.fparam, in.aparam, in.charge_spin, atomic);
        },
        ener, force, virial, atom_energy, atom_virial, atomic, &force_mag);
    return;
  }
  const auto device = gpu_enabled ? torch::Device(torch::kCUDA, gpu_id)
                                  : torch::Device(torch::kCPU);
  ptexpt::check_frame_size("spin", spin.size(), atype.size() * 3);
  ptexpt::StandaloneFrame frame(coord, atype, box, ntypes, rcut, spin.data(),
                                virtual_scale_.const_data_ptr<double>());
  std::vector<VALUETYPE> local_aparam;
  const auto& params =
      frame.local_field("aparam", aparam, daparam, local_aparam);
  if (!frame.owned) {
    ptexpt::check_fparam_size(fparam, default_fparam_, dfparam);
    return ptexpt::FrameOutputs::zero(atype.size(), ener, force, virial,
                                      atom_energy, atom_virial, atomic,
                                      &force_mag);
  }
  auto moments =
      ptexpt::gather_rows(spin, frame.mapping, frame.mapping.size(), 3);
  const auto [mapping, neighbors] =
      ptexpt::dense_topology(frame.neighbors, frame.owners, nnei, device);
  const auto values = ptexpt::run_dense(
      *loader, ptexpt::cartesian_tensor(frame.coord, device),
      ptexpt::type_tensor(frame.types, frame.types.size(), device),
      ptexpt::cartesian_tensor(moments, device), neighbors, mapping, {}, ntypes,
      ptexpt::make_fparam_tensor(fparam, default_fparam_, dfparam, device),
      ptexpt::make_aparam_tensor(params, frame.owned, daparam, device),
      ptexpt::make_chg_spin_tensor(
          charge_spin.empty() ? default_chg_spin_ : charge_spin, dchgspin,
          device));
  std::map<std::string, torch::Tensor> output_map;
  extract_outputs(output_map, output_keys, values);
  const ptexpt::FrameOutputs outputs{output_map, frame.owned, false};
  outputs.copy({frame.mapping, atype.size(), 0, true}, ener, force, virial,
               atom_energy, atom_virial, atomic, &force_mag);
}

template void DeepSpinPTExpt::compute<double, std::vector<ENERGYTYPE>>(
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
template void DeepSpinPTExpt::compute<float, std::vector<ENERGYTYPE>>(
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

void DeepSpinPTExpt::get_type_map(std::string& type_map_str) {
  type_map_str.clear();
  for (const auto& t : type_map) {
    if (!type_map_str.empty()) {
      type_map_str += " ";
    }
    type_map_str += t;
  }
}

// forward to template method
void DeepSpinPTExpt::computew(std::vector<double>& ener,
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
  translate_error([&] {
    compute(ener, force, force_mag, virial, atom_energy, atom_virial, coord,
            spin, atype, box, fparam, aparam, {}, atomic);
  });
}
void DeepSpinPTExpt::computew(std::vector<double>& ener,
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
  translate_error([&] {
    compute(ener, force, force_mag, virial, atom_energy, atom_virial, coord,
            spin, atype, box, fparam, aparam, {}, atomic);
  });
}
void DeepSpinPTExpt::computew(std::vector<double>& ener,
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
  translate_error([&] {
    compute(ener, force, force_mag, virial, atom_energy, atom_virial, coord,
            spin, atype, box, nghost, inlist, ago, fparam, aparam, {}, atomic);
  });
}
void DeepSpinPTExpt::computew(std::vector<double>& ener,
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
  translate_error([&] {
    compute(ener, force, force_mag, virial, atom_energy, atom_virial, coord,
            spin, atype, box, nghost, inlist, ago, fparam, aparam, {}, atomic);
  });
}

// forward to template method (runtime charge_spin)
void DeepSpinPTExpt::computew(std::vector<double>& ener,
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
void DeepSpinPTExpt::computew(std::vector<double>& ener,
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

// forward to template method (runtime charge_spin)
void DeepSpinPTExpt::computew(std::vector<double>& ener,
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
void DeepSpinPTExpt::computew(std::vector<double>& ener,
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

#endif
