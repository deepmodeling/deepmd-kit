// SPDX-License-Identifier: LGPL-3.0-or-later
#include "DeepSpin.h"

#include "Runtime.h"
#include "common.h"

using namespace deepmd;

DeepSpin::DeepSpin() = default;

DeepSpin::DeepSpin(const std::string& model,
                   const int& gpu_rank,
                   const std::string& file_content) {
  init(model, gpu_rank, file_content);
}

DeepSpin::~DeepSpin() = default;

DeepSpinBackend& DeepSpin::model() const {
  return typed_backend<DeepSpinBackend>();
}

void DeepSpin::init(const std::string& model,
                    const int& gpu_rank,
                    const std::string& file_content) {
  if (dpbase) {
    std::cerr << "WARNING: The model is already initialized. "
                 "Ignoring this call to init.\n";
    return;
  }
  dpbase = model_runtime(model, file_content).load_spin(model, gpu_rank);
}

template void DeepSpin::compute<double>(ENERGYTYPE&,
                                        std::vector<double>&,
                                        std::vector<double>&,
                                        std::vector<double>&,
                                        const std::vector<double>&,
                                        const std::vector<double>&,
                                        const std::vector<int>&,
                                        const std::vector<double>&,
                                        const std::vector<double>&,
                                        const std::vector<double>&,
                                        const std::vector<double>&);

template void DeepSpin::compute<float>(ENERGYTYPE&,
                                       std::vector<float>&,
                                       std::vector<float>&,
                                       std::vector<float>&,
                                       const std::vector<float>&,
                                       const std::vector<float>&,
                                       const std::vector<int>&,
                                       const std::vector<float>&,
                                       const std::vector<float>&,
                                       const std::vector<float>&,
                                       const std::vector<double>&);

template void DeepSpin::compute<double>(std::vector<ENERGYTYPE>&,
                                        std::vector<double>&,
                                        std::vector<double>&,
                                        std::vector<double>&,
                                        const std::vector<double>&,
                                        const std::vector<double>&,
                                        const std::vector<int>&,
                                        const std::vector<double>&,
                                        const std::vector<double>&,
                                        const std::vector<double>&,
                                        const std::vector<double>&);

template void DeepSpin::compute<float>(std::vector<ENERGYTYPE>&,
                                       std::vector<float>&,
                                       std::vector<float>&,
                                       std::vector<float>&,
                                       const std::vector<float>&,
                                       const std::vector<float>&,
                                       const std::vector<int>&,
                                       const std::vector<float>&,
                                       const std::vector<float>&,
                                       const std::vector<float>&,
                                       const std::vector<double>&);

template void DeepSpin::compute<double>(ENERGYTYPE&,
                                        std::vector<double>&,
                                        std::vector<double>&,
                                        std::vector<double>&,
                                        const std::vector<double>&,
                                        const std::vector<double>&,
                                        const std::vector<int>&,
                                        const std::vector<double>&,
                                        const int,
                                        const InputNlist&,
                                        const int&,
                                        const std::vector<double>&,
                                        const std::vector<double>&,
                                        const std::vector<double>&);

template void DeepSpin::compute<float>(ENERGYTYPE&,
                                       std::vector<float>&,
                                       std::vector<float>&,
                                       std::vector<float>&,
                                       const std::vector<float>&,
                                       const std::vector<float>&,
                                       const std::vector<int>&,
                                       const std::vector<float>&,
                                       const int,
                                       const InputNlist&,
                                       const int&,
                                       const std::vector<float>&,
                                       const std::vector<float>&,
                                       const std::vector<double>&);

template void DeepSpin::compute<double>(std::vector<ENERGYTYPE>&,
                                        std::vector<double>&,
                                        std::vector<double>&,
                                        std::vector<double>&,
                                        const std::vector<double>&,
                                        const std::vector<double>&,
                                        const std::vector<int>&,
                                        const std::vector<double>&,
                                        const int,
                                        const InputNlist&,
                                        const int&,
                                        const std::vector<double>&,
                                        const std::vector<double>&,
                                        const std::vector<double>&);

template void DeepSpin::compute<float>(std::vector<ENERGYTYPE>&,
                                       std::vector<float>&,
                                       std::vector<float>&,
                                       std::vector<float>&,
                                       const std::vector<float>&,
                                       const std::vector<float>&,
                                       const std::vector<int>&,
                                       const std::vector<float>&,
                                       const int,
                                       const InputNlist&,
                                       const int&,
                                       const std::vector<float>&,
                                       const std::vector<float>&,
                                       const std::vector<double>&);

template void DeepSpin::compute<double>(ENERGYTYPE&,
                                        std::vector<double>&,
                                        std::vector<double>&,
                                        std::vector<double>&,
                                        std::vector<double>&,
                                        std::vector<double>&,
                                        const std::vector<double>&,
                                        const std::vector<double>&,
                                        const std::vector<int>&,
                                        const std::vector<double>&,
                                        const std::vector<double>&,
                                        const std::vector<double>&,
                                        const std::vector<double>&);

template void DeepSpin::compute<float>(ENERGYTYPE&,
                                       std::vector<float>&,
                                       std::vector<float>&,
                                       std::vector<float>&,
                                       std::vector<float>&,
                                       std::vector<float>&,
                                       const std::vector<float>&,
                                       const std::vector<float>&,
                                       const std::vector<int>&,
                                       const std::vector<float>&,
                                       const std::vector<float>&,
                                       const std::vector<float>&,
                                       const std::vector<double>&);

template void DeepSpin::compute<double>(std::vector<ENERGYTYPE>&,
                                        std::vector<double>&,
                                        std::vector<double>&,
                                        std::vector<double>&,
                                        std::vector<double>&,
                                        std::vector<double>&,
                                        const std::vector<double>&,
                                        const std::vector<double>&,
                                        const std::vector<int>&,
                                        const std::vector<double>&,
                                        const std::vector<double>&,
                                        const std::vector<double>&,
                                        const std::vector<double>&);

template void DeepSpin::compute<float>(std::vector<ENERGYTYPE>&,
                                       std::vector<float>&,
                                       std::vector<float>&,
                                       std::vector<float>&,
                                       std::vector<float>&,
                                       std::vector<float>&,
                                       const std::vector<float>&,
                                       const std::vector<float>&,
                                       const std::vector<int>&,
                                       const std::vector<float>&,
                                       const std::vector<float>&,
                                       const std::vector<float>&,
                                       const std::vector<double>&);

template void DeepSpin::compute<double>(ENERGYTYPE&,
                                        std::vector<double>&,
                                        std::vector<double>&,
                                        std::vector<double>&,
                                        std::vector<double>&,
                                        std::vector<double>&,
                                        const std::vector<double>&,
                                        const std::vector<double>&,
                                        const std::vector<int>&,
                                        const std::vector<double>&,
                                        const int,
                                        const InputNlist&,
                                        const int&,
                                        const std::vector<double>&,
                                        const std::vector<double>&,
                                        const std::vector<double>&);

template void DeepSpin::compute<float>(ENERGYTYPE&,
                                       std::vector<float>&,
                                       std::vector<float>&,
                                       std::vector<float>&,
                                       std::vector<float>&,
                                       std::vector<float>&,
                                       const std::vector<float>&,
                                       const std::vector<float>&,
                                       const std::vector<int>&,
                                       const std::vector<float>&,
                                       const int,
                                       const InputNlist&,
                                       const int&,
                                       const std::vector<float>&,
                                       const std::vector<float>&,
                                       const std::vector<double>&);

template void DeepSpin::compute<double>(std::vector<ENERGYTYPE>&,
                                        std::vector<double>&,
                                        std::vector<double>&,
                                        std::vector<double>&,
                                        std::vector<double>&,
                                        std::vector<double>&,
                                        const std::vector<double>&,
                                        const std::vector<double>&,
                                        const std::vector<int>&,
                                        const std::vector<double>&,
                                        const int,
                                        const InputNlist&,
                                        const int&,
                                        const std::vector<double>&,
                                        const std::vector<double>&,
                                        const std::vector<double>&);

template void DeepSpin::compute<float>(std::vector<ENERGYTYPE>&,
                                       std::vector<float>&,
                                       std::vector<float>&,
                                       std::vector<float>&,
                                       std::vector<float>&,
                                       std::vector<float>&,
                                       const std::vector<float>&,
                                       const std::vector<float>&,
                                       const std::vector<int>&,
                                       const std::vector<float>&,
                                       const int,
                                       const InputNlist&,
                                       const int&,
                                       const std::vector<float>&,
                                       const std::vector<float>&,
                                       const std::vector<double>&);

int DeepSpin::dim_chg_spin() const { return model().dim_chg_spin(); }

void DeepSpin::set_charge_spin(const std::vector<double>& charge_spin) {
  model().set_charge_spin(charge_spin);
}

std::vector<bool> DeepSpin::get_use_spin() const {
  if (!dpbase) {
    return {};
  }
  return model().get_use_spin();
}

void DeepSpinBackend::compute_canonical_graph_gpu(double*,
                                                  double*,
                                                  double*,
                                                  double*,
                                                  double*,
                                                  const std::int64_t*,
                                                  const void*,
                                                  DP_CanonicalIndexWidth,
                                                  const float*,
                                                  const std::int64_t*,
                                                  const std::int64_t*,
                                                  const std::int64_t*,
                                                  const float*,
                                                  void*,
                                                  const DP_HaloExchange*,
                                                  const std::int64_t,
                                                  const std::int64_t,
                                                  const std::int64_t,
                                                  void*,
                                                  const DP_CanonicalStep*) {
  throw deepmd::deepmd_exception(
      "Compact canonical spin inference requires a native-spin model.");
}

bool DeepSpinBackend::uses_canonical_graph_inference() const { return false; }

bool DeepSpinBackend::canonical_graph_requires_source_csr() const {
  return false;
}

bool DeepSpinBackend::canonical_graph_requires_halo() const { return false; }

bool DeepSpinBackend::uses_native_spin_scheme() const { return false; }

void DeepSpin::compute_canonical_graph_gpu(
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
    void* stream) {
  compute_canonical_graph_gpu(
      d_atom_energy, d_force, d_force_mag, d_virial, d_atom_virial, d_atype,
      d_source, index_width, d_edge_vec, d_destination_row_ptr,
      d_source_row_ptr, d_source_order, d_spin, world, halo, nloc, nall_nodes,
      edge_storage, stream, nullptr);
}

void DeepSpin::compute_canonical_graph_gpu(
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
    const DP_CanonicalStep* step) {
  model().compute_canonical_graph_gpu(
      d_atom_energy, d_force, d_force_mag, d_virial, d_atom_virial, d_atype,
      d_source, index_width, d_edge_vec, d_destination_row_ptr,
      d_source_row_ptr, d_source_order, d_spin, world, halo, nloc, nall_nodes,
      edge_storage, stream, step);
}

bool DeepSpin::uses_canonical_graph_inference() const {
  return model().uses_canonical_graph_inference();
}

bool DeepSpin::canonical_graph_requires_source_csr() const {
  return model().canonical_graph_requires_source_csr();
}

bool DeepSpin::canonical_graph_requires_halo() const {
  return model().canonical_graph_requires_halo();
}

const std::vector<double>& DeepSpin::virtual_scale() const noexcept {
  static const std::vector<double> empty;
  auto* typed = dynamic_cast<DeepSpinBackend*>(dpbase.get());
  return typed ? typed->virtual_scale() : empty;
}

bool DeepSpin::uses_native_spin_scheme() const {
  return model().uses_native_spin_scheme();
}

DeepSpinModelDevi::DeepSpinModelDevi() = default;

DeepSpinModelDevi::DeepSpinModelDevi(
    const std::vector<std::string>& models,
    const int& gpu_rank,
    const std::vector<std::string>& file_contents) {
  init(models, gpu_rank, file_contents);
}

DeepSpinModelDevi::~DeepSpinModelDevi() = default;

DeepSpin& DeepSpinModelDevi::member(std::size_t index) const {
  return checked_member<DeepSpin>(index);
}

void DeepSpinModelDevi::init(const std::vector<std::string>& models,
                             const int& gpu_rank,
                             const std::vector<std::string>& file_contents) {
  load_members<DeepSpin>(models, gpu_rank, file_contents);
}

template void DeepSpinModelDevi::compute<double>(
    std::vector<ENERGYTYPE>&,
    std::vector<std::vector<double>>&,
    std::vector<std::vector<double>>&,
    std::vector<std::vector<double>>&,
    const std::vector<double>&,
    const std::vector<double>&,
    const std::vector<int>&,
    const std::vector<double>&,
    const std::vector<double>&,
    const std::vector<double>&,
    const std::vector<double>&);

template void DeepSpinModelDevi::compute<float>(
    std::vector<ENERGYTYPE>&,
    std::vector<std::vector<float>>&,
    std::vector<std::vector<float>>&,
    std::vector<std::vector<float>>&,
    const std::vector<float>&,
    const std::vector<float>&,
    const std::vector<int>&,
    const std::vector<float>&,
    const std::vector<float>&,
    const std::vector<float>&,
    const std::vector<double>&);

template void DeepSpinModelDevi::compute<double>(
    std::vector<ENERGYTYPE>&,
    std::vector<std::vector<double>>&,
    std::vector<std::vector<double>>&,
    std::vector<std::vector<double>>&,
    std::vector<std::vector<double>>&,
    std::vector<std::vector<double>>&,
    const std::vector<double>&,
    const std::vector<double>&,
    const std::vector<int>&,
    const std::vector<double>&,
    const std::vector<double>&,
    const std::vector<double>&,
    const std::vector<double>&);

template void DeepSpinModelDevi::compute<float>(
    std::vector<ENERGYTYPE>&,
    std::vector<std::vector<float>>&,
    std::vector<std::vector<float>>&,
    std::vector<std::vector<float>>&,
    std::vector<std::vector<float>>&,
    std::vector<std::vector<float>>&,
    const std::vector<float>&,
    const std::vector<float>&,
    const std::vector<int>&,
    const std::vector<float>&,
    const std::vector<float>&,
    const std::vector<float>&,
    const std::vector<double>&);

template void DeepSpinModelDevi::compute<double>(
    std::vector<ENERGYTYPE>&,
    std::vector<std::vector<double>>&,
    std::vector<std::vector<double>>&,
    std::vector<std::vector<double>>&,
    const std::vector<double>&,
    const std::vector<double>&,
    const std::vector<int>&,
    const std::vector<double>&,
    const int,
    const InputNlist&,
    const int&,
    const std::vector<double>&,
    const std::vector<double>&,
    const std::vector<double>&);

template void DeepSpinModelDevi::compute<float>(
    std::vector<ENERGYTYPE>&,
    std::vector<std::vector<float>>&,
    std::vector<std::vector<float>>&,
    std::vector<std::vector<float>>&,
    const std::vector<float>&,
    const std::vector<float>&,
    const std::vector<int>&,
    const std::vector<float>&,
    const int,
    const InputNlist&,
    const int&,
    const std::vector<float>&,
    const std::vector<float>&,
    const std::vector<double>&);

template void DeepSpinModelDevi::compute<double>(
    std::vector<ENERGYTYPE>&,
    std::vector<std::vector<double>>&,
    std::vector<std::vector<double>>&,
    std::vector<std::vector<double>>&,
    std::vector<std::vector<double>>&,
    std::vector<std::vector<double>>&,
    const std::vector<double>&,
    const std::vector<double>&,
    const std::vector<int>&,
    const std::vector<double>&,
    const int,
    const InputNlist&,
    const int&,
    const std::vector<double>&,
    const std::vector<double>&,
    const std::vector<double>&);

template void DeepSpinModelDevi::compute<float>(
    std::vector<ENERGYTYPE>&,
    std::vector<std::vector<float>>&,
    std::vector<std::vector<float>>&,
    std::vector<std::vector<float>>&,
    std::vector<std::vector<float>>&,
    std::vector<std::vector<float>>&,
    const std::vector<float>&,
    const std::vector<float>&,
    const std::vector<int>&,
    const std::vector<float>&,
    const int,
    const InputNlist&,
    const int&,
    const std::vector<float>&,
    const std::vector<float>&,
    const std::vector<double>&);

std::vector<bool> DeepSpinModelDevi::get_use_spin() const {
  if (dpbases.empty()) {
    return {};
  }
  return member(0).get_use_spin();
}
