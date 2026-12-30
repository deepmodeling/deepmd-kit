// SPDX-License-Identifier: LGPL-3.0-or-later
#include "DeepPot.h"

#include "Runtime.h"
#include "common.h"

using namespace deepmd;

DeepPot::DeepPot() = default;

DeepPot::DeepPot(const std::string& model,
                 const int& gpu_rank,
                 const std::string& file_content) {
  init(model, gpu_rank, file_content);
}

DeepPot::~DeepPot() = default;

DeepPotBackend& DeepPot::model() const {
  return typed_backend<DeepPotBackend>();
}

void DeepPot::init(const std::string& model,
                   const int& gpu_rank,
                   const std::string& file_content) {
  if (dpbase) {
    std::cerr << "WARNING: The model is already initialized. "
                 "Ignoring this call to init.\n";
    return;
  }
  dpbase = model_runtime(model, file_content).load_potential(model, gpu_rank);
}

template void DeepPot::compute<double>(ENERGYTYPE&,
                                       std::vector<double>&,
                                       std::vector<double>&,
                                       const std::vector<double>&,
                                       const std::vector<int>&,
                                       const std::vector<double>&,
                                       const std::vector<double>&,
                                       const std::vector<double>&,
                                       const std::vector<double>&);

template void DeepPot::compute<float>(ENERGYTYPE&,
                                      std::vector<float>&,
                                      std::vector<float>&,
                                      const std::vector<float>&,
                                      const std::vector<int>&,
                                      const std::vector<float>&,
                                      const std::vector<float>&,
                                      const std::vector<float>&,
                                      const std::vector<double>&);

template void DeepPot::compute<double>(std::vector<ENERGYTYPE>&,
                                       std::vector<double>&,
                                       std::vector<double>&,
                                       const std::vector<double>&,
                                       const std::vector<int>&,
                                       const std::vector<double>&,
                                       const std::vector<double>&,
                                       const std::vector<double>&,
                                       const std::vector<double>&);

template void DeepPot::compute<float>(std::vector<ENERGYTYPE>&,
                                      std::vector<float>&,
                                      std::vector<float>&,
                                      const std::vector<float>&,
                                      const std::vector<int>&,
                                      const std::vector<float>&,
                                      const std::vector<float>&,
                                      const std::vector<float>&,
                                      const std::vector<double>&);

template void DeepPot::compute<double>(ENERGYTYPE&,
                                       std::vector<double>&,
                                       std::vector<double>&,
                                       const std::vector<double>&,
                                       const std::vector<int>&,
                                       const std::vector<double>&,
                                       const int,
                                       const InputNlist&,
                                       const int&,
                                       const std::vector<double>&,
                                       const std::vector<double>&,
                                       const std::vector<double>&);

template void DeepPot::compute<float>(ENERGYTYPE&,
                                      std::vector<float>&,
                                      std::vector<float>&,
                                      const std::vector<float>&,
                                      const std::vector<int>&,
                                      const std::vector<float>&,
                                      const int,
                                      const InputNlist&,
                                      const int&,
                                      const std::vector<float>&,
                                      const std::vector<float>&,
                                      const std::vector<double>&);

template void DeepPot::compute<double>(std::vector<ENERGYTYPE>&,
                                       std::vector<double>&,
                                       std::vector<double>&,
                                       const std::vector<double>&,
                                       const std::vector<int>&,
                                       const std::vector<double>&,
                                       const int,
                                       const InputNlist&,
                                       const int&,
                                       const std::vector<double>&,
                                       const std::vector<double>&,
                                       const std::vector<double>&);

template void DeepPot::compute<float>(std::vector<ENERGYTYPE>&,
                                      std::vector<float>&,
                                      std::vector<float>&,
                                      const std::vector<float>&,
                                      const std::vector<int>&,
                                      const std::vector<float>&,
                                      const int,
                                      const InputNlist&,
                                      const int&,
                                      const std::vector<float>&,
                                      const std::vector<float>&,
                                      const std::vector<double>&);

template void DeepPot::compute<double>(ENERGYTYPE&,
                                       std::vector<double>&,
                                       std::vector<double>&,
                                       std::vector<double>&,
                                       std::vector<double>&,
                                       const std::vector<double>&,
                                       const std::vector<int>&,
                                       const std::vector<double>&,
                                       const std::vector<double>&,
                                       const std::vector<double>&,
                                       const std::vector<double>&);

template void DeepPot::compute<float>(ENERGYTYPE&,
                                      std::vector<float>&,
                                      std::vector<float>&,
                                      std::vector<float>&,
                                      std::vector<float>&,
                                      const std::vector<float>&,
                                      const std::vector<int>&,
                                      const std::vector<float>&,
                                      const std::vector<float>&,
                                      const std::vector<float>&,
                                      const std::vector<double>&);

template void DeepPot::compute<double>(std::vector<ENERGYTYPE>&,
                                       std::vector<double>&,
                                       std::vector<double>&,
                                       std::vector<double>&,
                                       std::vector<double>&,
                                       const std::vector<double>&,
                                       const std::vector<int>&,
                                       const std::vector<double>&,
                                       const std::vector<double>&,
                                       const std::vector<double>&,
                                       const std::vector<double>&);

template void DeepPot::compute<float>(std::vector<ENERGYTYPE>&,
                                      std::vector<float>&,
                                      std::vector<float>&,
                                      std::vector<float>&,
                                      std::vector<float>&,
                                      const std::vector<float>&,
                                      const std::vector<int>&,
                                      const std::vector<float>&,
                                      const std::vector<float>&,
                                      const std::vector<float>&,
                                      const std::vector<double>&);

template void DeepPot::compute<double>(ENERGYTYPE&,
                                       std::vector<double>&,
                                       std::vector<double>&,
                                       std::vector<double>&,
                                       std::vector<double>&,
                                       const std::vector<double>&,
                                       const std::vector<int>&,
                                       const std::vector<double>&,
                                       const int,
                                       const InputNlist&,
                                       const int&,
                                       const std::vector<double>&,
                                       const std::vector<double>&,
                                       const std::vector<double>&);

template void DeepPot::compute<float>(ENERGYTYPE&,
                                      std::vector<float>&,
                                      std::vector<float>&,
                                      std::vector<float>&,
                                      std::vector<float>&,
                                      const std::vector<float>&,
                                      const std::vector<int>&,
                                      const std::vector<float>&,
                                      const int,
                                      const InputNlist&,
                                      const int&,
                                      const std::vector<float>&,
                                      const std::vector<float>&,
                                      const std::vector<double>&);

template void DeepPot::compute<double>(std::vector<ENERGYTYPE>&,
                                       std::vector<double>&,
                                       std::vector<double>&,
                                       std::vector<double>&,
                                       std::vector<double>&,
                                       const std::vector<double>&,
                                       const std::vector<int>&,
                                       const std::vector<double>&,
                                       const int,
                                       const InputNlist&,
                                       const int&,
                                       const std::vector<double>&,
                                       const std::vector<double>&,
                                       const std::vector<double>&);

template void DeepPot::compute<float>(std::vector<ENERGYTYPE>&,
                                      std::vector<float>&,
                                      std::vector<float>&,
                                      std::vector<float>&,
                                      std::vector<float>&,
                                      const std::vector<float>&,
                                      const std::vector<int>&,
                                      const std::vector<float>&,
                                      const int,
                                      const InputNlist&,
                                      const int&,
                                      const std::vector<float>&,
                                      const std::vector<float>&,
                                      const std::vector<double>&);

template void DeepPot::compute_mixed_type<double>(ENERGYTYPE&,
                                                  std::vector<double>&,
                                                  std::vector<double>&,
                                                  const int&,
                                                  const std::vector<double>&,
                                                  const std::vector<int>&,
                                                  const std::vector<double>&,
                                                  const std::vector<double>&,
                                                  const std::vector<double>&,
                                                  const std::vector<double>&);

template void DeepPot::compute_mixed_type<float>(ENERGYTYPE&,
                                                 std::vector<float>&,
                                                 std::vector<float>&,
                                                 const int&,
                                                 const std::vector<float>&,
                                                 const std::vector<int>&,
                                                 const std::vector<float>&,
                                                 const std::vector<float>&,
                                                 const std::vector<float>&,
                                                 const std::vector<double>&);

template void DeepPot::compute_mixed_type<double>(std::vector<ENERGYTYPE>&,
                                                  std::vector<double>&,
                                                  std::vector<double>&,
                                                  const int&,
                                                  const std::vector<double>&,
                                                  const std::vector<int>&,
                                                  const std::vector<double>&,
                                                  const std::vector<double>&,
                                                  const std::vector<double>&,
                                                  const std::vector<double>&);

template void DeepPot::compute_mixed_type<float>(std::vector<ENERGYTYPE>&,
                                                 std::vector<float>&,
                                                 std::vector<float>&,
                                                 const int&,
                                                 const std::vector<float>&,
                                                 const std::vector<int>&,
                                                 const std::vector<float>&,
                                                 const std::vector<float>&,
                                                 const std::vector<float>&,
                                                 const std::vector<double>&);

template void DeepPot::compute_mixed_type<double>(ENERGYTYPE&,
                                                  std::vector<double>&,
                                                  std::vector<double>&,
                                                  std::vector<double>&,
                                                  std::vector<double>&,
                                                  const int&,
                                                  const std::vector<double>&,
                                                  const std::vector<int>&,
                                                  const std::vector<double>&,
                                                  const std::vector<double>&,
                                                  const std::vector<double>&,
                                                  const std::vector<double>&);

template void DeepPot::compute_mixed_type<float>(ENERGYTYPE&,
                                                 std::vector<float>&,
                                                 std::vector<float>&,
                                                 std::vector<float>&,
                                                 std::vector<float>&,
                                                 const int&,
                                                 const std::vector<float>&,
                                                 const std::vector<int>&,
                                                 const std::vector<float>&,
                                                 const std::vector<float>&,
                                                 const std::vector<float>&,
                                                 const std::vector<double>&);

template void DeepPot::compute_mixed_type<double>(std::vector<ENERGYTYPE>&,
                                                  std::vector<double>&,
                                                  std::vector<double>&,
                                                  std::vector<double>&,
                                                  std::vector<double>&,
                                                  const int&,
                                                  const std::vector<double>&,
                                                  const std::vector<int>&,
                                                  const std::vector<double>&,
                                                  const std::vector<double>&,
                                                  const std::vector<double>&,
                                                  const std::vector<double>&);

template void DeepPot::compute_mixed_type<float>(std::vector<ENERGYTYPE>&,
                                                 std::vector<float>&,
                                                 std::vector<float>&,
                                                 std::vector<float>&,
                                                 std::vector<float>&,
                                                 const int&,
                                                 const std::vector<float>&,
                                                 const std::vector<int>&,
                                                 const std::vector<float>&,
                                                 const std::vector<float>&,
                                                 const std::vector<float>&,
                                                 const std::vector<double>&);

void DeepPot::compute_edges_gpu(double* d_atom_energy,
                                double* d_force,
                                double* d_atom_virial,
                                const double* d_coord,
                                const int* d_atype,
                                const int* d_edge_index,
                                const double* d_edge_vec,
                                const int nloc,
                                const int nedge) {
  compute_edges_gpu(d_atom_energy, d_force, d_atom_virial, d_coord, d_atype,
                    d_edge_index, d_edge_vec, nloc, nedge, {}, {}, 0, nullptr);
}

void DeepPot::compute_edges_gpu(double* d_atom_energy,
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
  model().compute_edges_gpu(d_atom_energy, d_force, d_atom_virial, d_coord,
                            d_atype, d_edge_index, d_edge_vec, nloc, nedge,
                            fparam, aparam, nall_nodes, comm_nlist);
}

void DeepPot::compute_edges_gpu(double* d_atom_energy,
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
  model().compute_edges_gpu(d_atom_energy, d_force, d_atom_virial, d_coord,
                            d_atype, d_edge_index, d_edge_vec, nloc, nedge,
                            fparam, aparam, nall_nodes, comm_nlist);
}

void DeepPot::compute_canonical_graph_gpu(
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
  model().compute_canonical_graph_gpu(
      d_atom_energy, d_force, d_virial, d_atom_virial, d_atype, d_source,
      index_width, d_edge_vec, d_destination_row_ptr, d_source_row_ptr,
      d_source_order, d_coord, world, halo, box, nloc, nall_nodes, edge_storage,
      stream, step);
}

bool DeepPot::uses_fp32_edge_vectors() const {
  return model().uses_fp32_edge_vectors();
}

bool DeepPot::supports_device_edge_inference() const {
  return model().supports_device_edge_inference();
}

bool DeepPot::uses_canonical_graph_inference() const {
  return model().uses_canonical_graph_inference();
}

bool DeepPot::canonical_graph_requires_source_csr() const {
  return model().canonical_graph_requires_source_csr();
}

bool DeepPot::canonical_graph_requires_halo() const {
  return model().canonical_graph_requires_halo();
}

DP_CanonicalSlab DeepPot::canonical_slab() const noexcept {
  auto* typed = dynamic_cast<DeepPotBackend*>(dpbase.get());
  return typed ? typed->canonical_slab() : DP_CanonicalSlab{};
}

bool DeepPot::has_long_range() const { return model().has_long_range(); }

int DeepPot::dim_chg_spin() const { return model().dim_chg_spin(); }

void DeepPot::set_charge_spin(const std::vector<double>& charge_spin) {
  model().set_charge_spin(charge_spin);
}

DeepPotModelDevi::DeepPotModelDevi() = default;

DeepPotModelDevi::DeepPotModelDevi(
    const std::vector<std::string>& models,
    const int& gpu_rank,
    const std::vector<std::string>& file_contents) {
  init(models, gpu_rank, file_contents);
}

DeepPotModelDevi::~DeepPotModelDevi() = default;

DeepPot& DeepPotModelDevi::member(std::size_t index) const {
  if (index >= dpbases.size() || !dpbases[index]) {
    throw deepmd_exception(
        "Initialize the ensemble with at least one model first.");
  }
  if (auto* typed = dynamic_cast<DeepPot*>(dpbases[index].get())) {
    return *typed;
  }
  throw deepmd_exception("The assigned model has a different type.");
}

void DeepPotModelDevi::init(const std::vector<std::string>& models,
                            const int& gpu_rank,
                            const std::vector<std::string>& file_contents) {
  load_members<DeepPot>(models, gpu_rank, file_contents);
}

template void DeepPotModelDevi::compute<double>(
    std::vector<ENERGYTYPE>&,
    std::vector<std::vector<double>>&,
    std::vector<std::vector<double>>&,
    const std::vector<double>&,
    const std::vector<int>&,
    const std::vector<double>&,
    const std::vector<double>&,
    const std::vector<double>&,
    const std::vector<double>&);

template void DeepPotModelDevi::compute<float>(std::vector<ENERGYTYPE>&,
                                               std::vector<std::vector<float>>&,
                                               std::vector<std::vector<float>>&,
                                               const std::vector<float>&,
                                               const std::vector<int>&,
                                               const std::vector<float>&,
                                               const std::vector<float>&,
                                               const std::vector<float>&,
                                               const std::vector<double>&);

template void DeepPotModelDevi::compute<double>(
    std::vector<ENERGYTYPE>&,
    std::vector<std::vector<double>>&,
    std::vector<std::vector<double>>&,
    std::vector<std::vector<double>>&,
    std::vector<std::vector<double>>&,
    const std::vector<double>&,
    const std::vector<int>&,
    const std::vector<double>&,
    const std::vector<double>&,
    const std::vector<double>&,
    const std::vector<double>&);

template void DeepPotModelDevi::compute<float>(std::vector<ENERGYTYPE>&,
                                               std::vector<std::vector<float>>&,
                                               std::vector<std::vector<float>>&,
                                               std::vector<std::vector<float>>&,
                                               std::vector<std::vector<float>>&,
                                               const std::vector<float>&,
                                               const std::vector<int>&,
                                               const std::vector<float>&,
                                               const std::vector<float>&,
                                               const std::vector<float>&,
                                               const std::vector<double>&);

template <typename VALUETYPE>
void DeepPotModelDevi::check_ensemble_box(
    const std::vector<VALUETYPE>& dbox) const {
  if (!dbox.empty() || !has_long_range()) {
    return;
  }
  for (std::size_t i = 0; i < dpbases.size(); ++i) {
    if (!member(i).has_long_range()) {
      throw deepmd::deepmd_exception(
          "For a nonperiodic system, use long-range interactions in every "
          "ensemble model or in none.");
    }
  }
}

template void DeepPotModelDevi::check_ensemble_box(
    const std::vector<double>&) const;
template void DeepPotModelDevi::check_ensemble_box(
    const std::vector<float>&) const;

template void DeepPotModelDevi::compute<double>(
    std::vector<ENERGYTYPE>&,
    std::vector<std::vector<double>>&,
    std::vector<std::vector<double>>&,
    const std::vector<double>&,
    const std::vector<int>&,
    const std::vector<double>&,
    const int,
    const InputNlist&,
    const int&,
    const std::vector<double>&,
    const std::vector<double>&,
    const std::vector<double>&);

template void DeepPotModelDevi::compute<float>(std::vector<ENERGYTYPE>&,
                                               std::vector<std::vector<float>>&,
                                               std::vector<std::vector<float>>&,
                                               const std::vector<float>&,
                                               const std::vector<int>&,
                                               const std::vector<float>&,
                                               const int,
                                               const InputNlist&,
                                               const int&,
                                               const std::vector<float>&,
                                               const std::vector<float>&,
                                               const std::vector<double>&);

template void DeepPotModelDevi::compute<double>(
    std::vector<ENERGYTYPE>&,
    std::vector<std::vector<double>>&,
    std::vector<std::vector<double>>&,
    std::vector<std::vector<double>>&,
    std::vector<std::vector<double>>&,
    const std::vector<double>&,
    const std::vector<int>&,
    const std::vector<double>&,
    const int,
    const InputNlist&,
    const int&,
    const std::vector<double>&,
    const std::vector<double>&,
    const std::vector<double>&);

template void DeepPotModelDevi::compute<float>(std::vector<ENERGYTYPE>&,
                                               std::vector<std::vector<float>>&,
                                               std::vector<std::vector<float>>&,
                                               std::vector<std::vector<float>>&,
                                               std::vector<std::vector<float>>&,
                                               const std::vector<float>&,
                                               const std::vector<int>&,
                                               const std::vector<float>&,
                                               const int,
                                               const InputNlist&,
                                               const int&,
                                               const std::vector<float>&,
                                               const std::vector<float>&,
                                               const std::vector<double>&);
