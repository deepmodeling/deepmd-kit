// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <torch/torch.h>

#include <cstdint>

#include "DeepPot.h"
#include "graph/assembly.h"
#include "model/EnergyModel.h"

namespace deepmd::runtime {

/**
 * @brief Potential inference with an AOTInductor graph program.
 **/
class PotentialModel final : public EnergyModel<DeepPotBackend> {
 public:
  using EnergyModel::EnergyModel;

 private:
  /**
   * @brief Evaluate a host neighbor list and return extended rows.
   **/
  template <typename VALUETYPE>
  void compute(std::vector<double>& ener,
               std::vector<VALUETYPE>& force,
               std::vector<VALUETYPE>& virial,
               AtomicOutputs<VALUETYPE> atomic,
               const std::vector<VALUETYPE>& coord,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const int nghost,
               const InputNlist& lmp_list,
               const int& ago,
               const std::vector<VALUETYPE>& fparam,
               const std::vector<VALUETYPE>& aparam,
               const std::vector<double>& charge_spin);
  /**
   * @brief Build a graph from a standalone frame and return local rows.
   **/
  template <typename VALUETYPE>
  void compute(std::vector<double>& ener,
               std::vector<VALUETYPE>& force,
               std::vector<VALUETYPE>& virial,
               AtomicOutputs<VALUETYPE> atomic,
               const std::vector<VALUETYPE>& coord,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const std::vector<VALUETYPE>& fparam,
               const std::vector<VALUETYPE>& aparam,
               const std::vector<double>& charge_spin);

 public:
  void computew(std::vector<double>& ener,
                std::vector<double>& force,
                std::vector<double>& virial,
                AtomicOutputs<double> atomic,
                const std::vector<double>& coord,
                const std::vector<int>& atype,
                const std::vector<double>& box,
                const std::vector<double>& fparam,
                const std::vector<double>& aparam,
                const std::vector<double>& charge_spin) override;
  void computew(std::vector<double>& ener,
                std::vector<float>& force,
                std::vector<float>& virial,
                AtomicOutputs<float> atomic,
                const std::vector<float>& coord,
                const std::vector<int>& atype,
                const std::vector<float>& box,
                const std::vector<float>& fparam,
                const std::vector<float>& aparam,
                const std::vector<double>& charge_spin) override;
  void computew(std::vector<double>& ener,
                std::vector<double>& force,
                std::vector<double>& virial,
                AtomicOutputs<double> atomic,
                const std::vector<double>& coord,
                const std::vector<int>& atype,
                const std::vector<double>& box,
                const int nghost,
                const InputNlist& inlist,
                const int& ago,
                const std::vector<double>& fparam,
                const std::vector<double>& aparam,
                const std::vector<double>& charge_spin) override;
  void computew(std::vector<double>& ener,
                std::vector<float>& force,
                std::vector<float>& virial,
                AtomicOutputs<float> atomic,
                const std::vector<float>& coord,
                const std::vector<int>& atype,
                const std::vector<float>& box,
                const int nghost,
                const InputNlist& inlist,
                const int& ago,
                const std::vector<float>& fparam,
                const std::vector<float>& aparam,
                const std::vector<double>& charge_spin) override;
  void computew_mixed_type(std::vector<double>& ener,
                           std::vector<double>& force,
                           std::vector<double>& virial,
                           AtomicOutputs<double> atomic,
                           const int& nframes,
                           const std::vector<double>& coord,
                           const std::vector<int>& atype,
                           const std::vector<double>& box,
                           const std::vector<double>& fparam,
                           const std::vector<double>& aparam,
                           const std::vector<double>& charge_spin) override;
  void computew_mixed_type(std::vector<double>& ener,
                           std::vector<float>& force,
                           std::vector<float>& virial,
                           AtomicOutputs<float> atomic,
                           const int& nframes,
                           const std::vector<float>& coord,
                           const std::vector<int>& atype,
                           const std::vector<float>& box,
                           const std::vector<float>& fparam,
                           const std::vector<float>& aparam,
                           const std::vector<double>& charge_spin) override;

  void compute_edges_gpu(double* d_atom_energy,
                         double* d_force,
                         double* d_atom_virial,
                         const double* d_coord,
                         const int* d_atype,
                         const int* d_edge_index,
                         const double* d_edge_vec,
                         const int nloc,
                         const int nedge) override;

  void compute_edges_gpu(double* d_atom_energy,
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
                         const InputNlist* comm_nlist) override;
  void compute_canonical_graph_gpu(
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
      const DP_CanonicalStep* step = nullptr) override;
  /**
   * @brief FP32 edge-vector overload for compressed graph artifacts.
   *
   * The model metadata must declare ``graph_edge_dtype == "float32"``. The
   * remaining graph and output contracts are identical to the FP64 overload.
   */
  void compute_edges_gpu(double* d_atom_energy,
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
                         const InputNlist* comm_nlist) override;
  /**
   * @brief Whether the loaded artifact accepts the device-edge API.
   */
  bool supports_device_edge_inference() const override;
  /**
   * @brief Whether the loaded graph artifact consumes FP32 edge vectors.
   */
  bool uses_fp32_edge_vectors() const override;
  DP_CanonicalSlab canonical_slab() const noexcept override {
    return session_.program.slab;
  }
  bool has_long_range() const override;

 private:
  template <typename EDGE_TYPE>
  void compute_edges_gpu_impl(double* d_atom_energy,
                              double* d_force,
                              double* d_atom_virial,
                              const double* d_coord,
                              const int* d_atype,
                              const int* d_edge_index,
                              const EDGE_TYPE* d_edge_vec,
                              const int nloc,
                              const int nedge,
                              const std::vector<double>& fparam,
                              const std::vector<double>& aparam,
                              const int nall_nodes,
                              const InputNlist* comm_nlist);

  // Only candidate indices and image owners persist between rebuilds.
  SkinTopology skin_topology_;
  at::Tensor edge_index_tensor, edge_index_ext_tensor, owner_tensor_;
  // All ranks agree on nonempty node sets at each synchronized rebuild.
  bool graph_comm_preflight_done_ = false;

  /**
   * @brief Multi-frame loop for standalone compute (no nlist).
   */
  template <typename VALUETYPE>
  void compute_nframes(std::vector<double>& ener,
                       std::vector<VALUETYPE>& force,
                       std::vector<VALUETYPE>& virial,
                       AtomicOutputs<VALUETYPE> atomic,
                       const int nframes,
                       const std::vector<VALUETYPE>& coord,
                       const std::vector<int>& atype,
                       const std::vector<VALUETYPE>& box,
                       const std::vector<VALUETYPE>& fparam,
                       const std::vector<VALUETYPE>& aparam,
                       const std::vector<double>& charge_spin);

  /**
   * @brief Mixed-type compute implementation (loops over frames).
   */
  template <typename VALUETYPE>
  void compute_mixed_type_impl(std::vector<double>& ener,
                               std::vector<VALUETYPE>& force,
                               std::vector<VALUETYPE>& virial,
                               AtomicOutputs<VALUETYPE> atomic,
                               const int& nframes,
                               const std::vector<VALUETYPE>& coord,
                               const std::vector<int>& atype,
                               const std::vector<VALUETYPE>& box,
                               const std::vector<VALUETYPE>& fparam,
                               const std::vector<VALUETYPE>& aparam,
                               const std::vector<double>& charge_spin);

  // Graph programs share the topology and condition prefix. A distributed
  // message-passing program also reads the host communication tensors.
  template <typename Graph>
  std::vector<torch::Tensor> run_model_graph(
      const Graph& graph,
      const torch::Tensor& fparam,
      const torch::Tensor& aparam,
      const torch::Tensor& charge_spin,
      const torch::Tensor& coord,
      const std::vector<double>& box,
      const std::vector<at::Tensor>& comm = {});

  // Whole-frame models constrain the cell and the partition of the frame.
  void check_frame_domain(const std::vector<double>& box,
                          const std::vector<int>& types,
                          int ghosts = 0,
                          int ranks = 1) const;
};

}  // namespace deepmd::runtime
