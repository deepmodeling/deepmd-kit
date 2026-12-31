// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <optional>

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
  // Noncanonical complete graphs with graph_edge_dtype set to float32.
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
   * @brief Whether the model supports a device graph. Select its layout
   * with uses_canonical_graph_inference() before choosing an overload.
   */
  bool supports_device_edge_inference() const override;
  /**
   * @brief Whether the loaded graph artifact consumes FP32 edge vectors.
   */
  bool uses_fp32_edge_vectors() const override;
  bool uses_fp32_fparam() const override {
    return session_.dfparam > 0 &&
           session_.program.coord_dtype() == torch::kFloat32;
  }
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

  // Single-rank complete graphs fold image forces onto local owners.
  // Ranked graphs and multi-rank calls retain rows for reverse communication.
  template <typename T>
  void compute_external(FrameResults<T> output,
                        const FrameInputs<T>& input,
                        int nghost,
                        const InputNlist& list,
                        int ago);

  template <typename T>
  void compute_batch(FrameResults<T> output,
                     const FrameInputs<T>& input,
                     std::optional<int> mixed_frames = std::nullopt);

  template <typename T>
  void compute_frame(FrameResults<T> output, const FrameInputs<T>& input);

  // Long-range inputs follow the graph and its frame conditions.
  template <typename Graph>
  std::vector<at::Tensor> model_graph_inputs(const Graph& graph,
                                             const GraphConditions& conditions,
                                             const torch::Tensor& coord,
                                             const std::vector<double>& box);

  // Validate the frame and supply a cell only to long-range
  // programs.
  template <typename T>
  std::vector<double> prepare_frame_domain(const std::vector<T>& box,
                                           const std::vector<int>& types,
                                           int ghosts = 0,
                                           int ranks = 1) const;
};

}  // namespace deepmd::runtime
