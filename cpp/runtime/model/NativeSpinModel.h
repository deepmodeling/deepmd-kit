// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <torch/torch.h>

#include <map>

#include "DeepSpin.h"
#include "graph/assembly.h"
#include "model/EnergyModel.h"

namespace deepmd::runtime {

struct HaloTensors;

/**
 * @brief Native-spin inference with an AOTInductor graph program.
 *
 * Each graph node carries the magnetic moment of one physical atom and
 * returns both Cartesian and magnetic forces. The archive declares the
 * native spin scheme independently of the graph layout.
 *
 * The ordinary graph program reads both CSR views, moments and any frame,
 * atomic and charge/spin parameters. The compact canonical program uses
 * variable-width source indices and supports device-resident evaluation
 * through compute_canonical_graph_gpu. Both programs accept host inputs
 * with or without an external InputNlist.
 *
 * A single rank folds ghost neighbours onto their local owners, so the graph
 * carries ``nloc`` nodes. Domain decomposition keeps the extended
 * local-plus-ghost node set instead, so ghost force and magnetic force rows
 * survive to be folded onto their owners by LAMMPS reverse communication. A
 * descriptor of several message-passing blocks refreshes the features of the
 * ghost nodes before each block through the halo exchange that either ABI
 * takes as an input.
 **/
class NativeSpinModel final : public EnergyModel<DeepSpinBackend> {
 public:
  using EnergyModel::EnergyModel;

  const std::vector<double>& virtual_scale() const noexcept override {
    return session_.program.virtual_scale;
  }
  std::vector<bool> get_use_spin() const override { return session_.use_spin; }

  void computew(std::vector<double>& ener,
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
                const std::vector<double>& charge_spin) override;
  void computew(std::vector<double>& ener,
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
                const std::vector<double>& charge_spin) override;
  void computew(std::vector<double>& ener,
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
                const std::vector<double>& charge_spin) override;
  void computew(std::vector<double>& ener,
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
                const std::vector<double>& charge_spin) override;

  void compute_canonical_graph_gpu(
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
      const DP_CanonicalStep* step = nullptr) override;

  bool uses_native_spin_scheme() const override { return true; }

 private:
  /**
   * @brief Evaluate with a pre-built neighbor list (LAMMPS path).
   *
   * The caller supplies the extended coordinates, so the cell plays no part
   * here. Returns extended per-atom force and magnetic force so that LAMMPS
   * reverse communication folds the ghost rows onto their owners.
   **/
  template <typename VALUETYPE>
  void compute(std::vector<double>& ener,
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
               const std::vector<double>& charge_spin);
  /**
   * @brief Evaluate frames that arrive without a neighbor list.
   *
   * The inputs carry the frame count implicitly, in the length of the
   * coordinates; the outputs are the frames' results laid end to end. Every
   * frame brings its own cell and therefore its own ghost set, so they are
   * evaluated one at a time.
   **/
  template <typename VALUETYPE>
  void compute(std::vector<double>& ener,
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
               const std::vector<double>& charge_spin);

  /**
   * @brief Evaluate one frame: build a neighbor list, then fold ghost
   * contributions back onto their local owners.
   **/
  template <typename VALUETYPE>
  void compute_frame(std::vector<double>& ener,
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
                     const std::vector<double>& charge_spin);

  /**
   * @brief Run the NeighborGraph native-spin forward.
   *
   * Positional order: the ten NeighborGraph tensors, the per-node moment at
   * index 10, then the conditional tail -- the frame parameter, the atomic
   * parameter and the charge/spin condition, each present only when the model
   * declares a non-zero width -- and, for a model with further
   * message-passing blocks, the communicator ``world`` and the halo exchange
   * of the node set.
   */
  std::vector<torch::Tensor> run_model_graph(const GraphTensorPack& graph,
                                             const torch::Tensor& spin,
                                             const torch::Tensor& fparam,
                                             const torch::Tensor& aparam,
                                             const torch::Tensor& charge_spin,
                                             const void* world,
                                             const HaloTensors& halo);

  /**
   * @brief Evaluate a destination-grouped host graph on the model device.
   *
   * @param[in] graph Graph with the model exclusions and cutoff applied.
   * @param[in] node_count Number of graph nodes.
   * @param[in] nloc Number of owned nodes, the prefix of the node axis.
   * @param[in] spin Per-node moment, shape ``(node_count, 3)``.
   * @param[in] fparam Frame parameter, ``dim_fparam`` values, or empty when
   *   the model carries a default or declares no width.
   * @param[in] aparam Atomic parameter, ``nloc * dim_aparam`` values, or empty
   *   when the model declares no width.
   * @param[in] charge_spin Optional charge and spin multiplicity.
   * @param[in] atomic_virial Whether per-atom virials are requested.
   * @param[in] world Communicator of the ranks a decomposed system spans, or
   *   null; the lower of a model with further message-passing blocks reads
   *   it with ``halo``.
   * @param[in] halo Halo exchange of the node set for that lower, or null
   *   for a node set without halo nodes.
   */
  template <typename T>
  std::map<std::string, torch::Tensor> run_graph_payload(
      const GraphTensorPack& graph,
      const std::int64_t node_count,
      const std::int64_t nloc,
      const torch::Tensor& spin,
      const std::vector<T>& fparam,
      const std::vector<T>& aparam,
      const std::vector<double>& charge_spin,
      bool atomic_virial,
      const void* world = nullptr,
      const HaloTensors* halo = nullptr);

  // The topology and node counts remain fixed between neighbor rebuilds.
  SkinTopology skin_topology_;
  at::Tensor node_count_tensor_, owned_count_tensor_;
  at::Tensor edge_index_tensor, edge_index_ext_tensor;
};

}  // namespace deepmd::runtime
