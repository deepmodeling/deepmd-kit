// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <torch/torch.h>

#include "graph/assembly.h"
#include "model/SpinModel.h"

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
class NativeSpinModel final : public SpinModel<NativeSpinModel> {
 public:
  using SpinModel::SpinModel;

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
  friend class SpinModel<NativeSpinModel>;

  // Single-rank calls fold image forces onto local owners. Multi-rank
  // calls retain ghost force and magnetic-force rows for reverse exchange.
  template <typename T>
  void compute_external(FrameResults<T> output,
                        const FrameInputs<T>& input,
                        int nghost,
                        const InputNlist& list,
                        int ago);

  template <typename T>
  void compute_frame(FrameResults<T> output, const FrameInputs<T>& input);

  /**
   * @brief Evaluate a destination-grouped host graph on the model device.
   *
   * For an ordinary graph, graph_inputs packs the moments and conditions.
   * Optional halo inputs and the global atom count follow in archive order.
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
   * @param[in] world Partition communicator for feature exchange, or null.
   * @param[in] halo Exchange plan of the node set, or null on a single rank.
   */
  template <typename T>
  EnergyOutputs run_graph_payload(const GraphTensorPack& graph,
                                  const std::int64_t node_count,
                                  const std::int64_t nloc,
                                  const torch::Tensor& spin,
                                  const std::vector<T>& fparam,
                                  const std::vector<T>& aparam,
                                  const std::vector<double>& charge_spin,
                                  bool atomic_virial,
                                  const void* world = nullptr,
                                  const HaloTensors* halo = nullptr);
};

extern template class SpinModel<NativeSpinModel>;

}  // namespace deepmd::runtime
