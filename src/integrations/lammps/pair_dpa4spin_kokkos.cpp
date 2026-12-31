// SPDX-License-Identifier: LGPL-3.0-or-later
#ifdef LMP_KOKKOS
#include "pair_dpa4spin_kokkos.h"

#include <cstddef>

#include "atom.h"
#include "atom_kokkos.h"
#include "atom_masks.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "kokkos.h"
#include "neigh_list_kokkos.h"
#include "neigh_request.h"
#include "neighbor.h"

using namespace LAMMPS_NS;

template <class DeviceType>
double PairDPA4SpinKokkos<DeviceType>::memory_usage() {
  return Base::memory_usage() + compact_view_bytes(d_moment);
}

template <class DeviceType>
void PairDPA4SpinKokkos<DeviceType>::init_style() {
  // Full neighbor-list request and the shared native-spin contract.
  PairDPA4Spin::init_style();

  // Spatial and spin fields must have independent DualView ownership flags.
  // Otherwise clearing magnetic forces can discard migrated atom velocities.
  static_assert(((X_MASK | V_MASK | F_MASK) & (SP_MASK | FM_MASK | FML_MASK)) ==
                0);

  // The device interface passes the moments alongside a compact graph.
  this->init_graph([&](const deepmd_compat::DeepSpin& model,
                       std::size_t index) {
    if (!model.uses_canonical_graph_inference()) {
      this->error->all(
          FLERR,
          "Model {} lacks a compact canonical graph. dpa4spin/kk requires "
          "every model to be frozen with one. For native-spin models frozen "
          "with a regular graph, use pair_style dpa4spin.",
          index);
    }
  });
}

template <class DeviceType>
void PairDPA4SpinKokkos<DeviceType>::compute(int eflag, int vflag) {
  this->compute_device(*this, eflag, vflag);
}

template <class DeviceType>
const float* PairDPA4SpinKokkos<DeviceType>::prepare_inputs(
    const ModelKokkosStep& frame) {
  const int rows = frame.rows;
  const int nnode_model = this->compact_graph.nodes.total;
  if (d_moment.extent(0) < 3 * static_cast<std::size_t>(rows)) {
    d_moment = Kokkos::View<float*, DeviceType>(
        "dpa4spin/kk:moment", 3 * static_cast<std::size_t>(rows));
  }
  // LAMMPS stores the moment as a unit direction and its magnitude; the
  // artifact consumes the product. Ghost rows repeat their owner's value,
  // which the ``sp`` forward communication has already refreshed, so the
  // moment needs no exchange of its own.
  this->atomKK->sync(this->execution_space, SP_MASK);
  auto sp = this->atomKK->k_sp.template view<DeviceType>();
  auto moment = d_moment;
  auto model2loc = this->compact_graph.nodes.d_model2loc;
  Kokkos::parallel_for(
      "dpa4spin/kk:moment", Kokkos::RangePolicy<DeviceType>(0, rows),
      KOKKOS_LAMBDA(const int m) {
        const auto offset = 3 * static_cast<std::size_t>(m);
        if (m >= nnode_model) {
          for (int d = 0; d < 3; ++d) {
            moment(offset + d) = 0;
          }
          return;
        }
        const int i = model2loc(m);
        const auto norm = sp(i, 3);
        moment(offset + 0) = static_cast<float>(sp(i, 0) * norm);
        moment(offset + 1) = static_cast<float>(sp(i, 1) * norm);
        moment(offset + 2) = static_cast<float>(sp(i, 2) * norm);
      });
  return d_moment.data();
}

template <class DeviceType>
void PairDPA4SpinKokkos<DeviceType>::evaluate_model(
    deepmd_compat::DeepSpin& model,
    const ModelKokkosStep& frame,
    const float* moment,
    const DP_CanonicalStep* step) {
  const auto& graph = this->compact_graph;
  const auto& outputs = frame.outputs;
  const auto [halo, source_row_ptr, source_order] =
      frame.partition.for_model(model, graph, outputs.atomic_virial);
  DP_CanonicalStep mapping{};
  if (!step) {
    graph.nodes.bind_types(mapping);
  }
  model.compute_canonical_graph_gpu(
      outputs.energy ? this->d_atom_energy.data() : nullptr,
      step ? nullptr : this->d_out_force.data(),
      step ? nullptr : this->d_out_force_mag.data(),
      outputs.global_virial ? this->d_graph_virial.data() : nullptr,
      outputs.atomic_virial ? this->d_atom_virial.data() : nullptr,
      graph.d_model_type.data(), graph.d_source.data(), DP_CANONICAL_INDEX32,
      graph.d_edge_vec.data(), graph.d_destination_row_ptr.data(),
      source_row_ptr, source_order, moment,
      halo ? static_cast<void*>(&this->world) : nullptr, halo,
      graph.nodes.owned, frame.rows, graph.edge_storage, frame.stream,
      step ? step : &mapping);
}

namespace LAMMPS_NS {
template class PairDPA4SpinKokkos<LMPDeviceType>;
#ifdef LMP_KOKKOS_GPU
template class PairDPA4SpinKokkos<LMPHostType>;
#endif
}  // namespace LAMMPS_NS

#endif  // LMP_KOKKOS
