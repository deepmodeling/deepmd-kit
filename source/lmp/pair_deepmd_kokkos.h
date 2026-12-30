// SPDX-License-Identifier: LGPL-3.0-or-later
// The device pair style is available when the LAMMPS Kokkos package is enabled.
#ifdef PAIR_CLASS
#ifdef LMP_KOKKOS
// clang-format off
PairStyle(deepmd/kk,PairDeepMDKokkos<LMPDeviceType>);
PairStyle(deepmd/kk/device,PairDeepMDKokkos<LMPDeviceType>);
PairStyle(deepmd/kk/host,PairDeepMDKokkos<LMPHostType>);
// clang-format on
#endif
#else

#ifdef LMP_KOKKOS

#ifndef LMP_PAIR_DEEPMD_KOKKOS_H
#define LMP_PAIR_DEEPMD_KOKKOS_H

#include <array>
#include <optional>
#include <vector>

#include "canonical_slabs_kokkos.h"
#include "pair_deepmd.h"
#include "pair_model_kokkos.h"

#if defined(KOKKOS_ENABLE_CUDA) && defined(DEEPMD_CANONICAL_BINDING)
#include "compact_direct_graph_kokkos.h"
#endif

namespace LAMMPS_NS {

// The ordinary pair accepts explicit graphs and compact canonical graphs.
// A long-range head reads model positions and a periodic cell.
template <class DeviceType>
class PairDeepMDKokkos : public PairModelKokkos<DeviceType, PairDeepMD, false> {
  using Base = PairModelKokkos<DeviceType, PairDeepMD, false>;
  friend Base;

 public:
  explicit PairDeepMDKokkos(LAMMPS* lmp) : Base(lmp) {}
  void settings(int, char**) override;
  void init_style() override;
  void compute(int, int) override;
  double memory_usage() override;

  // CUDA extended lambdas require public enclosing functions.
  int build_edges_device();
  const double* model_node_positions();
  void reduce_node_virial();

 private:
  void retire_models() override;
  void prepare_images(const NeighListKokkos<DeviceType>&, ModelKokkosStep&);
#if defined(KOKKOS_ENABLE_CUDA) && defined(DEEPMD_CANONICAL_BINDING)
  CompactDirectRows<DeviceType> images;
  void evaluate_images(deepmd_compat::DeepPot&, const ModelKokkosStep&);
#endif
  struct Inputs {
    const double* positions = nullptr;
    std::array<double, 9> cell{};
    std::optional<deepmd_compat::InputNlist> comm;
    std::vector<double> atomic;
  };
  Inputs prepare_inputs(const ModelKokkosStep& frame);
  void evaluate_model(deepmd_compat::DeepPot& model,
                      const ModelKokkosStep& frame,
                      const Inputs& input,
                      double* atomic_virial,
                      const DP_CanonicalStep* step);

  std::optional<CanonicalSlabsKokkos<DeviceType> > slabs;
  Kokkos::View<double*, DeviceType> d_coord_model;

  // Explicit edge input uses src then dst in edge_index and one Cartesian
  // displacement per edge. The artifact fixes the displacement precision.
  Kokkos::View<int*, DeviceType> d_model_type;
  Kokkos::View<int*, DeviceType> d_edge_index;
  Kokkos::View<double*, DeviceType> d_edge_vec;
  Kokkos::View<float*, DeviceType> d_edge_vec_float;
  bool edge_vec_fp32 = false;
};

}  // namespace LAMMPS_NS

#endif
#endif  // LMP_KOKKOS

#endif
