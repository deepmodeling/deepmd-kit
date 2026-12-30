// SPDX-License-Identifier: LGPL-3.0-or-later
// All Kokkos aliases require CUDA at runtime. For host evaluation, use
// deepmd or dpa4spin without a suffix.
#ifdef PAIR_CLASS
#ifdef LMP_KOKKOS
// clang-format off
PairStyle(dpa4spin/kk,PairDPA4SpinKokkos<LMPDeviceType>);
PairStyle(dpa4spin/kk/device,PairDPA4SpinKokkos<LMPDeviceType>);
PairStyle(dpa4spin/kk/host,PairDPA4SpinKokkos<LMPHostType>);
// clang-format on
#endif
#else

#ifdef LMP_KOKKOS

#ifndef LMP_PAIR_DPA4SPIN_KOKKOS_H
#define LMP_PAIR_DPA4SPIN_KOKKOS_H

#include "pair_dpa4spin.h"
#include "pair_model_kokkos.h"

namespace LAMMPS_NS {

// The native-spin input augments the compact graph with one Cartesian
// moment per model node. The model returns both spatial and magnetic force.
template <class DeviceType>
class PairDPA4SpinKokkos
    : public PairModelKokkos<DeviceType, PairDPA4Spin, true> {
  using Base = PairModelKokkos<DeviceType, PairDPA4Spin, true>;
  friend Base;

 public:
  explicit PairDPA4SpinKokkos(LAMMPS* lmp) : Base(lmp) {}
  void compute(int, int) override;
  void init_style() override;
  double memory_usage() override;
  // CUDA extended lambdas require public enclosing functions.
  const float* prepare_inputs(const ModelKokkosStep& frame);

 private:
  void evaluate_model(deepmd_compat::DeepSpin& model,
                      const ModelKokkosStep& frame,
                      const float* moment,
                      double* atomic_virial,
                      const DP_CanonicalStep* step);
  Kokkos::View<float*, DeviceType> d_moment;
};

}  // namespace LAMMPS_NS

#endif
#endif  // LMP_KOKKOS

#endif
