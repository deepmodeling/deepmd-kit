// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
#include "kokkos_base.h"
#include "pair_deepmd.h"

namespace LAMMPS_NS {

class PairDeepMDKokkos : public PairDeepMD, public KokkosBase {
 public:
  PairDeepMDKokkos(LAMMPS*, ModelStyle);
  void init_style() override;
  int64_t prepare_frame(const StepParameters&) override;
  deepmd::Result submit_member(int index,
                               const OutputRequest&,
                               const StepParameters&) override;
  const HostOutput& read_member(int index,
                                deepmd::Result&,
                                const OutputRequest&,
                                bool report) override;
  void stage_forces() override;
  void tally() override;
  // CUDA extended lambdas require a public enclosing function.
  int64_t candidates(double cutoff);

  struct DeviceField {
    const double* real64 = nullptr;
    const float* real32 = nullptr;
    const uint8_t* valid = nullptr;
    KOKKOS_INLINE_FUNCTION
    double operator()(int64_t i) const {
      return real64 ? real64[i] : real32[i];
    }
  };

 private:
  using Indices = Kokkos::View<int64_t*, LMPDeviceType>;
  using Reals = Kokkos::View<double*, LMPDeviceType>;
  using Floats = Kokkos::View<float*, LMPDeviceType>;
  Indices rows, slots, types, offsets, sources, images;
  Reals positions, moments, cell, atomic, params;
  Floats positions32, moments32, cell32, atomic32, params32;
  Indices charge, ids, first_type;
  std::vector<Indices> type_maps;
  AtomMapping mapping;
  uint64_t generation = 0;
  bool compact = false;
  double candidate_radius = 0.;
  int64_t edge_count = 0;
  DeviceField forces, magnetic_forces;
  Kokkos::View<KK_ACC_FLOAT*, LMPDeviceType> pending;
  static DeviceField field(const DP_OutputView&, size_t count);
  void read_host(const DP_OutputView&,
                 int width,
                 std::vector<double>&,
                 std::vector<uint8_t>* valid = nullptr);
};

}  // namespace LAMMPS_NS
