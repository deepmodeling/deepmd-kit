// SPDX-License-Identifier: LGPL-3.0-or-later
#ifdef PAIR_CLASS
// clang-format off
PairStyle(dpa4spin,PairDPA4Spin);
// clang-format on
#else

#ifndef LMP_PAIR_DPA4SPIN_H
#define LMP_PAIR_DPA4SPIN_H

#include "model_frame.h"

namespace LAMMPS_NS {

// Host pair style for native-spin models, where the magnetic moment enters the
// descriptor as an equivariant input and there are no virtual atoms. Either
// graph lower the scheme defines is served; the artifact declares which one
// and the backend branches on it.
//
// Coordinates and moments are marshaled to the host neighbor-list interface of
// the model, which returns the per-atom force, magnetic force, energy and
// virial. Under domain decomposition the model reports extended (local plus
// ghost) force and magnetic force. The spin atom style returns the ghost
// contributions with pair Newton on, and the pair does so with it off.
//
// The first model drives the dynamics; the further models of an ensemble are
// evaluated on the same neighbor list at the steps that write the model
// deviation. All models use the same frame and atomic parameters and charge
// state.
//
// The device-resident variant is ``dpa4spin/kk``; it needs the compact
// canonical artifact and evaluates it without the per-step host marshaling.
class PairDPA4Spin : public PairModelHost<deepmd_compat::DeepSpin> {
 public:
  PairDPA4Spin(class LAMMPS*);

  // Request the neighbor list and reject every setting the scheme cannot
  // serve. The Kokkos variant chains through this method and then adds the
  // requirements of device residency.
  void init_style() override;
  void compute(int, int) override;

 protected:
  void parse_options(int narg, char** arg, int iarg, Keyword is_key) override;
};

}  // namespace LAMMPS_NS

#endif
#endif
