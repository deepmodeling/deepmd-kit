// SPDX-License-Identifier: LGPL-3.0-or-later
#ifdef PAIR_CLASS
// clang-format off
PairStyle(dpa4spin,PairDPA4Spin);
// clang-format on
#else

#ifndef LMP_PAIR_DPA4SPIN_H
#define LMP_PAIR_DPA4SPIN_H

#include "pair_model_host.h"

namespace LAMMPS_NS {

// The host and Kokkos styles require one Cartesian moment per model node.
class PairDPA4Spin : public PairModelHost<deepmd_compat::DeepSpin> {
 public:
  PairDPA4Spin(class LAMMPS*);

  void init_style() override;
};

}  // namespace LAMMPS_NS

#endif
#endif
