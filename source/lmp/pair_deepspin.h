// SPDX-License-Identifier: LGPL-3.0-or-later
#ifdef PAIR_CLASS

PairStyle(deepspin, PairDeepSpin)

#else

#ifndef LMP_PAIR_NNP_SPIN_H
#define LMP_PAIR_NNP_SPIN_H

#include "model_frame.h"

namespace LAMMPS_NS {
class PairDeepSpin : public PairModelHost<deepmd_compat::DeepSpin> {
 public:
  PairDeepSpin(class LAMMPS*);
  void compute(int, int) override;
};

}  // namespace LAMMPS_NS

#endif
#endif
