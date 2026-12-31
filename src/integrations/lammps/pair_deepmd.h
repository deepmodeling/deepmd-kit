// SPDX-License-Identifier: LGPL-3.0-or-later
#ifdef PAIR_CLASS

PairStyle(deepmd, PairDeepMD)

#else

#ifndef LMP_PAIR_NNP_H
#define LMP_PAIR_NNP_H

#include "pair_model_host.h"

namespace LAMMPS_NS {
class PairDeepMD : public PairModelHost<deepmd_compat::DeepPot> {
 public:
  PairDeepMD(class LAMMPS*);
  void init_style() override;
  double fparam_derivative(const ParameterReference& source, double delta);
};

}  // namespace LAMMPS_NS

#endif
#endif
