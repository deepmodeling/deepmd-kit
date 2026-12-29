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
  void init_style() override;
  double init_one(int, int) override;
  void compute(int, int) override;

 private:
  void parse_options(int narg, char** arg, int iarg, Keyword is_key) override;
  double max_virtual_offset() const;
  std::vector<double> virtual_scale;
  double offset_limit = 0.;
};

}  // namespace LAMMPS_NS

#endif
#endif
