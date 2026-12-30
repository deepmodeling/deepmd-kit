// SPDX-License-Identifier: LGPL-3.0-or-later
#ifdef PAIR_CLASS

PairStyle(deepmd, PairDeepMD)

#else

#ifndef LMP_PAIR_NNP_H
#define LMP_PAIR_NNP_H

#include "model_frame.h"

namespace LAMMPS_NS {
class PairDeepMD : public PairModelHost<deepmd_compat::DeepPot> {
 public:
  PairDeepMD(class LAMMPS*);
  void init_style() override;
  double eval_energy_with_fparam(const std::vector<double>& fparam_override);

 protected:
  // Assemble the send/recv swap metadata (a comm-only neighbor list; its
  // geometry fields are unused) for the device-resident message-passing path,
  // where ghost features are exchanged across ranks inside the forward pass.
  deepmd_compat::InputNlist make_comm_nlist();
};

}  // namespace LAMMPS_NS

#endif
#endif
