// SPDX-License-Identifier: LGPL-3.0-or-later
#ifndef LMP_COMPUTE_DEEPMD_FPARAM_DEDN_H
#define LMP_COMPUTE_DEEPMD_FPARAM_DEDN_H

#include "compute.h"
#include "parameter_source.h"

namespace LAMMPS_NS {
class PairDeepMDHost;

class ComputeDeepmdFparamDedn : public Compute {
 public:
  ComputeDeepmdFparamDedn(class LAMMPS*, int, char**);
  void init() override;
  double compute_scalar() override;

 private:
  ParameterReference source;
  double delta = 1.0e-6;
  PairDeepMDHost* pair = nullptr;
  bool evaluating = false;
};

}  // namespace LAMMPS_NS

#endif
