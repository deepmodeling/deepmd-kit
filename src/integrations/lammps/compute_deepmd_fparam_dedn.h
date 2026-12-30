// SPDX-License-Identifier: LGPL-3.0-or-later
#ifdef COMPUTE_CLASS
// clang-format off
ComputeStyle(deepmd/fparam/dedn, ComputeDeepmdFparamDedn)
// clang-format on
#else

#ifndef LMP_COMPUTE_DEEPMD_FPARAM_DEDN_H
#define LMP_COMPUTE_DEEPMD_FPARAM_DEDN_H

#include <string>
#include <variant>

#include "compute.h"
#include "parameter_source.h"

namespace LAMMPS_NS {
class PairDeepMD;

class ComputeDeepmdFparamDedn : public Compute {
 public:
  ComputeDeepmdFparamDedn(class LAMMPS*, int, char**);
  void init() override;
  double compute_scalar() override;

 private:
  std::variant<std::string, ParameterReference> source;
  double delta = 1.0e-6;
  PairDeepMD* pair = nullptr;
  bool evaluating = false;

  double get_source_value();
};

}  // namespace LAMMPS_NS

#endif
#endif
