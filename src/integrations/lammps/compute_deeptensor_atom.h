// SPDX-License-Identifier: LGPL-3.0-or-later
#ifdef COMPUTE_CLASS
// clang-format off
ComputeStyle(deeptensor/atom, ComputeDeeptensorAtom)
// clang-format on
#else

#ifndef LMP_COMPUTE_DEEPTENSOR_ATOM_H
#define LMP_COMPUTE_DEEPTENSOR_ATOM_H

#include <string>
#include <utility>
#include <vector>

#include "compute.h"
#include "model_common.h"
#ifdef DP_USE_CXX_API
#include "deepmd/DeepTensor.h"
#endif

namespace LAMMPS_NS {

class ComputeDeeptensorAtom : public Compute {
 public:
  ComputeDeeptensorAtom(class LAMMPS*, int, char**);
  ~ComputeDeeptensorAtom() override;
  void init() override;
  void init_list(int, class NeighList*) override;
  void compute_peratom() override;
  double memory_usage() override;
  const std::string& model_path() const { return input_path; }

 private:
  deepmd_compat::DeepTensor model;
  std::string input_path;
  std::vector<int> type_map;
  NeighList* list = nullptr;
  std::pair<double, bool> list_coverage{};
  int request_id = 0;
  int nmax = 0;
};

}  // namespace LAMMPS_NS

#endif
#endif
