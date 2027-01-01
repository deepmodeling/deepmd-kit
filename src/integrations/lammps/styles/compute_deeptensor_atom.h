// SPDX-License-Identifier: LGPL-3.0-or-later
#ifndef LMP_COMPUTE_DEEPTENSOR_ATOM_H
#define LMP_COMPUTE_DEEPTENSOR_ATOM_H

#include <string>
#include <utility>
#include <vector>

#include "compute.h"
#include "frame.h"

namespace LAMMPS_NS {

class ComputeDeeptensorAtom : public Compute {
 public:
  ComputeDeeptensorAtom(class LAMMPS*, int, char**);
  ~ComputeDeeptensorAtom() override;
  void init() override;
  void setup() override;
  void init_list(int, class NeighList*) override;
  void compute_peratom() override;
  double memory_usage() override;
  const std::string& model_path() const { return input_path; }

 private:
  std::optional<Model> model;
  HostFrame frame;
  OutputRequest request;
  double unit = 1.;
  std::vector<double> values;
  std::vector<uint8_t> valid;
  std::string input_path;
  NeighList* list = nullptr;
  std::pair<double, bool> list_coverage{};
  int request_id = 0;
  int nmax = 0;
};

}  // namespace LAMMPS_NS

#endif
