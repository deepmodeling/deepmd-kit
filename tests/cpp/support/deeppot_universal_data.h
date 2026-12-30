// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <numeric>
#include <string>
#include <vector>

#include "expected_ref.h"
#include "periodic_neighbors.h"

namespace deepmd_test {

struct DeepPotRef {
  std::vector<double> atomic_energy;
  std::vector<double> force;
  std::vector<double> atomic_virial;
};

struct SeaMetadata {
  double cutoff = 6.0;
  int numb_types = 2;
  int numb_types_spin = 0;
  int dim_fparam = 0;
  int dim_aparam = 0;
  bool aparam_nall = false;
  bool has_default_fparam = false;
  std::string type_map = "O H";
};

inline const std::vector<int>& fparam_aparam_atype() {
  static const std::vector<int> atype = {0, 0, 0, 0, 0, 0};
  return atype;
}

inline const std::vector<double>& fparam_value() {
  static const std::vector<double> fparam = {0.25852028};
  return fparam;
}

inline const std::vector<double>& aparam_value() {
  static const std::vector<double> aparam = {
      0.25852028, 0.25852028, 0.25852028, 0.25852028, 0.25852028, 0.25852028};
  return aparam;
}

namespace universal {

inline DeepPotRef read_reference(const ExpectedRef& file,
                                 const std::string& section) {
  return {file.get(section, "expected_e"), file.get(section, "expected_f"),
          file.get(section, "expected_v")};
}

}  // namespace universal

inline const ExpectedRef& sea_data() {
  static const auto data = [] {
    ExpectedRef file;
    file.load(DP_TEST_MODELS "/deeppot_sea.expected");
    return file;
  }();
  return data;
}

inline const DeepPotRef& sea_deeppot_ref() {
  static const auto ref = universal::read_reference(sea_data(), "pbc");
  return ref;
}

inline const DeepPotRef& sea_deeppot_no_pbc_ref() {
  static const auto ref = universal::read_reference(sea_data(), "nopbc");
  return ref;
}

inline double total_energy(const DeepPotRef& ref) {
  return std::accumulate(ref.atomic_energy.begin(), ref.atomic_energy.end(),
                         0.0);
}

inline std::vector<double> total_virial(const DeepPotRef& ref) {
  std::vector<double> virial(9, 0.0);
  for (size_t atom = 0; atom < ref.atomic_energy.size(); ++atom) {
    for (size_t dd = 0; dd < 9; ++dd) {
      virial[dd] += ref.atomic_virial.at(atom * 9 + dd);
    }
  }
  return virial;
}

}  // namespace deepmd_test
