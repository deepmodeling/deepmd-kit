// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <limits>
#include <numeric>
#include <string>
#include <vector>

#include "deeppot_universal_test_common.h"
#include "model_test_utils.h"

namespace deepmd_test {

template <typename T>
struct SpinFrame {
  std::vector<T> coord, spin, box;
  std::vector<int> types;
};

template <typename T>
SpinFrame<T> native_frame(const ExpectedRef& file) {
  return {file.get<T>("system", "coord"), file.get<T>("system", "spin"),
          file.get<T>("system", "box"), file.get<int>("system", "atype")};
}

template <typename T>
SpinFrame<T> virtual_frame() {
  return {universal::cast_values<T>(deeppot_coord()),
          {0.13, 0.02, 0.03, 0., 0., 0., 0., 0., 0., 0.14, 0.10, 0.12, 0., 0.,
           0., 0., 0., 0.},
          universal::cast_values<T>(deeppot_box()),
          deeppot_atype()};
}

template <typename T>
struct SpinOutput {
  double energy = std::numeric_limits<double>::quiet_NaN();
  std::vector<T> force, magnetic, virial, sites, tensors;

  template <typename U>
  void check(const SpinOutput<U>& ref,
             Tolerance tolerance = {epsilon<T>}) const {
    EXPECT_LT(std::abs(energy - ref.energy), tolerance(ref.energy));
    ASSERT_NO_FATAL_FAILURE(
        compare_field("force", force, ref.force, tolerance));
    ASSERT_NO_FATAL_FAILURE(
        compare_field("magnetic force", magnetic, ref.magnetic, tolerance));
    ASSERT_NO_FATAL_FAILURE(
        compare_field("virial", virial, ref.virial, tolerance));
  }

  template <typename U>
  void check_atomic(const SpinOutput<U>& ref,
                    Tolerance tolerance = {epsilon<T>}) const {
    compare_field("atomic energy", sites, ref.sites, tolerance);
    compare_field("atomic virial", tensors, ref.tensors, tolerance);
  }
};

template <typename T>
void read_spin_reference(SpinOutput<T>& ref,
                         const ExpectedRef& file,
                         const std::string& section,
                         std::size_t atoms) {
  SCOPED_TRACE(section);
  ref.sites = file.get<T>(section, "expected_e");
  ref.force = file.get<T>(section, "expected_f");
  ref.magnetic = file.get<T>(section, "expected_fm");
  ref.virial = file.get<T>(section, "expected_tot_v");
  ref.tensors = file.get<T>(section, "expected_atom_v");
  ASSERT_EQ(ref.sites.size(), atoms);
  ASSERT_EQ(ref.force.size(), atoms * 3);
  ASSERT_EQ(ref.magnetic.size(), atoms * 3);
  ASSERT_EQ(ref.virial.size(), 9u);
  ASSERT_EQ(ref.tensors.size(), atoms * 9);
  ref.energy = std::accumulate(ref.sites.begin(), ref.sites.end(), 0.);
}

}  // namespace deepmd_test
