// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "deeppot_universal_test_common.h"

namespace deepmd_test::long_range {

constexpr const char* kModelPath =
    DP_TEST_MODELS "/deeppot_dpa4c_long_range.pt2";
constexpr const char* kRefPath =
    DP_TEST_MODELS "/deeppot_dpa4c_long_range.expected";
constexpr const char* kCompressedModelPath =
    DP_TEST_MODELS "/deeppot_dpa4c_long_range_compressed.pt2";
constexpr const char* kCompressedRefPath =
    DP_TEST_MODELS "/deeppot_dpa4c_long_range_compressed.expected";
constexpr const char* kPeriodicModelPath =
    DP_TEST_MODELS "/deeppot_dpa4c_long_range_periodic.pt2";
constexpr const char* kPeriodicRefPath =
    DP_TEST_MODELS "/deeppot_dpa4c_long_range_periodic.expected";
constexpr const char* kPeriodicCompressedModelPath =
    DP_TEST_MODELS "/deeppot_dpa4c_long_range_periodic_compressed.pt2";
constexpr const char* kPeriodicCompressedRefPath =
    DP_TEST_MODELS "/deeppot_dpa4c_long_range_periodic_compressed.expected";
constexpr const char* kPeriodicMeshRefPath =
    DP_TEST_MODELS "/deeppot_dpa4c_long_range_periodic_mesh.expected";

inline const std::vector<double> kBox = {13., 0.,   0.,  0.6, 12.5,
                                         0.,  -0.4, 0.8, 13.5};

template <typename T>
inline constexpr double tolerance = std::is_same_v<T, double> ? 1e-8 : 1e-4;

// The full neighbor list of a non-periodic system within ``rc``: every atom
// is local, so the list holds no ghost.
template <typename T>
std::vector<std::vector<int>> nopbc_nlist(const std::vector<T>& coord,
                                          const double rc) {
  const int natoms = static_cast<int>(coord.size() / 3);
  std::vector<std::vector<int>> nlist(natoms);
  for (int ii = 0; ii < natoms; ++ii) {
    for (int jj = 0; jj < natoms; ++jj) {
      double r2 = 0.;
      for (int dd = 0; dd < 3; ++dd) {
        const double diff = coord[ii * 3 + dd] - coord[jj * 3 + dd];
        r2 += diff * diff;
      }
      if (jj != ii && r2 < rc * rc) {
        nlist[ii].push_back(jj);
      }
    }
  }
  return nlist;
}

template <typename T, typename Model>
void check_cluster(Model& model, const DeepPotRef& expected) {
  universal::Frame<T> frame;
  frame.box.clear();
  frame.check(model, expected, tolerance<T>, false);
}

}  // namespace deepmd_test::long_range
