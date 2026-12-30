// SPDX-License-Identifier: LGPL-3.0-or-later
// Both neighbor-list paths must match the Ni-O exclusion reference.
// The periodic case also compares the result with the unmasked model.
#include <gtest/gtest.h>

#include <cmath>
#include <string>
#include <vector>

#include "DeepSpin.h"
#include "spin_reference.h"

namespace {
constexpr const char* kExclModel =
    DP_TEST_MODELS "/deeppot_dpa4_spin_pairexcl.pt2";
constexpr const char* kExclRef =
    DP_TEST_MODELS "/deeppot_dpa4_spin_pairexcl.expected";
constexpr const char* kBaseModel =
    DP_TEST_MODELS "/deeppot_dpa4_spin_graph.pt2";
}  // namespace

template <typename T>
class TestInferDeepSpinDpa4PairExcl : public ::testing::Test {};

TYPED_TEST_SUITE(TestInferDeepSpinDpa4PairExcl, ValueTypes);

TYPED_TEST(TestInferDeepSpinDpa4PairExcl, Inference) {
  using namespace deepmd_test;
  using T = TypeParam;
  deepmd::DeepSpin excluded(kExclModel), base(kBaseModel);
  ExpectedRef file;
  file.load(kExclRef);
  const auto frame = native_frame<T>(file);
  const auto& [coord, spin, box, types] = frame;
  SpinOutput<T> periodic, cluster, result, baseline, external;
  ASSERT_NO_FATAL_FAILURE(
      read_spin_reference(periodic, file, "pbc", types.size()));
  ASSERT_NO_FATAL_FAILURE(
      read_spin_reference(cluster, file, "nopbc", types.size()));
  excluded.compute(result.energy, result.force, result.magnetic, result.virial,
                   coord, spin, types, box);
  ASSERT_NO_FATAL_FAILURE(result.check(periodic));

  // Both models share their weights. Dropping Ni-O edges must change
  // the energy and forces independently of the reference comparison.
  base.compute(baseline.energy, baseline.force, baseline.magnetic,
               baseline.virial, coord, spin, types, box);
  EXPECT_GT(std::abs(result.energy - baseline.energy), 1e-6);
  ASSERT_EQ(baseline.force.size(), result.force.size());
  double max_diff = 0.;
  for (std::size_t i = 0; i < baseline.force.size(); ++i) {
    max_diff = std::max<double>(max_diff,
                                std::abs(baseline.force[i] - result.force[i]));
  }
  EXPECT_GT(max_diff, 1e-6);

  // A complete list without periodic images represents the isolated cluster.
  NeighborRows rows(full_neighbors(types.size()));
  auto list = rows.view();
  excluded.compute(external.energy, external.force, external.magnetic,
                   external.virial, coord, spin, types, {}, 0, list, 0);
  external.check(cluster);
}
