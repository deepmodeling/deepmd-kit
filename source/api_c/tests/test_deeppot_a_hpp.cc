// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <vector>

#include "deepmd.hpp"
#include "deeppot_universal_test_common.h"

template <typename T>
class TestInferDeepPotAHPP : public ::testing::Test {};

TYPED_TEST_SUITE(TestInferDeepPotAHPP, ValueTypes);

TYPED_TEST(TestInferDeepPotAHPP, totals_and_atomic_outputs) {
  using VALUETYPE = TypeParam;
  deepmd::hpp::DeepPot dp("../../tests/infer/deeppot_sea.pt2");
  deepmd_test::universal::check_sea<VALUETYPE, deepmd::hpp::InputNlist>(
      dp, EPSILON);
  dp.print_summary("");
  const auto cell = deepmd_test::universal::cast_values<VALUETYPE>(
      deepmd_test::deeppot_box());
  double energy;
  std::vector<VALUETYPE> force, virial;
  EXPECT_THROW(dp.compute(energy, force, virial, {}, {}, cell),
               deepmd::hpp::deepmd_exception);
}
