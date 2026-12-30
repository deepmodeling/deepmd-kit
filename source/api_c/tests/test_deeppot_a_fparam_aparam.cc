// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include "deepmd.hpp"
#include "deeppot_universal_test_common.h"

template <typename T>
class TestInferDeepPotAFParamAParam : public ::testing::Test {};

TYPED_TEST_SUITE(TestInferDeepPotAFParamAParam, ValueTypes);

TYPED_TEST(TestInferDeepPotAFParamAParam, totals_and_atomic_outputs) {
  using VALUETYPE = TypeParam;
  deepmd::hpp::DeepPot dp("../../tests/infer/fparam_aparam.pt2");
  deepmd_test::universal::check_fparam<VALUETYPE, deepmd::hpp::InputNlist>(
      dp, EPSILON);
}
