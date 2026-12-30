// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include "DeepPot.h"
#include "deeppot_multiframe_test_common.h"

template <typename T>
class TestInferDeepPotAFparamAparamNFrames : public ::testing::Test {};

TYPED_TEST_SUITE(TestInferDeepPotAFparamAparamNFrames, ValueTypes);

TYPED_TEST(TestInferDeepPotAFparamAparamNFrames, frame_parameters) {
  deepmd::DeepPot dp("../../tests/infer/fparam_aparam.pt2");
  deepmd_test::multiframe::check_parameters<TypeParam,
                                            deepmd::deepmd_exception>(dp);
}
