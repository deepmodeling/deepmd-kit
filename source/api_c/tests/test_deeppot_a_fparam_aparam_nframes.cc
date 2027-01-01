// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <cstdio>

#include "deepmd.hpp"
#include "deeppot_multiframe_test_common.h"

#ifdef BUILD_TENSORFLOW
template <typename T>
class TestInferDeepPotAFparamAparamNFrames : public ::testing::Test {};

TYPED_TEST_SUITE(TestInferDeepPotAFparamAparamNFrames, ValueTypes);

TYPED_TEST(TestInferDeepPotAFparamAparamNFrames, frame_parameters) {
  using deepmd_test::multiframe::check_tensorflow;
  const char* source = "../../tests/infer/fparam_aparam.pbtxt";
  const char* model = "fparam_aparam.pb";
  deepmd::hpp::convert_pbtxt_to_pb(source, model);
  deepmd::hpp::DeepPot dp(model);
  std::remove(model);
  check_tensorflow<TypeParam, deepmd::hpp::InputNlist>(dp);
}
#endif
