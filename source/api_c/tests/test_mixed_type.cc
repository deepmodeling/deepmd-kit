// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include "deepmd.hpp"
#include "deeppot_multiframe_test_common.h"

template <typename T>
class TestInferMixedType : public ::testing::Test {};

TYPED_TEST_SUITE(TestInferMixedType, ValueTypes);

TYPED_TEST(TestInferMixedType, frame_and_atom_order) {
  deepmd::hpp::DeepPot dp("../../tests/infer/deeppot_sea.pt2");
  for (bool padded : {false, true}) {
    SCOPED_TRACE(padded ? "virtual atoms" : "permuted atoms");
    deepmd_test::multiframe::check_mixed_types<TypeParam>(dp, padded);
  }
}
