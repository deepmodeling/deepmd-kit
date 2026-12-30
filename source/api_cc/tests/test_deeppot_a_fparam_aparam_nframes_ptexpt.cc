// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <vector>

#include "DeepPot.h"
#include "deeppot_multiframe_test_common.h"

#if defined(BUILD_PYTORCH) && BUILD_PT_EXPT
template <typename T>
class TestInferDeepPotAFparamAparamNFramesPtExpt : public ::testing::Test {};

TYPED_TEST_SUITE(TestInferDeepPotAFparamAparamNFramesPtExpt, ValueTypes);

TYPED_TEST(TestInferDeepPotAFparamAparamNFramesPtExpt, frame_parameters) {
  using namespace deepmd_test::multiframe;
  using deepmd_test::universal::cast_values;

  deepmd::DeepPot dp("../../tests/infer/fparam_aparam.pt2");
  deepmd_test::ExpectedRef file;
  file.load("../../tests/infer/fparam_aparam.expected");
  const auto ref = deepmd_test::universal::read_reference(file, "default");
  for (bool share_frame : {false, true}) {
    SCOPED_TRACE(share_frame ? "shared fparam" : "per-frame fparam");
    for (bool share_sites : {false, true}) {
      SCOPED_TRACE(share_sites ? "shared aparam" : "per-frame aparam");
      const ParameterBatch<TypeParam> batch(dp, ref, share_frame, share_sites);
      check_standalone(dp, batch);
    }
  }

  const auto coord = cast_values<TypeParam>(deepmd_test::deeppot_coord());
  const auto box = cast_values<TypeParam>(deepmd_test::deeppot_box());
  const auto fparam = cast_values<TypeParam>(deepmd_test::fparam_value());
  const auto aparam = cast_values<TypeParam>(deepmd_test::aparam_value());
  auto invalid = join(aparam, aparam);
  invalid.push_back(0);
  Results<TypeParam> out;
  EXPECT_THROW(dp.compute(out.energy, out.force, out.virial, join(coord, coord),
                          deepmd_test::fparam_aparam_atype(), join(box, box),
                          join(fparam, fparam), invalid),
               deepmd::deepmd_exception);
}
#endif
