// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <limits>
#include <vector>

#include "DeepPot.h"
#include "deeppot_multiframe_test_common.h"

namespace {

using deepmd_test::universal::Frame;
using deepmd_test::universal::read_reference;

template <typename T>
class TestInferDeepPotChgSpinPtExpt : public ::testing::Test {
 protected:
  deepmd::DeepPot dp;
  deepmd_test::ExpectedRef refs;

  void SetUp() override {
    dp.init("../../tests/infer/chg_spin.pt2");
    refs.load("../../tests/infer/chg_spin.expected");
  }
};

TYPED_TEST_SUITE(TestInferDeepPotChgSpinPtExpt, ValueTypes);

TYPED_TEST(TestInferDeepPotChgSpinPtExpt, explicit_and_default_inputs) {
  using VALUETYPE = TypeParam;
  EXPECT_EQ(this->dp.dim_chg_spin(), 2);
  for (bool periodic : {true, false}) {
    Frame<VALUETYPE> frame;
    if (!periodic) {
      frame.box.clear();
    }
    for (bool explicit_state : {false, true}) {
      const std::string section = periodic ? "" : "nopbc_";
      const auto key = section + (explicit_state ? "explicit" : "default");
      SCOPED_TRACE(key);
      const auto ref = read_reference(this->refs, key);
      const auto state = explicit_state ? std::vector<double>{1.0, 2.0}
                                        : std::vector<double>{};
      for (bool atomic : {false, true}) {
        frame.check(this->dp, ref, EPSILON, atomic, state);
        frame.template check_external<deepmd::InputNlist>(
            this->dp, ref, EPSILON, this->dp.cutoff(), periodic, atomic, state);
      }
    }
  }
}

TYPED_TEST(TestInferDeepPotChgSpinPtExpt, frame_states) {
  using deepmd_test::multiframe::join;
  Frame<TypeParam> frame;
  const auto xyz = join(frame.coord, frame.coord);
  const auto box = join(frame.box, frame.box);
  const auto first = read_reference(this->refs, "explicit");
  const auto second = read_reference(this->refs, "default");
  deepmd_test::multiframe::Results<TypeParam> out;
  this->dp.compute(out.energy, out.force, out.virial, xyz, frame.types, box, {},
                   {}, {1.0, 2.0});
  out.check(first, first, false);
  this->dp.compute(out.energy, out.force, out.virial, out.atom_energy,
                   out.atom_virial, xyz, frame.types, box, {}, {},
                   {1.0, 2.0, 0.0, 1.0});
  out.check(first, second, true);
  EXPECT_THROW(this->dp.compute(out.energy, out.force, out.virial, frame.coord,
                                frame.types, frame.box, {}, {}, {1, 2, 3}),
               deepmd::deepmd_exception);
}

TYPED_TEST(TestInferDeepPotChgSpinPtExpt, installed_state) {
  using VALUETYPE = TypeParam;
  auto& dp = this->dp;
  EXPECT_NO_THROW(dp.set_charge_spin({0.0, 1.0}));
  EXPECT_NO_THROW(dp.set_charge_spin({-100.0, 0.0}));
  EXPECT_NO_THROW(dp.set_charge_spin({99.0, 99.0}));
  dp.set_charge_spin({1.0, 2.0});

  Frame<VALUETYPE> frame;
  const auto ref = read_reference(this->refs, "explicit");
  frame.check(dp, ref, EPSILON, false);
  double installed, after_refusal;
  std::vector<VALUETYPE> force, virial;
  dp.compute(installed, force, virial, frame.coord, frame.types, frame.box);

  // The two entries select integer rows in half-open embedding table ranges.
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  for (const auto& state : std::vector<std::vector<double>>{{0.5, 1.0},
                                                            {0.0, 1.5},
                                                            {-101, 1},
                                                            {100, 1},
                                                            {0, -1},
                                                            {0, 100},
                                                            {nan, 1},
                                                            {0, nan},
                                                            {inf, 1},
                                                            {-inf, 1}}) {
    EXPECT_THROW(dp.set_charge_spin(state), deepmd::deepmd_exception);
    // A rejected state must leave the installed condition unchanged.
    dp.compute(after_refusal, force, virial, frame.coord, frame.types,
               frame.box);
    EXPECT_DOUBLE_EQ(installed, after_refusal);
  }
}

}  // namespace
