// SPDX-License-Identifier: LGPL-3.0-or-later
// Per-call charge and multiplicity select the state of a native-spin DPA4
// model. Both standalone and external neighbor lists must reproduce each
// reference state and use the stored default for an empty condition.
#include <gtest/gtest.h>

#include <cmath>
#include <string>
#include <vector>

#include "DeepSpin.h"
#include "spin_reference.h"

namespace {
constexpr const char* kRefPath =
    DP_TEST_MODELS "/deeppot_dpa4_spin_chgspin.expected";
constexpr const char* kModelPath =
    DP_TEST_MODELS "/deeppot_dpa4_spin_chgspin.pt2";

constexpr double kMinChgSpinGap = 1e-3;

template <typename T>
class TestInferDeepSpinDpa4ChgSpin : public ::testing::Test {};

TYPED_TEST_SUITE(TestInferDeepSpinDpa4ChgSpin, ValueTypes);

TYPED_TEST(TestInferDeepSpinDpa4ChgSpin, Inference) {
  using namespace deepmd_test;
  using T = TypeParam;
  deepmd::DeepSpin dp(kModelPath);
  EXPECT_EQ(dp.dim_chg_spin(), 2);
  EXPECT_EQ(dp.get_use_spin(), (std::vector<bool>{true, false}));
  ExpectedRef file;
  file.load(kRefPath);
  const auto frame = native_frame<T>(file);
  const auto state = file.get("system", "charge_spin");
  const auto other = file.get("system", "other_charge_spin");
  const auto check = [&](const std::string& boundary,
                         const std::vector<T>& cell, const auto&... list) {
    SCOPED_TRACE(boundary);
    SpinOutput<T> stored, explicit_ref;
    ASSERT_NO_FATAL_FAILURE(read_spin_reference(
        stored, file, boundary + "_default", frame.types.size()));
    ASSERT_NO_FATAL_FAILURE(read_spin_reference(
        explicit_ref, file, boundary + "_explicit", frame.types.size()));
    ASSERT_GT(std::abs(explicit_ref.energy - stored.energy), kMinChgSpinGap);

    SpinOutput<T> initial, changed, omitted, atomic;
    if (!cell.empty()) {
      dp.compute(initial.energy, initial.force, initial.magnetic,
                 initial.virial, frame.coord, frame.spin, frame.types, cell, {},
                 {}, state);
    } else {
      dp.compute(initial.energy, initial.force, initial.magnetic,
                 initial.virial, frame.coord, frame.spin, frame.types, cell,
                 list...);
    }
    initial.check(stored);
    dp.compute(changed.energy, changed.force, changed.magnetic, changed.virial,
               frame.coord, frame.spin, frame.types, cell, list..., {}, {},
               other);
    changed.check(explicit_ref);
    EXPECT_GT(std::abs(changed.energy - initial.energy), kMinChgSpinGap);
    // A per-call condition leaves the stored default intact.
    dp.compute(omitted.energy, omitted.force, omitted.magnetic, omitted.virial,
               frame.coord, frame.spin, frame.types, cell, list...);
    omitted.check(stored);
    dp.compute(atomic.energy, atomic.force, atomic.magnetic, atomic.virial,
               atomic.sites, atomic.tensors, frame.coord, frame.spin,
               frame.types, cell, list..., {}, {}, other);
    atomic.check(explicit_ref);
    atomic.check_atomic(explicit_ref);
  };
  check("pbc", frame.box);
  NeighborRows rows(full_neighbors(frame.types.size()));
  const auto list = rows.view();
  check("nopbc", {}, 0, list, 0);
  SpinOutput<T> invalid;
  EXPECT_THROW(dp.compute(invalid.energy, invalid.force, invalid.magnetic,
                          invalid.virial, frame.coord, frame.spin, frame.types,
                          frame.box, {}, {}, {1., 2., 3.}),
               deepmd::deepmd_exception);
}
}  // namespace
