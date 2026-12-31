// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <cmath>
#include <string>
#include <vector>

#include "DeepSpin.h"
#include "deeppot_multiframe_test_common.h"
#include "spin_reference.h"

namespace {
using namespace deepmd_test;

template <typename T>
class TestInferNativeSpinDpa4c : public ::testing::Test {
 protected:
  deepmd::DeepSpin dp;
  SpinFrame<T> frame;
  std::vector<T> coord_alt, fparam, aparam;
  std::vector<double> state, other;
  SpinOutput<T> first, second, changed;

  void SetUp() override {
#ifndef DEEPMD_TORCH_HAS_CUDA
    GTEST_SKIP() << "Native-spin DPA4C requires CUDA operators";
#endif
    dp.init(DP_TEST_MODELS "/deeppot_dpa4c_spin_graph.pt2");
    ExpectedRef file;
    file.load(DP_TEST_MODELS "/deeppot_dpa4c_spin_graph.expected");
    frame = native_frame<T>(file);
    coord_alt = file.get<T>("system", "coord_alt");
    fparam = file.get<T>("system", "fparam");
    aparam = file.get<T>("system", "aparam");
    state = file.get("system", "charge_spin");
    other = file.get("system", "other_charge_spin");
    const auto atoms = frame.types.size();
    ASSERT_NO_FATAL_FAILURE(read_spin_reference(first, file, "frame0", atoms));
    ASSERT_NO_FATAL_FAILURE(read_spin_reference(second, file, "frame1", atoms));
    ASSERT_NO_FATAL_FAILURE(
        read_spin_reference(changed, file, "frame0_other_state", atoms));
    ASSERT_GT(std::abs(first.energy - changed.energy),
              std::max(1e-6, 2 * epsilon<T>));
  }

  void check_frames() {
    using multiframe::join;
    const auto spins = join(frame.spin, frame.spin);
    const auto cells = join(frame.box, frame.box);
    const auto batch = [&](const std::vector<T>& next, const std::vector<T>& fp,
                           const std::vector<T>& ap,
                           const std::vector<double>& conditions,
                           const SpinOutput<T>& ref) {
      std::vector<double> energy;
      std::vector<T> force, magnetic, virial;
      dp.compute(energy, force, magnetic, virial, join(frame.coord, next),
                 spins, frame.types, cells, fp, ap, conditions);
      compare_field("energy", energy,
                    std::vector<double>{first.energy, ref.energy},
                    {epsilon<T>});
      compare_field("force", force, join(first.force, ref.force), {epsilon<T>});
      compare_field("magnetic force", magnetic,
                    join(first.magnetic, ref.magnetic), {epsilon<T>});
      compare_field("virial", virial, join(first.virial, ref.virial),
                    {epsilon<T>});
      return energy;
    };
    const auto repeated =
        batch(coord_alt, join(fparam, fparam), join(aparam, aparam),
              join(state, state), second);
    const auto shared = batch(coord_alt, fparam, aparam, state, second);
    ASSERT_EQ(repeated.size(), 2u);
    ASSERT_EQ(shared.size(), 2u);
    EXPECT_DOUBLE_EQ(shared[0], repeated[0]);
    EXPECT_DOUBLE_EQ(shared[1], repeated[1]);
    batch(frame.coord, join(fparam, fparam), join(aparam, aparam),
          join(state, other), changed);
    for (const bool atomic : {false, true}) {
      SCOPED_TRACE(atomic ? "aparam" : "fparam");
      auto fp = fparam, ap = aparam;
      (atomic ? ap : fp).at(0) += 1;
      SpinOutput<T> ref;
      dp.compute(ref.energy, ref.force, ref.magnetic, ref.virial, frame.coord,
                 frame.spin, frame.types, frame.box, fp, ap, state);
      ASSERT_GT(std::abs(ref.energy - first.energy), 2 * epsilon<T>);
      batch(frame.coord, join(fparam, fp), join(aparam, ap), state, ref);
    }
  }

  void check_charge_spin() {
    const auto check = [&](const SpinOutput<T>& ref, const auto&... condition) {
      SpinOutput<T> output;
      dp.compute(output.energy, output.force, output.magnetic, output.virial,
                 frame.coord, frame.spin, frame.types, frame.box, fparam,
                 aparam, condition...);
      output.check(ref);
    };
    check(first, state);
    check(changed, other);
    check(first);
    dp.set_charge_spin(other);
    check(changed);
  }
  void check_filtered_empty_fparam() {
    const std::vector<int> types{-1};
    const std::vector<T> coords(3, T{});
    const std::vector<T> spins(3, T{});
    const std::vector<T> box;
    const std::vector<T> atomic(dp.dim_aparam(), T{});
    deepmd::InputNlist list;
    for (const std::size_t width :
         {std::size_t{0}, std::size_t{1}, std::size_t{2}, std::size_t{3}}) {
      const std::vector<T> fp(width, T{});
      for (const bool external : {false, true}) {
        std::vector<double> energy;
        std::vector<T> force, magnetic, virial;
        const auto run = [&] {
          if (external) {
            dp.compute(energy, force, magnetic, virial, coords, spins, types,
                       box, 0, list, 0, fp, atomic);
          } else {
            dp.compute(energy, force, magnetic, virial, coords, spins, types,
                       box, fp, atomic);
          }
        };
        if (width == static_cast<std::size_t>(dp.dim_fparam())) {
          ASSERT_NO_THROW(run());
          EXPECT_EQ(energy, (std::vector<double>{0.0}));
          EXPECT_EQ(force, (std::vector<T>(3, T{})));
          EXPECT_EQ(magnetic, (std::vector<T>(3, T{})));
          EXPECT_EQ(virial, (std::vector<T>(9, T{})));
        } else {
          EXPECT_THROW(run(), deepmd::deepmd_exception);
        }
      }
    }
  }
};

TYPED_TEST_SUITE(TestInferNativeSpinDpa4c, ValueTypes);

TYPED_TEST(TestInferNativeSpinDpa4c, Inference) {
  std::string type_map;
  this->dp.get_type_map(type_map);
  EXPECT_EQ(type_map, "Ni O");
  ASSERT_NO_FATAL_FAILURE(this->check_frames());
  this->check_charge_spin();
  this->check_filtered_empty_fparam();
}
}  // namespace
