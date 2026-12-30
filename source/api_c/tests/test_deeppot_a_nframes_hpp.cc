// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <vector>

#include "deepmd.hpp"
#include "deeppot_multiframe_test_common.h"

TEST(TestHppFrameLayout, validates_frames_before_inference) {
  using deepmd::hpp::deepmd_exception;
  deepmd::hpp::DeepPot dp("../../tests/infer/deeppot_sea.pt2");
  const std::vector<int> types = {0, 1};
  const std::vector<double> coord = {0, 0, 0, 1, 0, 0, 0, 0, 0, 2, 0, 0};
  const std::vector<double> box = {13, 0, 0, 0, 13, 0, 0, 0, 13};
  std::vector<double> energy, force, virial, atom_energy, atom_virial;
  double guarded_energy[2] = {0, 123};
  EXPECT_THROW(dp.compute(guarded_energy[0], force, virial, coord, types, {}),
               deepmd_exception);
  EXPECT_EQ(guarded_energy[1], 123);
  EXPECT_THROW(dp.compute(energy, force, virial, {0, 0, 0}, types, {}),
               deepmd_exception);
  EXPECT_THROW(dp.compute(energy, force, virial, atom_energy, atom_virial,
                          coord, types, box),
               deepmd_exception);
  EXPECT_THROW(
      dp.compute_mixed_type(energy, force, virial, 0, coord, types, {}),
      deepmd_exception);
  EXPECT_THROW(dp.compute_mixed_type(energy, force, virial, 2, coord,
                                     {0, 1, 0, 1, 0}, {}),
               deepmd_exception);
  EXPECT_TRUE(energy.empty());
  EXPECT_TRUE(force.empty());

  deepmd::hpp::InputNlist list;
  dp.compute(energy, force, virial, atom_energy, atom_virial, {}, {}, {}, 0,
             list, 0);
  EXPECT_EQ(energy, std::vector<double>{0});
  EXPECT_EQ(virial, std::vector<double>(9, 0));
  EXPECT_TRUE(force.empty());
  EXPECT_TRUE(atom_energy.empty());
  EXPECT_TRUE(atom_virial.empty());

  // A caller-supplied list describes one frame, even if both configurations
  // have exactly the same neighbors.
  int centers[2], counts[2];
  int* first[2];
  std::vector<std::vector<int>> rows = {{1}, {0}};
  deepmd::hpp::InputNlist external(2, centers, counts, first);
  deepmd::hpp::convert_nlist(external, rows);
  EXPECT_THROW(
      dp.compute(energy, force, virial, coord, types, {}, 0, external, 0),
      deepmd_exception);
}

template <typename T>
class TestInferDeepPotANFrames : public ::testing::Test {};

TYPED_TEST_SUITE(TestInferDeepPotANFrames, ValueTypes);

TYPED_TEST(TestInferDeepPotANFrames, totals_and_atomic_outputs) {
  deepmd::hpp::DeepPot dp("../../tests/infer/deeppot_sea.pt2");
  deepmd_test::multiframe::check_frames<TypeParam>(dp);
}
