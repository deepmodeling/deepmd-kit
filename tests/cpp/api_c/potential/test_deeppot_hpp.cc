// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "deepmd.hpp"
#include "deeppot_multiframe_test_common.h"
#include "deeppot_universal_test_common.h"

namespace {

using deepmd::hpp::deepmd_exception;
using deepmd::hpp::DeepPot;
using deepmd::hpp::InputNlist;
using namespace deepmd_test::universal;

TEST(DeepPotHpp, single_and_mixed_frames) {
  DeepPot dp(DP_TEST_MODELS "/deeppot_sea.pt2");
  check_sea<double, InputNlist>(dp, 1e-10);
  check_sea<float, InputNlist>(dp, 1e-4);
  deepmd_test::multiframe::check_frames<double>(dp);
  deepmd_test::multiframe::check_frames<float>(dp);
}

TEST(DeepPotHpp, validates_frames_before_inference) {
  DeepPot dp(DP_TEST_MODELS "/deeppot_sea.pt2");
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
  EXPECT_THROW(dp.compute(energy, force, force, coord, types, {}),
               deepmd_exception);
  auto input = coord;
  EXPECT_THROW(dp.compute(energy, force, input, input, types, {}),
               deepmd_exception);
  EXPECT_EQ(input, coord);
  EXPECT_TRUE(energy.empty());
  EXPECT_TRUE(force.empty());

  InputNlist list;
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
  InputNlist external(2, centers, counts, first);
  deepmd::hpp::convert_nlist(external, rows);
  EXPECT_THROW(
      dp.compute(energy, force, virial, coord, types, {}, 0, external, 0),
      deepmd_exception);
  EXPECT_THROW(dp.compute(guarded_energy[0], force, virial, {}, {}, box),
               deepmd_exception);
}

TEST(DeepPotHpp, frame_conditions) {
  DeepPot dp(DP_TEST_MODELS "/chg_spin.pt2");
  deepmd_test::ExpectedRef file;
  file.load(DP_TEST_MODELS "/chg_spin.expected");
  deepmd_test::multiframe::check_conditions<float, float, deepmd_exception>(
      dp, file);
  deepmd_test::multiframe::check_conditions<double, double, deepmd_exception>(
      dp, file);
}

TEST(DeepPotHpp, frame_and_site_parameters) {
  DeepPot dp(DP_TEST_MODELS "/fparam_aparam.pt2");
  check_fparam<double, InputNlist>(dp, 1e-10);
  check_fparam<float, InputNlist>(dp, 1e-4);
  deepmd_test::multiframe::check_parameters<double, deepmd_exception>(dp);
  deepmd_test::multiframe::check_parameters<float, deepmd_exception>(dp);
}

template <typename T>
void check_default(DeepPot& dp, double tolerance) {
  for (const auto& [frame, ref] : default_frames<T>()) {
    SCOPED_TRACE(frame.fparam.empty() ? "stored default" : "explicit override");
    frame.check(dp, ref, tolerance, false);
  }
}

TEST(DeepPotHpp, stored_frame_parameter) {
  DeepPot dp(DP_TEST_MODELS "/fparam_aparam_default.pt2");
  EXPECT_EQ(dp.dim_fparam(), 1);
  EXPECT_EQ(dp.dim_aparam(), 1);
  EXPECT_TRUE(dp.has_default_fparam());
  const std::vector<std::string> citations = {
      "Zhang_BookChap_NIPS_2018_v31_p4436",
      "Zhang_PhysPlasmas_2020_v27_p122704", "Zeng_2023_TTMDPMD"};
  EXPECT_EQ(dp.get_citation_keys(), citations);
  check_default<double>(dp, 1e-7);
  check_default<float>(dp, 1e-4);
}

}  // namespace
