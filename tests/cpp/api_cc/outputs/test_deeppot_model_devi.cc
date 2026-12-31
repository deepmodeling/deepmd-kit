// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

#include "DeepPot.h"
#include "DeepSpin.h"
#include "model_deviation.h"

namespace {

template <typename T>
void check_statistics(deepmd::DeepPot (&members)[2],
                      deepmd::DeepPotModelDevi& ensemble,
                      const deepmd_test::ExpectedRef& reference,
                      double tolerance) {
  deepmd_test::PairOutput<T> out;
  ASSERT_NO_FATAL_FAILURE(deepmd_test::check_pair<deepmd::InputNlist>(
      members, ensemble, deepmd_test::universal::parameter_frame<T>(), out,
      tolerance));
  std::vector<T> mean, deviation;
  ensemble.compute_avg(mean, out.sites);
  ensemble.compute_std_e(deviation, mean, out.sites);
  const auto nloc = out.sites[0].size();
  ASSERT_EQ(mean.size(), nloc);
  ASSERT_EQ(deviation.size(), nloc);
  for (std::size_t i = 0; i < nloc; ++i) {
    const double a = out.sites[0][i], b = out.sites[1][i];
    EXPECT_LT(std::abs(mean[i] - (a + b) / 2), tolerance);
    EXPECT_LT(std::abs(deviation[i] - std::abs(a - b) / 2), tolerance);
  }

  // Independent Python predictions give the maximum, minimum and average
  // force deviations, and the corresponding virial statistics per atom.
  const auto f = reference.get<T>("default", "expected_md_f");
  const auto v = reference.get<T>("default", "expected_md_v");
  ASSERT_EQ(f.size(), 3u);
  ASSERT_EQ(v.size(), 3u);
  const auto& values = out.force_deviation;
  const auto force = std::minmax_element(values.begin(), values.end());
  EXPECT_LT(std::abs(*force.second - f[0]), tolerance);
  EXPECT_LT(std::abs(*force.first - f[1]), tolerance);
  const double average =
      std::accumulate(values.begin(), values.end(), 0.0) / nloc;
  EXPECT_LT(std::abs(average - f[2]), tolerance);

  for (auto& virial : out.virials) {
    for (auto& value : virial) {
      value /= nloc;
    }
  }
  ensemble.compute_avg(mean, out.virials);
  ensemble.compute_std(deviation, mean, out.virials, 1);
  ASSERT_EQ(deviation.size(), 9u);
  const auto virial = std::minmax_element(deviation.begin(), deviation.end());
  EXPECT_LT(std::abs(*virial.second - v[0]), tolerance);
  EXPECT_LT(std::abs(*virial.first - v[1]), tolerance);
  const auto squares = std::inner_product(deviation.begin(), deviation.end(),
                                          deviation.begin(), 0.0);
  EXPECT_LT(std::abs(std::sqrt(squares / deviation.size()) - v[2]), tolerance);
}

TEST(DeepPotModelDevi, frame_and_atom_parameters) {
  const std::vector<std::string> paths = {DP_TEST_MODELS "/model_devi_md0.pt2",
                                          DP_TEST_MODELS "/model_devi_md1.pt2"};
  deepmd::DeepPot members[2] = {deepmd::DeepPot(paths[0]),
                                deepmd::DeepPot(paths[1])};
  deepmd::DeepPotModelDevi ensemble(paths);
  EXPECT_EQ(ensemble.dim_fparam(), 1);
  EXPECT_EQ(ensemble.dim_aparam(), 1);
  EXPECT_TRUE(ensemble.has_default_fparam());
  EXPECT_FALSE(members[0].has_long_range());
  EXPECT_FALSE(ensemble.has_long_range());
  deepmd_test::ExpectedRef reference;
  reference.load(DP_TEST_MODELS "/model_devi.expected");
  check_statistics<double>(members, ensemble, reference, 1e-7);
  check_statistics<float>(members, ensemble, reference, 1e-4);

  std::vector<std::vector<double>> rows{{1., 2., 3.}, {3., 4., 5.}};
  std::vector<double> mean{2., 3., 4.};
  ensemble.compute_std_f(mean, mean, rows);
  ASSERT_EQ(mean.size(), 1);
  EXPECT_DOUBLE_EQ(mean.front(), std::sqrt(3.));
  ensemble.compute_avg(rows[0], rows);
  EXPECT_EQ(rows.front(), (std::vector<double>{2., 3., 4.}));

  double energy = 3;
  std::vector<double> result{4};
  EXPECT_THROW(ensemble.compute_avg(energy, {1.}), deepmd::deepmd_exception);
  EXPECT_THROW(ensemble.compute_avg(result, {{1.}, {}}),
               deepmd::deepmd_exception);
  EXPECT_THROW(ensemble.compute_std(result, {1.}, {{1.}, {1.}}, 0),
               deepmd::deepmd_exception);
  EXPECT_THROW(ensemble.compute_relative_std(result, {1., 2.}, 0.1, 1),
               deepmd::deepmd_exception);
  EXPECT_EQ(energy, 3);
  EXPECT_EQ(result, (std::vector<double>{4}));
  ensemble.compute_avg(result, {{}, {}});
  EXPECT_TRUE(result.empty());
}

TEST(DeepSpinModelDevi, model_order_and_atomic_virials) {
  deepmd_test::check_spin_ensemble<deepmd::DeepSpin, deepmd::DeepSpinModelDevi,
                                   deepmd::InputNlist>();
}

TEST(DeepPotModelDevi, base_assignment_tracks_members_and_rejects_mismatch) {
  const std::vector<std::string> pot_paths = {
      DP_TEST_MODELS "/model_devi_md0.pt2",
      DP_TEST_MODELS "/model_devi_md1.pt2"};
  const std::vector<std::string> spin_paths = {DP_TEST_MODELS
                                               "/deeppot_dpa_spin.pt2"};
  deepmd::DeepPotModelDevi source(pot_paths);
  deepmd::DeepPotModelDevi target;
  static_cast<deepmd::DeepBaseModelDevi&>(target) = source;
  EXPECT_EQ(target.dim_fparam(), 1);
  EXPECT_EQ(target.dim_chg_spin(), 0);
  EXPECT_FALSE(target.has_long_range());

  const auto frame = deepmd_test::universal::parameter_frame<double>();
  std::vector<double> ref_ener, ener;
  std::vector<std::vector<double>> ref_force, ref_virial, force, virial;
  source.compute(ref_ener, ref_force, ref_virial, frame.coord, frame.types,
                 frame.box, frame.fparam, frame.aparam);
  target.compute(ener, force, virial, frame.coord, frame.types, frame.box,
                 frame.fparam, frame.aparam);
  ASSERT_EQ(ener.size(), ref_ener.size());
  for (std::size_t i = 0; i < ref_ener.size(); ++i) {
    EXPECT_DOUBLE_EQ(ener[i], ref_ener[i]);
  }

  deepmd::DeepPotModelDevi empty;
  static_cast<deepmd::DeepBaseModelDevi&>(target) = empty;
  EXPECT_THROW(target.set_charge_spin({1., 2.}), deepmd::deepmd_exception);
  EXPECT_THROW(deepmd::DeepSpinModelDevi().set_charge_spin({1., 2.}),
               deepmd::deepmd_exception);
  EXPECT_EQ(target.dim_chg_spin(), 0);
  EXPECT_FALSE(target.has_long_range());
  EXPECT_THROW(target.compute(ener, force, virial, frame.coord, frame.types,
                              frame.box, frame.fparam, frame.aparam),
               deepmd::deepmd_exception);

  deepmd::DeepSpinModelDevi spin_ensemble(spin_paths);
  static_cast<deepmd::DeepBaseModelDevi&>(spin_ensemble) = source;
  EXPECT_THROW(spin_ensemble.dim_chg_spin(), deepmd::deepmd_exception);
  EXPECT_THROW(spin_ensemble.get_use_spin(), deepmd::deepmd_exception);

  deepmd::DeepSpinModelDevi fresh_spin(spin_paths);
  static_cast<deepmd::DeepBaseModelDevi&>(target) = fresh_spin;
  EXPECT_THROW(target.dim_chg_spin(), deepmd::deepmd_exception);
  EXPECT_THROW(target.has_long_range(), deepmd::deepmd_exception);
  EXPECT_THROW(target.compute(ener, force, virial, frame.coord, frame.types,
                              frame.box, frame.fparam, frame.aparam),
               deepmd::deepmd_exception);
}

}  // namespace
