// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <limits>

#include "deepmd.hpp"
#include "model_deviation.h"

namespace {

using deepmd::hpp::DeepPot;
using deepmd::hpp::DeepPotModelDevi;
using deepmd::hpp::InputNlist;
using namespace deepmd_test;

TEST(DeepPotModelDeviHpp, mixed_descriptors) {
  const std::vector<std::string> paths = {DP_TEST_MODELS "/deeppot_sea.pt2",
                                          DP_TEST_MODELS "/deeppot_dpa1.pt2"};
  DeepPot members[2] = {DeepPot(paths[0]), DeepPot(paths[1])};
  DeepPotModelDevi ensemble(paths);
  PairOutput<double> doubles;
  PairOutput<float> floats;
  check_pair<InputNlist>(members, ensemble, universal::Frame<double>{}, doubles,
                         1e-10);
  check_pair<InputNlist>(members, ensemble, universal::Frame<float>{}, floats,
                         1e-4);

  // Rebuild the same two rows in place. A short frame fails in the wrapper,
  // a nonfinite position in the first model. Neither reaches the second.
  int centers[] = {0, 1}, counts[] = {0, 0}, neighbors[] = {1, 0};
  int* rows[] = {neighbors, neighbors + 1};
  InputNlist list(2, centers, counts, rows);
  using Values = std::vector<double>;
  const Values near{0, 0, 0, 1, 0, 0};
  const auto evaluate = [&](const Values& positions, int ago) {
    ensemble.compute(doubles.energy, doubles.forces, doubles.virials, positions,
                     {0, 1}, {}, 0, list, ago);
    return doubles.energy;
  };
  const double nan = std::numeric_limits<double>::quiet_NaN();
  for (const auto& invalid : {Values{0, 0, 0}, Values{nan, 0, 0, 1, 0, 0}}) {
    counts[0] = counts[1] = 0;
    evaluate({0, 0, 0, 10, 0, 0}, 0);
    counts[0] = counts[1] = 1;
    EXPECT_THROW(evaluate(invalid, 0), deepmd::hpp::deepmd_exception);
    const auto retried = evaluate(near, 1);
    EXPECT_EQ(retried, evaluate(near, 0));
  }
}

TEST(DeepPotModelDeviHpp, frame_and_atom_parameters) {
  const std::vector<std::string> paths = {DP_TEST_MODELS "/model_devi_md0.pt2",
                                          DP_TEST_MODELS "/model_devi_md1.pt2"};
  DeepPot members[2] = {DeepPot(paths[0]), DeepPot(paths[1])};
  DeepPotModelDevi ensemble(paths);
  PairOutput<double> doubles;
  PairOutput<float> floats;
  check_pair<InputNlist>(members, ensemble,
                         universal::parameter_frame<double>(), doubles, 1e-10);
  check_pair<InputNlist>(members, ensemble, universal::parameter_frame<float>(),
                         floats, 1e-4);
}

TEST(DeepSpinModelDeviHpp, model_order_and_atomic_virials) {
  deepmd_test::check_spin_ensemble<deepmd::hpp::DeepSpin,
                                   deepmd::hpp::DeepSpinModelDevi,
                                   deepmd::hpp::InputNlist>();
}

}  // namespace
