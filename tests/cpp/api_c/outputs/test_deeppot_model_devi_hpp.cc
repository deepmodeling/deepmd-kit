// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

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
                                   deepmd::hpp::DeepSpinModelDevi>(1e-10, 1e-4);
}

}  // namespace
