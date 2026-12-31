// SPDX-License-Identifier: LGPL-3.0-or-later
// DPA1 graph inference receives two distinct parameter values per atom.
// The bounded reference uses the same weights and parameters. Swapping
// the columns changes the energy and exposes accidental broadcasting.
#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "DeepPot.h"
#include "deeppot_multiframe_test_common.h"
#include "model_test_utils.h"

namespace {
using namespace deepmd_test;

template <typename T>
void check_parameters(deepmd::DeepPot& dp, const DeepPotRef& ref) {
  universal::Frame<T> frame;
  frame.aparam = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2};
  frame.check(dp, ref, epsilon<T>, false);

  // The external list covers one frame and expects both components for
  // every local atom before selection.
  PeriodicNeighbors<T> input(dp.cutoff());
  NeighborRows rows(std::move(input.neighbors));
  auto list = rows.view(input.mapping.data());
  const int ghosts = input.nall - input.nloc;
  double energy;
  std::vector<T> force, extended, virial;
  EXPECT_THROW(
      dp.compute(energy, extended, virial,
                 multiframe::join(input.coord, input.coord), input.types,
                 frame.box, ghosts, list, 0, frame.fparam, frame.aparam),
      deepmd::deepmd_exception);
  EXPECT_THROW(dp.compute(energy, extended, virial, input.coord, input.types,
                          frame.box, ghosts, list, 0, frame.fparam),
               deepmd::deepmd_exception);
  dp.compute(energy, extended, virial, input.coord, input.types, frame.box,
             ghosts, list, 0, frame.fparam, frame.aparam);
  deepmd_test::fold_back(force, extended, input.mapping, input.nloc, input.nall,
                         3);
  universal::expect_reference(energy, force, virial, ref, epsilon<T>);
}

TEST(TestInferDpa1GraphAparam, two_columns_per_atom) {
  deepmd::DeepPot dp(DP_TEST_MODELS "/deeppot_dpa1_graph_aparam.pt2");
  ExpectedRef file;
  file.load(DP_TEST_MODELS "/deeppot_dpa1_graph_aparam.expected");
  const auto ref = universal::read_reference(file, "pbc");
  check_parameters<double>(dp, ref);
  check_parameters<float>(dp, ref);
}

TEST(TestInferDpa1GraphAparam, empty_device_graph_has_no_atomic_rows) {
  deepmd::DeepPot dp(DP_TEST_MODELS "/deeppot_dpa1_graph_aparam.pt2");
  const auto evaluate = [&](const std::vector<double>& aparam) {
    dp.compute_edges_gpu(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                         static_cast<const double*>(nullptr), 0, 0, {}, aparam);
  };
  expect_error([&] { evaluate({0.1, 0.2}); }, "aparam");
  if (dp.supports_device_edge_inference()) {
    EXPECT_NO_THROW(evaluate({}));
  } else {
    expect_error([&] { evaluate({}); }, "CUDA device");
  }
}
}  // namespace
