// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <vector>

#include "map_aparam.h"

TEST(TestMapAparam, gathers_neighbors_and_clears_padding) {
  constexpr int nloc = 2, nnei = 4, channels = 2;
  const std::vector<double> parameters = {1, -2, 3, -4, 5, -6, 7, -8};
  const std::vector<int> neighbors = {1, 3, 1, -1, 2, -1, 0, 3};
  const std::vector<double> expected = {3, -4, 7, -8, 3, -4, 0, 0,
                                        5, -6, 0, 0,  1, -2, 7, -8};
  std::vector<double> output(nloc * nnei * channels, 99.);
  deepmd::map_aparam_cpu(output.data(), parameters.data(), neighbors.data(),
                         nloc, nnei, channels);
  EXPECT_EQ(output, expected);
}
