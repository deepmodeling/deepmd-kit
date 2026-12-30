// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

namespace deepmd_test {

inline void expect_components(const std::vector<double>& actual,
                              const std::vector<double>& expected,
                              double tolerance = 1e-5,
                              int channels = 1) {
  ASSERT_EQ(actual.size(), expected.size());
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_LT(std::abs(actual[i] - expected[i]), tolerance)
        << "atom " << i / channels << ", channel " << i % channels
        << ", component " << i << ", actual " << actual[i] << ", expected "
        << expected[i];
  }
}

}  // namespace deepmd_test
