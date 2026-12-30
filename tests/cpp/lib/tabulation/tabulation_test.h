// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

#include "device_buffer.h"

namespace deepmd_test {

using Values = std::vector<double>;

#if DEEPMD_USE_CUDA || DEEPMD_USE_ROCM
using DeviceValues = DeviceBuffer<double>;
#endif

// Generate local polynomial coefficients at explicit knots. The independent
// reference evaluates a C2 spline in global coordinates on both grids.
struct Quintic {
  static double scale(int channel) { return (channel + 1) / 16.; }

  static double value(double x, int channel) {
    return std::pow(1 + scale(channel) * x, 5) +
           std::pow(std::max(0., x - 1), 3);
  }

  static double slope(double x, int channel) {
    const double s = scale(channel);
    return 5 * s * std::pow(1 + s * x, 4) +
           3 * std::pow(std::max(0., x - 1), 2);
  }

  static Values coefficients(const Values& knots, int channels) {
    constexpr int fifth[] = {1, 5, 10, 10, 5, 1};
    constexpr int third[] = {1, 3, 3, 1};
    Values table;
    for (double knot : knots) {
      for (int c = 0; c < channels; ++c) {
        const double s = scale(c);
        for (int k = 0; k <= 5; ++k) {
          double a = fifth[k] * std::pow(1 + s * knot, 5 - k) * std::pow(s, k);
          if (knot >= 1. && k <= 3) {
            a += third[k] * std::pow(knot - 1., 3 - k);
          }
          table.push_back(a);
        }
      }
    }
    return table;
  }
};

inline const Values radial_info = {0., 1., 2.5, 0.5, 1.};
inline const Values radial_knots = {0., 0.5, 1., 2.};

}  // namespace deepmd_test
