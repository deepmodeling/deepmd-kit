// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <gtest/gtest.h>

#include <cmath>
#include <type_traits>
#include <vector>

#include "region.h"

namespace deepmd_test {

// A central difference balances quadratic truncation and roundoff near
// the cube root of machine epsilon. A binary step keeps the float
// displacements symmetric for the coordinates and cells used here.
template <typename T, typename Evaluate>
void check_derivatives(const std::vector<T>& coord,
                       const std::vector<T>& box,
                       Evaluate evaluate,
                       double tolerance = std::is_same_v<T, double> ? 1e-6
                                                                    : 1e-2,
                       double step = std::is_same_v<T, double> ? 1e-5
                                                               : 1.0 / 256) {
  std::vector<T> force, virial;
  evaluate(coord, box, force, virial);
  ASSERT_EQ(force.size(), coord.size());
  ASSERT_EQ(virial.size(), 9u);
  std::vector<T> f, v;
  for (std::size_t i = 0; i < coord.size(); ++i) {
    auto displaced = coord;
    displaced[i] = coord[i] + step;
    const double plus = evaluate(displaced, box, f, v);
    displaced[i] = coord[i] - step;
    const double minus = evaluate(displaced, box, f, v);
    const T numeric = (minus - plus) / (2 * step);
    EXPECT_LT(std::abs(numeric - force[i]), tolerance) << "force " << i;
  }

  // Hold fractional coordinates fixed. Contract the negative energy
  // derivative with respect to the cell with the cell matrix for the virial.
  deepmd::Region<T> region;
  init_region_cpu(region, box.data());
  std::vector<T> fractional(coord.size());
  for (std::size_t i = 0; i < coord.size(); i += 3) {
    convert_to_inter_cpu(&fractional[i], region, &coord[i]);
  }
  const auto strained_energy = [&](int component, double change) {
    auto cell = box;
    cell[component] += change;
    deepmd::Region<T> strained;
    init_region_cpu(strained, cell.data());
    std::vector<T> xyz(coord.size());
    for (std::size_t i = 0; i < coord.size(); i += 3) {
      convert_to_phys_cpu(&xyz[i], strained, &fractional[i]);
    }
    return evaluate(xyz, cell, f, v);
  };
  T derivative[9];
  for (int i = 0; i < 9; ++i) {
    const double plus = strained_energy(i, step);
    const double minus = strained_energy(i, -step);
    derivative[i] = (minus - plus) / (2 * step);
  }
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      T numeric = 0;
      for (int k = 0; k < 3; ++k) {
        numeric += derivative[3 * k + i] * box[3 * k + j];
      }
      EXPECT_LT(std::abs(numeric - virial[3 * i + j]), tolerance)
          << "virial " << i << ", " << j;
    }
  }
}

}  // namespace deepmd_test
