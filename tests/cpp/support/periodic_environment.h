// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "env_mat.h"
#include "fmt_nlist.h"
#include "neighbor_list.h"

namespace deepmd_test {

template <typename T>
std::vector<T> repeat_vector(const std::vector<T>& values, int repeats) {
  std::vector<T> result;
  result.reserve(values.size() * repeats);
  for (int i = 0; i < repeats; ++i) {
    result.insert(result.end(), values.begin(), values.end());
  }
  return result;
}

// A two-species cell with neighbors across the periodic boundary and
// unoccupied slots in both species blocks.
struct PeriodicEnvironment {
  int nloc, nall, nnei, ndescrpt;
  std::vector<int> nlist;
  std::vector<double> rij, env_deriv;

  // The radial gradient references use the leading nnei derivative triples
  // of each angular row as arbitrary inputs to the one-component contraction.
  PeriodicEnvironment(decltype(&deepmd::env_mat_a_cpu<double>) evaluate,
                      int components) {
    const std::vector<double> pos = {12.83, 2.56, 2.18, 12.09, 2.87, 2.74,
                                     0.25,  3.32, 1.68, 3.36,  3.00, 1.81,
                                     3.51,  2.51, 2.60, 4.27,  3.22, 1.56};
    const std::vector<int> type = {0, 1, 1, 0, 1, 1};
    const std::vector<int> sections = {0, 5, 10};
    const double cutoff = 6;
    double box[] = {13., 0., 0., 0., 13., 0., 0., 0., 13.};
    SimulationRegion<double> region;
    region.reinitBox(box);
    std::vector<double> coordinates;
    std::vector<int> types, owners, cells, ghosts;
    copy_coord(coordinates, types, owners, cells, ghosts, pos, type, cutoff,
               region);
    nloc = type.size();
    nall = types.size();
    nnei = sections.back();
    ndescrpt = nnei * components;

    std::vector<int> begin(3), end(3);
    for (int d = 0; d < 3; ++d) {
      begin[d] = -ghosts[d];
      end[d] = cells[d] + ghosts[d];
    }
    std::vector<std::vector<int>> neighbors, outer;
    build_nlist(neighbors, outer, coordinates, nloc, cutoff, cutoff,
                std::vector<int>(3), cells, begin, end, region, cells);
    std::vector<int> slots;
    std::vector<double> values, derivatives, vectors;
    for (int i = 0; i < nloc; ++i) {
      const int status = format_nlist_i_cpu(slots, coordinates, types, i,
                                            neighbors[i], cutoff, sections);
      EXPECT_EQ(status, -1);
      evaluate(values, derivatives, vectors, coordinates, types, i, slots,
               sections, 0.8f, cutoff);
      nlist.insert(nlist.end(), slots.begin(), slots.end());
      rij.insert(rij.end(), vectors.begin(), vectors.end());
      for (int j = 0; j < 3 * ndescrpt; ++j) {
        env_deriv.push_back(derivatives.at(j));
      }
    }
  }
};

inline std::vector<double> decreasing_values(int count,
                                             double initial,
                                             double step) {
  std::vector<double> values(count);
  for (int i = 0; i < count; ++i) {
    values[i] = initial - i * step;
  }
  return values;
}

// The component references are tabulated to five decimal places.
inline void expect_components(const std::vector<double>& actual,
                              const std::vector<double>& expected) {
  ASSERT_EQ(actual.size(), expected.size());
  for (size_t i = 0; i < actual.size(); ++i) {
    EXPECT_LT(std::abs(actual[i] - expected[i]), 1e-5) << "component " << i;
  }
}

}  // namespace deepmd_test
