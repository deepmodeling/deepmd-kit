// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <vector>

#include "components.h"
#include "env_mat.h"
#include "fmt_nlist.h"
#include "periodic_images.h"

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

enum class Basis { Radial = 1, Angular = 4 };

// A two-species cell with neighbors across the periodic boundary and
// unoccupied slots in both species blocks.
struct PeriodicEnvironment {
  int nloc, nall, nnei, ndescrpt;
  std::vector<int> nlist;
  std::vector<double> rij, env_deriv;

  explicit PeriodicEnvironment(Basis basis) {
    const auto evaluate = basis == Basis::Angular
                              ? deepmd::env_mat_a_cpu<double>
                              : deepmd::env_mat_r_cpu<double>;
    const auto& coordinates = two_cells.expected_coordinates;
    const auto& types = two_cells.expected_types;
    const std::vector<int> sections = {0, 5, 10};
    const double cutoff = two_cells.cutoff;
    nloc = two_cells.types.size();
    nall = types.size();
    nnei = sections.back();
    ndescrpt = nnei * static_cast<int>(basis);

    std::vector<int> slots;
    std::vector<double> values, derivatives, vectors;
    for (int i = 0; i < nloc; ++i) {
      const int status = format_nlist_i_cpu(
          slots, coordinates, types, i, image_neighbors[i], cutoff, sections);
      EXPECT_EQ(status, -1);
      evaluate(values, derivatives, vectors, coordinates, types, i, slots,
               sections, 0.8f, cutoff);
      nlist.insert(nlist.end(), slots.begin(), slots.end());
      rij.insert(rij.end(), vectors.begin(), vectors.end());
      env_deriv.insert(env_deriv.end(), derivatives.begin(), derivatives.end());
    }
  }
};

// The radial basis is the first component of each angular slot.
inline std::vector<double> gradient_reference(
    Basis basis, const std::vector<double>& angular) {
  if (basis == Basis::Angular) {
    return angular;
  }
  std::vector<double> radial;
  for (size_t i = 0; i < angular.size(); i += 4) {
    radial.push_back(angular[i]);
  }
  return radial;
}

inline std::vector<double> decreasing_values(int count,
                                             double initial,
                                             double step) {
  std::vector<double> values(count);
  for (int i = 0; i < count; ++i) {
    values[i] = initial - i * step;
  }
  return values;
}

// The two frames have opposite incoming gradients. Both the contraction
// and its adjoint are linear in that argument.
inline std::vector<double> opposite_frames(const std::vector<double>& values) {
  auto result = values;
  result.reserve(2 * values.size());
  for (double value : values) {
    result.push_back(-value);
  }
  return result;
}

// Only these local atoms and periodic images have nonzero contributions in
// the 48-atom reference cell. Keep the remaining rows in the comparison.
template <size_t Width>
std::vector<double> atomic_reference(
    const std::array<std::array<double, Width>, 12>& rows) {
  constexpr int atoms[] = {0, 1, 2, 3, 4, 5, 6, 7, 32, 33, 34, 35};
  std::vector<double> result(48 * Width);
  for (size_t i = 0; i < rows.size(); ++i) {
    std::copy(rows[i].begin(), rows[i].end(),
              result.begin() + atoms[i] * Width);
  }
  return result;
}

}  // namespace deepmd_test
