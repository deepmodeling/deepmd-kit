// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace deepmd::long_range {

// Reciprocal modes form consecutive integers in double precision.
constexpr int64_t kMaxExactIndex = int64_t{1} << 53;
constexpr int64_t kWaveCapacity = INT64_MAX / (3 * sizeof(int64_t));
constexpr int64_t kSpectrumCapacity = INT64_MAX / (2 * sizeof(double));

// A three-column integer table is materialized before spherical filtering.
// Divide out each axis so no intermediate can wrap, even for invalid input.
inline bool wave_table_fits(const std::array<int64_t, 3>& bounds,
                            int64_t frames) {
  int64_t capacity = kWaveCapacity / frames;
  for (const auto bound : bounds) {
    if (bound > kMaxExactIndex) {
      return false;
    }
    capacity /= 2 * bound + 1;
  }
  return capacity > 0;
}

inline double axis_length(const double* axis) {
  // Round each square before addition, including under FMA contraction.
  return std::sqrt(std::fma(axis[0], axis[0], 0.0) +
                   std::fma(axis[1], axis[1], 0.0) +
                   std::fma(axis[2], axis[2], 0.0));
}

inline const std::vector<int64_t>& fft_axis_sizes() {
  // Generate each even 7-smooth size once. Searching successive even
  // integers would take unbounded time for a large invalid cell.
  static const auto sizes = [] {
    std::vector<int64_t> values{2};
    for (const int prime : {2, 3, 5, 7}) {
      for (size_t i = 0; i < values.size(); ++i) {
        if (values[i] <= kMaxExactIndex / prime) {
          values.push_back(values[i] * prime);
        }
      }
    }
    std::sort(values.begin(), values.end());
    return values;
  }();
  return sizes;
}

template <class Fail>
inline std::array<int64_t, 3> mesh_dimensions(const double* cell,
                                              double spacing,
                                              int64_t capacity,
                                              Fail fail) {
  const auto& sizes = fft_axis_sizes();
  std::array<int64_t, 3> shape{};
  for (int d = 0; d < 3; ++d) {
    const double n = std::ceil(axis_length(cell + 3 * d) / spacing);
    if (!(n >= 0 && n <= kMaxExactIndex)) {
      fail("PME axis " + std::to_string(d) + " requires " + std::to_string(n) +
           " points, outside the exact float64 index range.");
    }
    shape[d] = *std::lower_bound(sizes.begin(), sizes.end(), n);
  }
  if (shape[0] > capacity / shape[1] / shape[2]) {
    fail("Rounded PME mesh " + std::to_string(shape[0]) + " x " +
         std::to_string(shape[1]) + " x " + std::to_string(shape[2]) +
         " exceeds the capacity of " + std::to_string(capacity) + " points.");
  }
  return shape;
}

}  // namespace deepmd::long_range
