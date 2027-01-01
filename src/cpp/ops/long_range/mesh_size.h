// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <cmath>
#include <string>

namespace deepmd::long_range {

// The FFT uses the smallest even size at least ceil(|axis| / spacing)
// whose prime factors do not exceed seven. Rounding each square before
// summation matches the Python topology at integer spacing boundaries,
// independently of the compiler's floating-point contraction policy.
// The caller supplies its exception type through the failure callback.
template <class Fail>
inline int mesh_axis_size(const double* axis, double spacing, Fail fail) {
  const double length = std::sqrt(std::fma(axis[0], axis[0], 0.0) +
                                  std::fma(axis[1], axis[1], 0.0) +
                                  std::fma(axis[2], axis[2], 0.0));
  const double points = std::ceil(length / spacing);
  if (!(points < (1 << 20))) {
    fail(
        "The requested mesh size before FFT rounding must be below 2^20 "
        "points per axis. Length " +
        std::to_string(length) + " at spacing " + std::to_string(spacing) +
        " requires " + std::to_string(points) + " points.");
  }
  const int n = static_cast<int>(points);
  for (int size = std::max(2, n + n % 2);; size += 2) {
    int rest = size;
    for (const int p : {2, 3, 5, 7}) {
      while (rest % p == 0) {
        rest /= p;
      }
    }
    if (rest == 1) {
      return size;
    }
  }
}

}  // namespace deepmd::long_range
