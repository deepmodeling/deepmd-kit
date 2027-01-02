// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>

namespace deepmd::graph {

// Power-of-two scaling preserves the relative volume and the sign of the
// scalar triple product, including for lattices with unequal row lengths.
template <typename Real>
inline bool check_lattice(const double* cell,
                          bool reciprocal,
                          double* inverse,
                          double precision) {
  Real rows[3][3];
  int exponents[3];
  Real scale = 1;
  const Real smallest =
      std::ldexp(Real{1}, std::numeric_limits<Real>::min_exponent / 3);
  for (int i = 0; i < 3; ++i) {
    Real largest = 0;
    for (int j = 0; j < 3; ++j) {
      const Real x = cell[3 * i + j];
      if (!std::isfinite(x)) {
        return false;
      }
      largest = std::max(largest, std::abs(x));
    }
    if (!largest) {
      return false;
    }
    std::frexp(largest, &exponents[i]);
    auto& row = rows[i];
    for (int j = 0; j < 3; ++j) {
      const Real x = cell[3 * i + j];
      row[j] = std::ldexp(x, -exponents[i]);
      // The products below must not underflow before cancellation is tested.
      if (x && std::abs(row[j]) < smallest) {
        return false;
      }
    }
    if (reciprocal) {
      scale *= std::sqrt(row[0] * row[0] + row[1] * row[1] + row[2] * row[2]);
    }
  }

  const auto& [a, b, c] = rows;
  const Real terms[] = {a[0] * b[1] * c[2],  a[1] * b[2] * c[0],
                        a[2] * b[0] * c[1],  -a[0] * b[2] * c[1],
                        -a[1] * b[0] * c[2], -a[2] * b[1] * c[0]};
  Real determinant = 0, magnitude = 0;
  for (Real term : terms) {
    determinant += term;
    magnitude += std::abs(term);
  }
  // Two products and at most five additions per term give an error bound
  // of eight unit roundoffs times the computed absolute sum.
  // A more accurate determinant cannot repair cancellation in a deployed
  // inverse that still runs at the entry precision.
  const Real error = 4 * precision * magnitude;
  if (std::abs(determinant) <= error ||
      (reciprocal && std::abs(determinant) / scale <= 1e-6)) {
    return false;
  }
  const double volume = static_cast<double>(
      std::ldexp(determinant, exponents[0] + exponents[1] + exponents[2]));
  if (!std::isfinite(volume) || !volume) {
    return false;
  }

  // Scaling lattice rows scales the corresponding inverse columns inversely.
  for (int i = 0; i < 3; ++i) {
    const auto& u = rows[(i + 1) % 3];
    const auto& v = rows[(i + 2) % 3];
    for (int j = 0; j < 3; ++j) {
      const int k = (j + 1) % 3, l = (j + 2) % 3;
      const Real minor = u[k] * v[l] - u[l] * v[k];
      const Real value = std::ldexp(minor / determinant, -exponents[i]);
      const auto component = static_cast<double>(value);
      if (!std::isfinite(component)) {
        return false;
      }
      if (inverse) {
        inverse[3 * j + i] = component;
      }
    }
  }
  return true;
}

// The deployed geometry computes unscaled antisymmetric cross products.
// A representable mathematical inverse alone does not ensure that its
// numerator and denominator are representable in the entry precision.
template <typename Real>
inline bool representable_inverse(const double* cell) {
  Real normals[9];
  for (int i = 0; i < 3; ++i) {
    const auto* left = cell + 3 * ((i + 1) % 3);
    const auto* right = cell + 3 * ((i + 2) % 3);
    for (int j = 0; j < 3; ++j) {
      const int k = (j + 1) % 3, l = (j + 2) % 3;
      const Real x = Real(left[k]) * Real(right[l]);
      const Real y = Real(left[l]) * Real(right[k]);
      normals[3 * i + j] = (x - y) - (y - x);
    }
  }
  Real denominator = 0;
  for (int i = 0; i < 3; ++i) {
    denominator += Real(cell[i]) * normals[i];
  }
  if (!std::isfinite(denominator) || !denominator) {
    return false;
  }
  for (const auto value : normals) {
    if (!std::isfinite(value / denominator)) {
      return false;
    }
  }
  return true;
}

inline bool valid_lattice(
    const double* cell,
    bool reciprocal,
    double* inverse = nullptr,
    double precision = std::numeric_limits<double>::epsilon()) {
  return check_lattice<double>(cell, reciprocal, inverse, precision) ||
         check_lattice<long double>(cell, reciprocal, inverse, precision);
}

}  // namespace deepmd::graph
