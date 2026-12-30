// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>

namespace radial {

struct Error {
  double value;
  double slope;
};

// For the simultaneous Horner recurrence, a term of degree k in either
// result passes through at most k+1 rounded operations. Include the final
// scale (or scale and offset FMA) in the same error bound.
inline Error roundoff(const double* p,
                      int degree,
                      double radius,
                      const float* film) {
  constexpr double u = std::numeric_limits<float>::epsilon() / 2;
  constexpr double overflow = std::numeric_limits<float>::max() / 2;
  double v = 0, d = 0;
  for (int k = degree; k >= 0; --k) {
    const double term = (k + 2) * std::abs(p[k]);
    v = v * radius + term;
    if (k) {
      d = d * radius + k * term;
    }
    if (!(v < overflow && d < overflow)) {
      return {INFINITY, INFINITY};
    }
  }
  v = v * film[0] + film[1];
  d *= film[0];
  if (!(v < overflow && d < overflow)) {
    return {INFINITY, INFINITY};
  }
  const double gamma = u / (1 - (degree + 2) * u);
  return {gamma * v, gamma * d};
}

// If p is the quintic and q its two-knot cubic Hermite interpolant,
// p-q = x^2(x-h)^2(a+b*x). For -h/16 <= x <= 17h/16 the quartic
// factor is <= h^4/16 and its derivative <= h^3/5.
inline bool reduce_interval(const float* p,
                            float* q,
                            int i,
                            double h,
                            double cutoff,
                            const float* film,
                            int channels) {
  const double lower = (i - 1.0 / 16) * h;
  if (lower <= 0 || lower >= cutoff) {
    return false;
  }
  const double radius = (17.0 / 16) * h;
  const double u = 1 - lower / cutoff;
  const double envelope = std::min(1.0, 70 * u * u * u * u);
  const double slope_cap = std::min(3.0, 280 * u * u * u) / cutoff;
  // Separate interpolation error from FP32 output roundoff. These are
  // local profile bounds, before contraction with learned adjoints.
  constexpr double interpolation = std::numeric_limits<float>::epsilon() / 4;
  constexpr double profile = 1e-5;
  // The norm of the tangential derivative of degree l is bounded by
  // sqrt(l*(l+1)), below five through the highest compiled degree (4).
  const double radial = 2 * slope_cap + 6 * envelope / lower;
  const float* tail = p + 4 * channels;
  for (int c = 0; c < channels; ++c) {
    const double b = tail[2 * c + 1];
    const double a = tail[2 * c] + 2 * h * b;
    const double q2 = p[4 * c + 2] - h * h * a;
    const double q3 = p[4 * c + 3] + 2 * h * a - h * h * b;
    float* row = q + 4 * c;
    row[0] = p[4 * c];
    row[1] = p[4 * c + 1];
    row[2] = static_cast<float>(q2);
    row[3] = static_cast<float>(q3);
    const double d2 = std::abs(row[2] - q2);
    const double d3 = std::abs(row[3] - q3);
    const double bound = std::abs(a) + radius * std::abs(b);
    const double value =
        h * h * h * h * bound / 16 + radius * radius * (d2 + radius * d3);
    const double slope = h * h * h * (bound / 5 + h * std::abs(b) / 16) +
                         radius * (2 * d2 + 3 * radius * d3);
    if (!(envelope * value <= interpolation &&
          envelope * slope + radial * value <= interpolation)) {
      return false;
    }
    const double full[] = {row[0],       row[1],      p[4 * c + 2],
                           p[4 * c + 3], tail[2 * c], b};
    const double short_row[] = {row[0], row[1], row[2], row[3]};
    const Error old = roundoff(full, 5, radius, film + 2 * c);
    const Error next = roundoff(short_row, 3, radius, film + 2 * c);
    const double dv = film[2 * c] * value + old.value + next.value;
    const double dd = film[2 * c] * slope + old.slope + next.slope;
    if (!(envelope * dv <= profile && envelope * dd + radial * dv <= profile)) {
      return false;
    }
  }
  return true;
}

}  // namespace radial
