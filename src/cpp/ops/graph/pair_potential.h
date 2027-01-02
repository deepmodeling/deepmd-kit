// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "math/compensated_fp32.h"

namespace deepmd {

/// Aligned row: four amplitudes A, four rates c, cutoff R, -V'''(R)/6,
/// two padding floats and four endpoint amplitudes B = A exp(-cR).
constexpr int kPairRow = 16;

struct PairTerm {
  float energy;
  float gradient_scale;  ///< Multiply by the displacement for the Cartesian
                         ///< gradient.
};

#ifdef __CUDACC__
#define DEEPMD_PAIR_INLINE __host__ __device__ __forceinline__
#else
#define DEEPMD_PAIR_INLINE inline
#endif

namespace pair_detail {

// Square of the analytical distance regularizer of 1e-10 Å, in Å².
constexpr float kSquaredRegularizer = 1e-20f;

// The short-range force can exceed 100 eV/Å. Its leading rounding
// errors survive until the physical reduction.
using fp32::Compensated;

struct PairRow {
  const float *values, *errors;
  DEEPMD_PAIR_INLINE Compensated operator[](int i) const {
    return {values[i], errors[i]};
  }
};

DEEPMD_PAIR_INLINE float leading(float x) { return x; }
DEEPMD_PAIR_INLINE float leading(Compensated x) { return x.value; }

template <typename Real>
DEEPMD_PAIR_INLINE Real screened_remainder(
    Real amplitude, Real rate, Real endpoint, Real radius, Real y) {
  if (leading(y) <= 1.0f) {
    // Sum y^4/4! through y^12/12! in Horner form. The relative tail
    // is below single-precision roundoff on this interval.
    float tail = 1.0f;
    for (int k = 12; k > 4; --k) {
      tail = 1.0f + leading(y) * (tail / static_cast<float>(k));
    }
    const Real y2 = y * y;
    return endpoint * (y2 * y2) * (tail / 24.0f);
  }
  const Real cubic = 1.0f + y * (1.0f + y * (0.5f + y / 6.0f));
  return amplitude * fp32::exponential(-rate * radius) - endpoint * cubic;
}

template <typename Real>
struct Numerator {
  Real value, derivative;
};

template <int Width, typename Row, typename Real>
DEEPMD_PAIR_INLINE Numerator<Real> numerator(Row row, int lane, Real radius) {
  const Real h = row[8] - radius;
  // r*phi = -V'''(R)*h^4/6 + sum B*(exp(ch)-T3(ch)).
  const Real cubic = lane == 0 ? row[9] * h * h * h : Real(0.0f);
  Real sum = cubic * h;
  Real derivative = 4.0f * cubic;
  for (int k = lane; k < 4; k += Width) {
    const Real rate = row[4 + k];
    const Real endpoint = row[12 + k];
    const Real y = rate * h;
    const Real value = screened_remainder(row[k], rate, endpoint, radius, y);
    sum = sum + value;
    // d/dh B*(exp(y)-T3(y)) = c*B*(exp(y)-T2(y)).
    derivative = derivative + rate * (value + endpoint * (y * y * y / 6.0f));
  }
  return {sum, derivative};
}

}  // namespace pair_detail

/// Evaluate a subset of the four screening terms and its Cartesian gradient
/// factor. CPU scans take all four; cooperating GPU lanes take interleaved
/// terms.
template <int Width>
DEEPMD_PAIR_INLINE PairTerm pair_term(const float* row,
                                      int lane,
                                      float squared_distance) {
  const float squared = squared_distance + pair_detail::kSquaredRegularizer;
  if (squared >= row[8] * row[8]) {
    return {0.0f, 0.0f};
  }
  const float radius = sqrtf(squared);
  const float inverse = 1.0f / radius;
  const auto sum = pair_detail::numerator<Width>(row, lane, radius);
  const float energy = sum.value * inverse;
  return {energy, -(sum.derivative + energy) * inverse * inverse};
}

/// A single traversal of the screening terms supplies both the energy and
/// the Cartesian gradient scale. The second table holds the
/// residual of each precomputed coefficient after conversion to FP32.
/// Return whether the pair is inside the cutoff.
DEEPMD_PAIR_INLINE bool pair_components(const float* row,
                                        const float* errors,
                                        const float* v,
                                        float squared,
                                        double& energy,
                                        double& gradient_scale) {
  if (squared >= row[8] * row[8]) {
    energy = gradient_scale = 0.0;
    return false;
  }
  using fp32::Compensated;
  const Compensated x(v[0]), y(v[1]), z(v[2]);
  const auto s = x * x + y * y + z * z + pair_detail::kSquaredRegularizer;
  const float r = sqrtf(s.value);
  // Newton correction for r = sqrt(s), including the residual of the norm.
  const Compensated radius(r, (fmaf(-r, r, s.value) + s.error) * (0.5f / r));
  const auto sum =
      pair_detail::numerator<1>(pair_detail::PairRow{row, errors}, 0, radius);
  const auto value = sum.value / radius;
  const auto scale = -(sum.derivative + value) / s;
  energy = double(value.value) + double(value.error);
  gradient_scale = double(scale.value) + double(scale.error);
  return true;
}

#undef DEEPMD_PAIR_INLINE

}  // namespace deepmd
