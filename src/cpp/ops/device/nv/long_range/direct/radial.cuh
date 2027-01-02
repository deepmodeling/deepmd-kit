// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cuda_runtime.h>

#include <cmath>

#include "device/nv/long_range/field/coefficients.h"

namespace deepmd::long_range {
namespace {

// With derivatives taken in r^2, a = 2 K', c = 4 K'' and b = 8 K'''.
struct Radial {
  double k, a, c, b;
};

constexpr double kTwoOverSqrtPi = 1.1283791670955125739;

constexpr long double exponential_series(long double x, int order) {
  long double value = 1;
  for (int n = order; n > 0; --n) {
    value = 1 + x * value / n;
  }
  return value;
}

__host__ __device__ constexpr int factorial(int n) {
  int value = 1;
  for (int k = 2; k <= n; ++k) {
    value *= k;
  }
  return value;
}

// For t = alpha^2 r^2, F_m(t) = integral_0^1 u^(2m) exp(-t u^2) du.
// The kernel is 2 alpha F_0 / sqrt(pi), and F_m' = -F_(m+1).
// Each knot stores the Taylor coefficients of F_3 and the Gaussian,
// including the common factor 2 / sqrt(pi). The positive recurrence
// (2m + 1) F_m = exp(-t) + 2t F_(m+1) recovers all lower orders
// without cancellation, including at contact.
struct BoysTable {
  static constexpr int scale = 32;
  static constexpr int limit = 52;
  static constexpr int degree = 7;

  struct Knot {
    double gaussian, f3[degree + 1];
  };
  Knot knots[scale * limit + 1]{};

  // At t <= 52 the relative tails of exp(t) and of the downward
  // recurrence through m = 10 are below 2e-22 at order 136.
  constexpr BoysTable() {
    constexpr int order = 136;
    for (int i = 0; i <= scale * limit; ++i) {
      const long double t = static_cast<long double>(i) / scale;
      const long double gaussian =
          kTwoOverSqrtPi / exponential_series(t, order);
      knots[i].gaussian = static_cast<double>(gaussian);
      long double f = 0;
      for (int m = order; m >= 3; --m) {
        f = (gaussian + 2 * t * f) / (2 * m + 1);
        if (m <= 3 + degree) {
          knots[i].f3[m - 3] = static_cast<double>(f / factorial(m - 3));
        }
      }
    }
  }
};

__device__ const BoysTable kBoys{};

__device__ __forceinline__ Radial les(double r2, double alpha) {
  const double alpha2 = alpha * alpha;
  const double t = alpha2 * r2;
  if (t < BoysTable::limit) {
    // With x = t_k - t, |x| <= 1/64. The omitted exponential terms
    // in both the integral and the Gaussian have relative magnitude
    // at most exp(2 |x|) |x|^8 / 8! < 1e-19 before roundoff.
    const int i = __double2int_rn(t * BoysTable::scale);
    const double x = i * (1.0 / BoysTable::scale) - t;
    const auto& knot = kBoys.knots[i];
    double f3 = knot.f3[BoysTable::degree];
    double scale = 1.0 / factorial(BoysTable::degree);
#pragma unroll
    for (int n = BoysTable::degree - 1; n >= 0; --n) {
      f3 = knot.f3[n] + x * f3;
      scale = 1.0 / factorial(n) + x * scale;
    }
    const double contact = knot.gaussian * scale;
    const double z = 2.0 * t;
    const double f2 = (1.0 / 5.0) * (contact + z * f3);
    const double f1 = (1.0 / 3.0) * (contact + z * f2);
    const double f0 = contact + z * f1;
    const double d = -2.0 * alpha2;
    return {alpha * f0, alpha * d * f1, alpha * d * d * f2,
            alpha * d * d * d * f3};
  }

  // Beyond t = 52 the relative Gaussian corrections through third order
  // are below 2e-19.
  const double k = rsqrt(r2);
  const double inverse2 = k * k;
  const double a = -k * inverse2;
  const double c = -3.0 * a * inverse2;
  return {k, a, c, -5.0 * c * inverse2};
}

// For each fractional power 2^(i / count), retain the rounded value
// and its relative residual. Both are independent of the Gaussian rates.
struct PowerTable {
  static constexpr int count = 1024;
  static constexpr long double ln2 = 0.693147180559945309417232121458176568L;

  struct alignas(16) Knot {
    double value, residual;
  };
  Knot knots[count]{};

  constexpr PowerTable() {
    for (int i = 0; i < count; ++i) {
      const long double power = exponential_series(ln2 * i / count, 20);
      const double value = static_cast<double>(power);
      knots[i] = {value, static_cast<double>((power - value) / value)};
    }
  }
};

__device__ const PowerTable kPowers{};

__device__ __forceinline__ double gaussian_power(double x) {
  if (fabs(x) <= 1022.0) {
    // Split x = exponent + i / count + d, with |d| <= 1/2048.
    // The knots lie in [1, 2), so adding the integer power to the
    // binary64 exponent is exact throughout this normal range.
    const int n = __double2int_rn(x * PowerTable::count);
    const int i = n & (PowerTable::count - 1);
    const int exponent = (n - i) / PowerTable::count;
    const auto knot = kPowers.knots[i];
    const double scale = __longlong_as_double(__double_as_longlong(knot.value) +
                                              exponent * (1LL << 52));

    // The fourth-degree Taylor remainder of 2^d is below 4e-20.
    constexpr double c = PowerTable::ln2;
    constexpr double c2 = c * c / 2;
    constexpr double c3 = c * c * c / 6;
    constexpr double c4 = c * c * c * c / 24;
    const double d = x - n * (1.0 / PowerTable::count);
    const double p = c + d * (c2 + d * (c3 + d * c4));
    return scale + scale * (knot.residual + d * p);
  }
  // Values below half the smallest positive subnormal round to zero.
  return x < -1075.0 ? 0.0 : exp2(x);
}

struct Gaussian {
  double exponent, amplitude, a, c, b;
};

template <int Kernel>
__device__ __forceinline__ double stage_kernel(const double* coefficients,
                                               int gaussians,
                                               Gaussian* terms) {
  if constexpr (Kernel == kSog) {
    for (int k = threadIdx.x; k < gaussians; k += blockDim.x) {
      const double amplitude = coefficients[k];
      const double rate = coefficients[gaussians + k];
      const double factor = (-2.0 * log(2.0)) * rate;
      const double slope = amplitude * factor;
      terms[k] = {-rate, amplitude, slope, slope * factor,
                  slope * factor * factor};
    }
    __syncthreads();
    return 0.0;
  } else {
    return coefficients[0];
  }
}

template <int Kernel>
__device__ __forceinline__ Radial
evaluate(double r2, double alpha, const Gaussian* terms, int count) {
  if constexpr (Kernel == kLes) {
    return les(r2, alpha);
  } else {
    Radial radial{};
    for (int i = 0; i < count; ++i) {
      const auto term = terms[i];
      const double value = gaussian_power(term.exponent * r2);
      radial.k += term.amplitude * value;
      radial.a += term.a * value;
      radial.c += term.c * value;
      radial.b += term.b * value;
    }
    return radial;
  }
}

struct Source {
  double q, p[3];

  __device__ double project(const double* r) const {
    return p[0] * r[0] + p[1] * r[1] + p[2] * r[2];
  }
};

// r points from j to i. The reverse response uses the same vector with
// the charge-dipole terms negated. The dipole-dipole term is even in r.
template <int Sign>
struct Projection {
  double v, weight;

  __device__ Projection(const Source& x, const Radial& h, const double* r)
      : v(x.project(r)), weight(Sign * h.a * x.q - h.c * v) {}

  __device__ void accumulate(const Source& x,
                             const Radial& h,
                             const double* r,
                             double& q,
                             double* p) const {
    q += h.k * x.q;
    q -= Sign * h.a * v;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      p[k] += weight * r[k];
      p[k] -= h.a * x.p[k];
    }
  }
};

// For u = p_i.r, v = p_j.r the pair scalar is
// q_i q_j K + a (q_j u - q_i v - p_i.p_j) - c u v.
// Its gradient in r is a linear combination of r, p_i and p_j. The
// radial coefficients are a = 2 K', c = 4 K'', b = 8 K''' for derivatives
// in r^2. The coefficient of p_i also enters the response.
__device__ __forceinline__ void derivative(const Source& left,
                                           const Source& right,
                                           const Radial& h,
                                           const double* r,
                                           const Projection<1>& forward,
                                           double& radial,
                                           double* gradient) {
  const double u = left.project(r);
  const double v = forward.v;
  const double product = left.project(right.p);
  radial += forward.weight * left.q;
  radial += (h.c * right.q - h.b * v) * u;
  radial -= h.c * product;
  const double other = -h.a * left.q - h.c * u;
#pragma unroll
  for (int a = 0; a < 3; ++a) {
    gradient[a] += forward.weight * left.p[a];
    gradient[a] += other * right.p[a];
  }
}

}  // namespace
}  // namespace deepmd::long_range
