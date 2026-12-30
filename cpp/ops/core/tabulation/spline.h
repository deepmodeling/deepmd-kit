// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cmath>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define DEEPMD_SPLINE_INLINE __device__ __forceinline__
#else
#define DEEPMD_SPLINE_INLINE inline
#endif

namespace deepmd {
namespace spline {

// The table stores each quintic in local powers of x. Outside the grid the
// value follows the tangent at the endpoint, so the same slope also applies
// to the extrapolated part of the derivative.
template <typename T>
struct Point {
  int index;
  T x;
  T delta;

  DEEPMD_SPLINE_INLINE T slope(const T* c) const {
    return c[1] +
           (2 * c[2] + (3 * c[3] + (4 * c[4] + 5 * c[5] * x) * x) * x) * x;
  }

  DEEPMD_SPLINE_INLINE T value(const T* c) const {
    const T p =
        c[0] + (c[1] + (c[2] + (c[3] + (c[4] + c[5] * x) * x) * x) * x) * x;
    return delta == 0 ? p : p + slope(c) * delta;
  }
};

enum class Grid { Radial, Angular };

// The endpoint can lie in a partial interval. Select its left-hand interval
// in the precision of the stored knots, including on single-precision devices.
DEEPMD_SPLINE_INLINE float left_limit(float end, float start) {
  return nextafterf(end, start);
}

DEEPMD_SPLINE_INLINE double left_limit(double end, double start) {
  return nextafter(end, start);
}

template <Grid grid, typename T>
DEEPMD_SPLINE_INLINE Point<T> locate(
    T x, T lower, T upper, T end, T fine, T coarse) {
  // Angular tables include a coarse grid below the central fine region.
  const T start = grid == Grid::Angular ? -end : lower;
  if (x < start) {
    return {0, 0, x - start};
  }
  if (grid == Grid::Angular && x < lower) {
    const int i = int((x - start) / coarse);
    return {i, x - (i * coarse + start), 0};
  }
  const int first = grid == Grid::Angular ? int((lower - start) / coarse) : 0;
  const bool fine_only = grid == Grid::Radial && end <= upper;
  if (x < upper && !fine_only) {
    const int i = int((x - lower) / fine);
    return {first + i, x - (i * fine + lower), 0};
  }
  const int count = int((upper - lower) / fine);
  // A radial table with an extrapolation factor of one has no coarse rows.
  // Roundoff can place even the predecessor of the endpoint on the next knot.
  if (fine_only) {
    const T bounded = x < end ? x : end;
    const int index = int((bounded - lower) / fine);
    const int i = index < count ? index : count - 1;
    return {i, bounded - (i * fine + lower), x - bounded};
  }
  if (x < end) {
    const int i = int((x - upper) / coarse);
    return {first + count + i, x - (i * coarse + upper), 0};
  }
  const int i = int((left_limit(end, start) - upper) / coarse);
  return {first + count + i, end - (i * coarse + upper), x - end};
}

}  // namespace spline
}  // namespace deepmd

#undef DEEPMD_SPLINE_INLINE
