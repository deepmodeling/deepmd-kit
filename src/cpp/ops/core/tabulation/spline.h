// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>

#include "errors.h"

#if defined(__CUDACC__) || defined(__HIPCC__)
#define DEEPMD_SPLINE_INLINE __host__ __device__ __forceinline__
#elif defined(_MSC_VER)
#define DEEPMD_SPLINE_INLINE __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#define DEEPMD_SPLINE_INLINE __attribute__((always_inline)) inline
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

// Each neighbor in SE-R and each neighbor pair in SE-T-TEBD yields one row.
inline std::int64_t point_count(int nloc, int ni, int nj = 1) {
  return nloc > 0 && ni > 0 && nj > 0 ? std::int64_t(nloc) * ni * nj : 0;
}

// The host reads the five grid parameters, including for device launches.
template <typename T>
struct Bounds {
  T lower;
  T upper;
  T end;
  T fine;
  T coarse;

  explicit Bounds(const T* info)
      : lower(info[0]),
        upper(info[1]),
        end(info[2]),
        fine(info[3]),
        coarse(info[4]) {}
};

// Sorted SE-A rows fold the entire suffix into its first padding slot.
// The first three angular components identify padding at every basis size.
template <typename T>
DEEPMD_SPLINE_INLINE bool is_padding(bool sorted, T x, T last, const T* em) {
  return sorted && x == last && em[1] == 0 && em[2] == 0 && em[3] == 0;
}

DEEPMD_SPLINE_INLINE int repeat_count(bool padding, int index, int nnei) {
  return padding ? nnei - index : 1;
}

// The endpoint can lie in a partial interval. Select its left-hand interval
// in the precision of the stored knots, including on single-precision devices.
DEEPMD_SPLINE_INLINE float left_limit(float end, float start) {
  return nextafterf(end, start);
}

DEEPMD_SPLINE_INLINE double left_limit(double end, double start) {
  return nextafter(end, start);
}

DEEPMD_SPLINE_INLINE int clamp_index(int index, int limit) {
  return index < limit ? index : limit - 1;
}

namespace detail {

template <typename T>
inline int checked_interval_count(T span, T stride, const char* label) {
  const T quotient = span / stride;
  // 2^31 is exact in float and double; every strictly smaller non-negative
  // value truncates to a valid non-negative 32-bit int.
  constexpr T limit = static_cast<T>(2147483648.0);
  if (!std::isfinite(quotient) || !(quotient >= T(0)) || !(quotient < limit)) {
    throw deepmd_exception(std::string("Invalid table_info ") + label +
                           " interval count: " + std::to_string(quotient));
  }
  return static_cast<int>(quotient);
}

}  // namespace detail

// Segment layout shared by host admission and coordinate lookup. Each region's
// interval count is truncated in the active scalar precision T, and interior
// lookups clamp within their region so roundoff near a transition cannot cross
// into the adjacent segment's knot origin.
template <Grid grid, typename T>
struct Layout {
  Bounds<T> bounds;
  T start;
  int first;
  int count;
  int tail;
  bool fine_only;

  static constexpr bool is_angular = grid == Grid::Angular;

  DEEPMD_SPLINE_INLINE static T grid_start(Bounds<T> b) {
    return is_angular ? -b.end : b.lower;
  }

  DEEPMD_SPLINE_INLINE static bool is_fine_only(Bounds<T> b) {
    return !is_angular && b.end <= b.upper;
  }

  DEEPMD_SPLINE_INLINE static T upper_tail_span(Bounds<T> b, T start_val) {
    return left_limit(b.end, start_val) - b.upper;
  }

  static Layout from_info(const T* info, std::int64_t width) {
    const Layout layout = parse(info);
    layout.check_addressing(width);
    return layout;
  }

 private:
  static Layout parse(const T* info) {
    if (info == nullptr) {
      throw deepmd_exception("table_info must not be null");
    }
    const Bounds<T> b(info);
    if (!std::isfinite(b.lower) || !std::isfinite(b.upper) ||
        !std::isfinite(b.end) || !std::isfinite(b.fine) ||
        !std::isfinite(b.coarse)) {
      throw deepmd_exception("table_info parameters must be finite");
    }
    if (!(b.fine > T(0))) {
      throw deepmd_exception("table_info fine stride must be positive, got " +
                             std::to_string(b.fine));
    }
    const T start_val = grid_start(b);
    const bool fine_only_val = is_fine_only(b);
    if (!fine_only_val && !(b.coarse > T(0))) {
      throw deepmd_exception("table_info coarse stride must be positive, got " +
                             std::to_string(b.coarse));
    }
    if (!(start_val <= b.lower && b.lower <= b.upper &&
          (fine_only_val ? b.lower <= b.end
                         : b.upper <= b.end && start_val < b.end))) {
      throw deepmd_exception(
          "Invalid table_info bounds [" + std::to_string(b.lower) + ", " +
          std::to_string(b.upper) + ", " + std::to_string(b.end) + "]");
    }

    const int first_val =
        is_angular ? detail::checked_interval_count(b.lower - start_val,
                                                    b.coarse, "lower coarse")
                   : 0;
    if (is_angular && start_val < b.lower && first_val <= 0) {
      throw deepmd_exception(
          "table_info must span at least one lower coarse interval");
    }
    const int count_val =
        detail::checked_interval_count(b.upper - b.lower, b.fine, "fine");
    if (fine_only_val) {
      if (count_val <= 0) {
        throw deepmd_exception(
            "Fine-only table_info must span at least one fine interval");
      }
      const int at_end =
          detail::checked_interval_count(b.end - b.lower, b.fine, "fine");
      return {b, start_val, 0, count_val, clamp_index(at_end, count_val), true};
    }
    if (b.lower < b.upper && count_val <= 0) {
      throw deepmd_exception("table_info must span at least one fine interval");
    }

    const T raw_tail = upper_tail_span(b, start_val) / b.coarse;
    // For angular tables with end == upper, left_limit(end, start) < upper;
    // requiring raw_tail > -1 guarantees int truncation yields tail == 0.
    constexpr T limit = static_cast<T>(2147483648.0);
    if (!std::isfinite(raw_tail) || !(raw_tail > T(-1)) ||
        !(raw_tail < limit)) {
      throw deepmd_exception(
          "Invalid table_info upper coarse interval count: " +
          std::to_string(raw_tail));
    }
    const int tail_val = static_cast<int>(raw_tail);
    const std::int64_t max_index = static_cast<std::int64_t>(first_val) +
                                   static_cast<std::int64_t>(count_val) +
                                   tail_val;
    if (max_index > std::numeric_limits<int>::max()) {
      throw deepmd_exception("Reachable table index " +
                             std::to_string(max_index) + " exceeds int range");
    }
    return {b, start_val, first_val, count_val, tail_val, false};
  }

  void check_addressing(std::int64_t width) const {
    constexpr std::int64_t max_int = std::numeric_limits<int>::max();
    if (width < 0) {
      throw deepmd_exception("Tabulation width must be non-negative, got " +
                             std::to_string(width));
    }
    if (width > max_int / 6 ||
        (width > 0 && required_rows() > max_int / (6 * width))) {
      throw deepmd_exception(
          "Tabulation table index exceeds 32-bit kernel addressing range");
    }
  }

 public:
  std::int64_t required_rows() const {
    return fine_only ? static_cast<std::int64_t>(tail) + 1
                     : static_cast<std::int64_t>(first) +
                           static_cast<std::int64_t>(count) +
                           static_cast<std::int64_t>(tail) + 1;
  }

  DEEPMD_SPLINE_INLINE Point<T> locate(T x) const {
    if (x < start) {
      return {0, 0, x - start};
    }
    if constexpr (is_angular) {
      if (x < bounds.lower) {
        const int i =
            clamp_index(static_cast<int>((x - start) / bounds.coarse), first);
        return {i, x - (i * bounds.coarse + start), 0};
      }
    }
    if constexpr (!is_angular) {
      if (fine_only) {
        if (x < bounds.end) {
          const int i = clamp_index(
              static_cast<int>((x - bounds.lower) / bounds.fine), count);
          return {i, x - (i * bounds.fine + bounds.lower), 0};
        }
        return {tail, bounds.end - (tail * bounds.fine + bounds.lower),
                x - bounds.end};
      }
    }
    if (x < bounds.upper) {
      const int i = clamp_index(
          static_cast<int>((x - bounds.lower) / bounds.fine), count);
      return {first + i, x - (i * bounds.fine + bounds.lower), 0};
    }
    if (x < bounds.end) {
      const int i = static_cast<int>((x - bounds.upper) / bounds.coarse);
      return {first + count + i, x - (i * bounds.coarse + bounds.upper), 0};
    }
    return {first + count + tail,
            bounds.end - (tail * bounds.coarse + bounds.upper), x - bounds.end};
  }
};

}  // namespace spline
}  // namespace deepmd

#undef DEEPMD_SPLINE_INLINE
