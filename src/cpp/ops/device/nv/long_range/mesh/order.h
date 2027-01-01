// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <c10/util/Exception.h>

#include <cmath>
#include <cstdint>

namespace deepmd::long_range::pme {

constexpr int kMinOrder = 2;
constexpr int kMaxOrder = 12;

inline int spline_order(std::int64_t order) {
  TORCH_CHECK(order >= kMinOrder && order <= kMaxOrder,
              "PME: B-spline order must lie in [", kMinOrder, ", ", kMaxOrder,
              "], got ", order);
  return static_cast<int>(order);
}

inline void check_spacing(double spacing) {
  TORCH_CHECK(std::isfinite(spacing) && spacing > 0.0,
              "PME: mesh spacing must be finite and positive, got ", spacing);
}

}  // namespace deepmd::long_range::pme
