// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cmath>

namespace deepmd {

namespace detail {

template <typename T>
struct type_identity {
  using type = T;
};

template <typename T>
using type_identity_t = typename type_identity<T>::type;

// Evaluate symmetric C^k cutoff switches from the closer endpoint so values
// stay in [0, 1] and derivatives avoid cancellation near both rmin and rmax.
inline double cosine_cutoff(double x, double rmin, double rmax, double* deriv) {
  if (deriv) {
    *deriv = 0;
  }
  if (x < rmin) {
    return 1;
  }
  if (x >= rmax) {
    return 0;
  }
  const double span = rmax - rmin;
  const double left = x - rmin;
  const double right = rmax - x;
  const bool near_max = right < left;
  const double t = (near_max ? right : left) / span;
  const double s = std::sin(0.5 * M_PI * t);
  if (deriv) {
    *deriv = -0.5 * std::sin(M_PI * t) * M_PI / span;
  }
  return near_max ? s * s : 1.0 - s * s;
}

}  // namespace detail

inline double cos_switch(const double& xx,
                         const double& rmin,
                         const double& rmax) {
  return detail::cosine_cutoff(xx, rmin, rmax, nullptr);
}

inline void cos_switch(double& vv,
                       double& dd,
                       const double& xx,
                       const double& rmin,
                       const double& rmax) {
  vv = detail::cosine_cutoff(xx, rmin, rmax, &dd);
}

inline void spline3_switch(double& vv,
                           double& dd,
                           const double& xx,
                           const double& rmin,
                           const double& rmax) {
  if (xx < rmin) {
    dd = 0;
    vv = 1;
  } else if (xx >= rmax) {
    dd = 0;
    vv = 0;
  } else {
    const double span = rmax - rmin;
    const double left = xx - rmin;
    const double right = rmax - xx;
    const bool near_max = right < left;
    const double t = (near_max ? right : left) / span;
    // s(u) = 1 - u^2(3 - 2u) = (1 - u)^2(3 - 2(1 - u)), s'(u) = -6u(1 - u).
    const double tail = t * t * (3.0 - 2.0 * t);
    vv = near_max ? tail : 1.0 - tail;
    dd = (-6.0 * t * (1.0 - t)) / span;
  }
}

template <typename FPTYPE>
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
    inline void spline5_switch(FPTYPE& vv,
                               FPTYPE& dd,
                               const FPTYPE& xx,
                               const detail::type_identity_t<FPTYPE>& rmin,
                               const detail::type_identity_t<FPTYPE>& rmax) {
  if (xx < rmin) {
    dd = 0;
    vv = 1;
  } else if (xx >= rmax) {
    dd = 0;
    vv = 0;
  } else {
    const FPTYPE span = rmax - rmin;
    const FPTYPE left = xx - rmin;
    const FPTYPE right = rmax - xx;
    const bool near_max = right < left;
    const FPTYPE t = (near_max ? right : left) / span;
    // s(u) = 1 - P(u) = P(1 - u) with P(t) = t^3(10 - 15t + 6t^2),
    // s'(u) = -30u^2(1 - u)^2.
    const FPTYPE tail =
        t * t * t * (FPTYPE(10) + t * (FPTYPE(-15) + FPTYPE(6) * t));
    const FPTYPE one_minus_t = FPTYPE(1) - t;
    vv = near_max ? tail : FPTYPE(1) - tail;
    dd = (FPTYPE(-30) * t * t * one_minus_t * one_minus_t) / span;
  }
}

}  // namespace deepmd
