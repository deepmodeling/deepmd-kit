// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cmath>

namespace deepmd {

inline double cos_switch(const double& xx,
                         const double& rmin,
                         const double& rmax) {
  if (xx < rmin) {
    return 1.;
  } else if (xx < rmax) {
    const double value = (xx - rmin) / (rmax - rmin) * M_PI;
    return 0.5 * (cos(value) + 1);
  } else {
    return 0.;
  }
}

inline void cos_switch(double& vv,
                       double& dd,
                       const double& xx,
                       const double& rmin,
                       const double& rmax) {
  if (xx < rmin) {
    dd = 0;
    vv = 1;
  } else if (xx < rmax) {
    double value = (xx - rmin) / (rmax - rmin) * M_PI;
    dd = -0.5 * sin(value) * M_PI / (rmax - rmin);
    vv = 0.5 * (cos(value) + 1);
  } else {
    dd = 0;
    vv = 0;
  }
}

inline void spline3_switch(double& vv,
                           double& dd,
                           const double& xx,
                           const double& rmin,
                           const double& rmax) {
  if (xx < rmin) {
    dd = 0;
    vv = 1;
  } else if (xx < rmax) {
    double uu = (xx - rmin) / (rmax - rmin);
    double du = 1. / (rmax - rmin);
    // s(u) = (1+2u)(1-u)^2
    // s'(u) = 2(2u+1)(u-1) + 2(u-1)^2
    vv = (1 + 2 * uu) * (1 - uu) * (1 - uu);
    dd = (2 * (2 * uu + 1) * (uu - 1) + 2 * (uu - 1) * (uu - 1)) * du;
  } else {
    dd = 0;
    vv = 0;
  }
}

template <typename FPTYPE>
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
    inline void spline5_switch(FPTYPE& vv,
                               FPTYPE& dd,
                               const FPTYPE& xx,
                               const float& rmin,
                               const float& rmax) {
  if (xx < rmin) {
    dd = 0;
    vv = 1;
  } else if (xx < rmax) {
    const FPTYPE u = (xx - rmin) / (rmax - rmin);
    const FPTYPE du = FPTYPE(1) / (rmax - rmin);
    const FPTYPE p = -6 * u * u + 15 * u - 10;
    vv = u * u * u * p + 1;
    dd = (3 * u * u * p + u * u * u * (-12 * u + 15)) * du;
  } else {
    dd = 0;
    vv = 0;
  }
}

}  // namespace deepmd
