// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <vector>

#include "geometry/neighbors.h"
#include "neighbor_list.h"
#include "switcher.h"

namespace deepmd {
namespace environment {

inline void check_sections(const std::vector<int>& sec) {
  if (sec.empty() || sec.front() != 0 ||
      !std::is_sorted(sec.begin(), sec.end())) {
    throw deepmd_exception(
        "Expected nondecreasing neighbor sections from zero.");
  }
}

inline int check_batch(const InputNlist& list,
                       int nframes,
                       int nloc,
                       int nall,
                       const std::vector<int>& sec) {
  check_sections(sec);
  const int rows = neighbor_row_count(nframes, nloc);
  if (nall < nloc || list.inum != rows ||
      (rows && (!list.ilist || !list.numneigh || !list.firstneigh))) {
    throw deepmd_exception(
        "Expected one neighbor row per local atom in each frame and nall >= "
        "nloc.");
  }
  return rows;
}

// A radial slot contains s(r)/r. An angular slot also contains s(r) d/r^2,
// with d = x_neighbor - x_center. Each derivative is with respect to the
// center, so the switch contributes -s'(r) d/r times the unswitched value.
template <int Components, typename T>
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
    inline void evaluate_neighbor(T* value,
                                  T* deriv,
                                  const T* d,
                                  T r2,
                                  T inv_r,
                                  detail::type_identity_t<T> rmin,
                                  detail::type_identity_t<T> rmax) {
  const T r = r2 * inv_r;
  const T inv_r2 = inv_r * inv_r;
  const T inv_r4 = inv_r2 * inv_r2;
  const T inv_r3 = inv_r4 * r;
  T sw, dsw;
  spline5_switch(sw, dsw, r, rmin, rmax);

  const T radial = T(1) / r;
  value[0] = radial * sw;
  for (int k = 0; k < 3; ++k) {
    deriv[k] = d[k] * inv_r3 * sw - radial * dsw * d[k] * inv_r;
  }
  for (int c = 1; c < Components; ++c) {
    const T angular = d[c - 1] / r2;
    value[c] = angular * sw;
    for (int k = 0; k < 3; ++k) {
      const T diagonal = k == c - 1 ? inv_r2 : T(0);
      deriv[3 * c + k] = (2 * d[c - 1] * d[k] * inv_r4 - diagonal) * sw -
                         angular * dsw * d[k] * inv_r;
    }
  }
}

}  // namespace environment
}  // namespace deepmd
