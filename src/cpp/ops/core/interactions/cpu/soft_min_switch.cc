// SPDX-License-Identifier: LGPL-3.0-or-later
#include "soft_min_switch.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "errors.h"
#include "switcher.h"
#include "utilities.h"

namespace {

template <typename T>
struct ActiveNeighbor {
  size_t slot;
  T distance;
  T scaled_offset;
  T weight;
};

}  // namespace

template <typename FPTYPE>
void deepmd::soft_min_switch_cpu(FPTYPE* sw_value,
                                 FPTYPE* sw_deriv,
                                 const FPTYPE* rij,
                                 const int* nlist,
                                 const int& nloc,
                                 const int& nnei,
                                 const FPTYPE& alpha,
                                 const FPTYPE& rmin,
                                 const FPTYPE& rmax) {
  if (!std::isfinite(alpha) || alpha <= 0 || !std::isfinite(rmin) ||
      !std::isfinite(rmax) || rmin < 0 || rmin >= rmax) {
    throw deepmd_exception(
        "Expected finite alpha > 0 and 0 <= rmin < rmax, got alpha=" +
        std::to_string(alpha) + ", rmin=" + std::to_string(rmin) +
        ", rmax=" + std::to_string(rmax));
  }
  if (nloc <= 0) {
    return;
  }
  std::fill_n(sw_value, nloc, FPTYPE(0));
  if (nnei <= 0) {
    return;
  }
  std::fill_n(sw_deriv, static_cast<size_t>(3) * nloc * nnei, FPTYPE(0));

  std::vector<ActiveNeighbor<FPTYPE>> active;
  active.reserve(static_cast<size_t>(nnei));

  // Shift exponents by each row's minimum neighbor distance so valid rows keep
  // unit-scale weights when exp(-r / alpha) would underflow, while rows with
  // no valid neighbors remain at zero.
  for (int i = 0; i < nloc; ++i) {
    active.clear();
    FPTYPE min_r = FPTYPE(0);
    const size_t begin = static_cast<size_t>(i) * nnei;
    const size_t end = begin + static_cast<size_t>(nnei);
    for (size_t slot = begin; slot < end; ++slot) {
      if (nlist[slot] < 0) {
        continue;
      }
      const FPTYPE* dr = rij + 3 * slot;
      const FPTYPE r = std::sqrt(deepmd::dot3(dr, dr));
      if (active.empty() || r < min_r) {
        min_r = r;
      }
      active.push_back({slot, r, FPTYPE(0), FPTYPE(0)});
    }
    if (active.empty()) {
      continue;
    }

    FPTYPE weight_sum = FPTYPE(0);
    FPTYPE weighted_delta = FPTYPE(0);
    FPTYPE weighted_u = FPTYPE(0);
    for (auto& item : active) {
      const FPTYPE delta = item.distance - min_r;
      const FPTYPE u = delta == FPTYPE(0) ? FPTYPE(0) : delta / alpha;
      const FPTYPE weight = std::exp(-u);
      item.scaled_offset = u;
      item.weight = weight;
      if (weight == FPTYPE(0)) {
        continue;
      }
      weight_sum += weight;
      weighted_delta += delta * weight;
      weighted_u += u * weight;
    }

    const FPTYPE mean_distance = min_r + weighted_delta / weight_sum;
    FPTYPE slope = FPTYPE(0);
    deepmd::spline5_switch(sw_value[i], slope, mean_distance, rmin, rmax);
    if (slope == FPTYPE(0)) {
      continue;
    }

    // With p_j = w_j / sum_k w_k and u_j = (r_j - min_r) / alpha,
    // d(mean_distance)/dr_j = p_j * (1 + mean_u - u_j). Using u_j directly
    // avoids cancellation between mean_distance and r_j when alpha is small.
    const FPTYPE mean_u = weighted_u / weight_sum;
    for (const auto& item : active) {
      if (item.weight == FPTYPE(0) || item.distance == FPTYPE(0)) {
        continue;
      }
      const FPTYPE weight_share = item.weight / weight_sum;
      const FPTYPE dmean_dr =
          weight_share * (FPTYPE(1) + (mean_u - item.scaled_offset));
      const FPTYPE scale = slope * dmean_dr;
      const size_t base = 3 * item.slot;
      const FPTYPE* dr = rij + base;
      for (int d = 0; d < 3; ++d) {
        sw_deriv[base + d] = scale * (dr[d] / item.distance);
      }
    }
  }
}

template void deepmd::soft_min_switch_cpu<double>(double* sw_value,
                                                  double* sw_deriv,
                                                  const double* rij,
                                                  const int* nlist,
                                                  const int& nloc,
                                                  const int& nnei,
                                                  const double& alpha,
                                                  const double& rmin,
                                                  const double& rmax);

template void deepmd::soft_min_switch_cpu<float>(float* sw_value,
                                                 float* sw_deriv,
                                                 const float* rij,
                                                 const int* nlist,
                                                 const int& nloc,
                                                 const int& nnei,
                                                 const float& alpha,
                                                 const float& rmin,
                                                 const float& rmax);
