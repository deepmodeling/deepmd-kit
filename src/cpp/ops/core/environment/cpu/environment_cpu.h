// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "SimulationRegion.h"
#include "environment/environment.h"
#include "utilities.h"

namespace deepmd {
namespace environment {

template <typename T>
struct NeighborInfo {
  int type;
  T dist;
  int index;

  bool operator<(const NeighborInfo& other) const {
    return type < other.type ||
           (type == other.type &&
            (dist < other.dist || (dist == other.dist && index < other.index)));
  }
};

// Selection uses single-precision positions and squared distances even when
// the environment matrix is evaluated in double precision.
template <typename T>
int format_row(int* output,
               const T* coord,
               const int* type,
               int center,
               const int* neighbors,
               std::size_t count,
               float rcut,
               const std::vector<int>& sec,
               int mask = -1) {
  std::fill_n(output, sec.back(), -1);
  std::vector<NeighborInfo<float>> candidates;
  candidates.reserve(count);
  const float rcut2 = rcut * rcut;
  for (std::size_t k = 0; k < count; ++k) {
    const int j = neighbors[k] & mask;
    if (type[j] < 0) {
      continue;
    }
    float diff[3];
    for (int d = 0; d < 3; ++d) {
      diff[d] = static_cast<float>(coord[std::size_t(j) * 3 + d]) -
                static_cast<float>(coord[std::size_t(center) * 3 + d]);
    }
    const float r2 = dot3(diff, diff);
    if (r2 <= rcut2) {
      candidates.push_back({type[j], r2, j});
    }
  }
  std::sort(candidates.begin(), candidates.end());

  std::vector<int> next = sec;
  int overflowed = -1;
  for (const auto& neighbor : candidates) {
    const int t = neighbor.type;
    if (next[t] < sec[t + 1]) {
      output[next[t]++] = neighbor.index;
    } else {
      overflowed = t;
    }
  }
  return overflowed;
}

template <int Components, typename T>
void evaluate_row(T* values,
                  T* deriv,
                  T* rij,
                  const T* coord,
                  int center,
                  const int* neighbors,
                  const std::vector<int>& sec,
                  detail::type_identity_t<T> rmin,
                  detail::type_identity_t<T> rmax,
                  const SimulationRegion<T>* region = nullptr) {
  const std::size_t nnei = sec.back();
  if (nnei == 0) {
    return;
  }
  std::fill_n(values, nnei * Components, T(0));
  std::fill_n(deriv, nnei * Components * 3, T(0));
  std::fill_n(rij, nnei * 3, T(0));
  const T* origin = coord + std::size_t(center) * 3;
  for (std::size_t t = 1; t < sec.size(); ++t) {
    for (std::size_t k = sec[t - 1]; k < sec[t] && neighbors[k] >= 0; ++k) {
      const T* pos = coord + std::size_t(neighbors[k]) * 3;
      T* diff = rij + k * 3;
      if (region) {
        region->diffNearestNeighbor(pos[0], pos[1], pos[2], origin[0],
                                    origin[1], origin[2], diff[0], diff[1],
                                    diff[2]);
      } else {
        for (int d = 0; d < 3; ++d) {
          diff[d] = pos[d] - origin[d];
        }
      }
      const T r2 = dot3(diff, diff);
      const T inv_r = T(1) / sqrt(r2);
      evaluate_neighbor<Components>(values + k * Components,
                                    deriv + k * Components * 3, diff, r2, inv_r,
                                    rmin, rmax);
    }
  }
}

}  // namespace environment
}  // namespace deepmd
