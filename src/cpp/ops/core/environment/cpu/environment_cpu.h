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

// The OpenMP batch reports invalid rows after leaving the parallel region.
// Nonnegative results identify a valid type whose quota was exhausted.
enum RowStatus { InvalidIndex = -3, InvalidType = -2, Complete = -1 };

inline int check_row(int status) {
  if (status == InvalidIndex) {
    throw deepmd_exception("Neighbor index is outside the atom range.");
  }
  if (status == InvalidType) {
    throw deepmd_exception("Neighbor type is outside the slot table.");
  }
  return status;
}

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
               std::size_t nall,
               int mask = -1,
               const int* selection_type = nullptr) {
  std::fill_n(output, sec.back(), -1);
  if (type[center] < 0) {
    return Complete;
  }
  const int* quota = selection_type ? selection_type : type;
  std::vector<NeighborInfo<float>> candidates;
  candidates.reserve(count);
  const float rcut2 = rcut * rcut;
  for (std::size_t k = 0; k < count; ++k) {
    const int j = InputNlist::decode(neighbors[k], mask);
    if (j == -1) {
      continue;
    }
    if (j < 0 || static_cast<std::size_t>(j) >= nall) {
      return InvalidIndex;
    }
    if (quota[j] < 0) {
      continue;
    }
    float diff[3];
    for (int d = 0; d < 3; ++d) {
      diff[d] = static_cast<float>(coord[std::size_t(j) * 3 + d]) -
                static_cast<float>(coord[std::size_t(center) * 3 + d]);
    }
    const float r2 = dot3(diff, diff);
    if (r2 <= rcut2) {
      if (static_cast<std::size_t>(quota[j]) >= sec.size() - 1) {
        return InvalidType;
      }
      candidates.push_back({quota[j], r2, j});
    }
  }
  std::sort(candidates.begin(), candidates.end());

  std::vector<int> next = sec;
  int overflowed = Complete;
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
