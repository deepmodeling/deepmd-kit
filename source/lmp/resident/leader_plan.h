// SPDX-FileCopyrightText: 2026 The DeePMD-kit contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#ifndef DP_LMP_RESIDENT_LEADER_PLAN_H
#define DP_LMP_RESIDENT_LEADER_PLAN_H

#include <algorithm>
#include <bit>
#include <vector>

namespace LAMMPS_NS::deepmd_resident {

// Fold surplus adjacent pairs into the first ranks of the binary tree.
// The inactive partners receive the complete result at the end.
struct LeaderPlan {
  struct Partner {
    int peer;
  };
  std::vector<Partner> partners;
  int extra = -1;
  bool active = true;

  void build(int rank, int size) {
    partners.clear();
    const int width = std::bit_floor(static_cast<unsigned>(size));
    const int surplus = size - width;
    extra = rank < 2 * surplus ? rank ^ 1 : -1;
    active = extra < 0 || (rank & 1);
    if (extra >= 0) {
      partners.push_back({extra});
    }
    if (!active) {
      return;
    }
    const int index = extra < 0 ? rank - surplus : rank / 2;
    for (int step = 1; step < width; step *= 2) {
      const int other = index ^ step;
      partners.push_back({other < surplus ? 2 * other + 1 : other + surplus});
    }
  }

  // exchange() finishes both operations before returning. A null buffer
  // omits that direction. Every send carries the same number of doubles.
  template <class Exchange>
  void reduce(double* values,
              double* scratch,
              int count,
              bool maximum,
              Exchange exchange,
              bool trailing_max = false) const {
    auto fold = [&] {
      for (int i = 0; i < count; ++i) {
        values[i] = (maximum || (trailing_max && i == count - 1))
                        ? std::max(values[i], scratch[i])
                        : values[i] + scratch[i];
      }
    };
    if (extra >= 0) {
      if (!active) {
        exchange(extra, values, nullptr);
        exchange(extra, nullptr, values);
        return;
      }
      exchange(extra, nullptr, scratch);
      fold();
    }
    for (const auto& partner : partners) {
      if (partner.peer == extra) {
        continue;
      }
      exchange(partner.peer, values, scratch);
      fold();
    }
    if (extra >= 0) {
      exchange(extra, values, nullptr);
    }
  }
};

}  // namespace LAMMPS_NS::deepmd_resident
#endif
