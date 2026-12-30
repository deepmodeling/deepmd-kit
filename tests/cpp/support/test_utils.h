// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <gtest/gtest.h>

#include <cmath>
#include <type_traits>
#include <utility>
#include <vector>

#include "common.h"
#include "energy_derivatives.h"
#include "periodic_neighbors.h"

using ValueTypes = testing::Types<double, float>;

namespace deepmd_test {

template <typename T>
inline constexpr double epsilon = std::is_same_v<T, double> ? 1e-10 : 1e-4;

// The view borrows all row storage. Rebind after modifying the rows.
struct NeighborRows : deepmd::NeighborListData {
  explicit NeighborRows(std::vector<std::vector<int>> rows) {
    jlist = std::move(rows);
  }

  template <typename List = deepmd::InputNlist>
  List view(int* owners = nullptr) & {
    const int n = jlist.size();
    ilist.resize(n);
    numneigh.resize(n);
    firstneigh.resize(n);
    List list(n, ilist.data(), numneigh.data(), firstneigh.data());
    convert_nlist(list, jlist);
    if (owners) {
      list.set_mapping(owners);
    }
    return list;
  }
};

}  // namespace deepmd_test

template <typename T>
void _fold_back(std::vector<T>& out,
                const std::vector<T>& in,
                const std::vector<int>& mapping,
                int nloc,
                int nall,
                int width) {
  ASSERT_EQ(mapping.size(), static_cast<std::size_t>(nall));
  ASSERT_EQ(in.size(), mapping.size() * width);
  out.assign(static_cast<std::size_t>(nloc) * width, T{});
  for (int row = 0; row < nall; ++row) {
    const int owner = mapping[row];
    ASSERT_GE(owner, 0);
    ASSERT_LT(owner, nloc);
    for (int d = 0; d < width; ++d) {
      out[owner * width + d] += in[row * width + d];
    }
  }
}
