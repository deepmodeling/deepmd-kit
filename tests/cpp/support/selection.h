// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <gtest/gtest.h>

#include <vector>

namespace deepmd_test {

// Atoms 3 through 5 are ghosts. Each species has local and ghost members.
// Reuse both vectors to expose stale indices after a shorter selection.
template <class T, class Error, class Select>
void check_selection(Select select) {
  const std::vector<int> types = {0, 1, 1, 0, 1, 1};
  const std::vector<T> coord(3 * types.size());
  std::vector<int> forward, backward;
  int ghosts = -1;
  select(forward, backward, ghosts, coord, types, 3, {1});
  EXPECT_EQ(forward, (std::vector<int>{-1, 0, 1, -1, 2, 3}));
  EXPECT_EQ(backward, (std::vector<int>{1, 2, 4, 5}));
  EXPECT_EQ(ghosts, 2);

  select(forward, backward, ghosts, coord, types, 3, {0});
  EXPECT_EQ(forward, (std::vector<int>{0, -1, -1, 1, -1, -1}));
  EXPECT_EQ(backward, (std::vector<int>{0, 3}));
  EXPECT_EQ(ghosts, 1);

  for (const int invalid : {-1, 7}) {
    EXPECT_THROW(select(forward, backward, ghosts, coord, types, invalid, {1}),
                 Error);
    EXPECT_EQ(forward, (std::vector<int>{0, -1, -1, 1, -1, -1}));
    EXPECT_EQ(backward, (std::vector<int>{0, 3}));
    EXPECT_EQ(ghosts, 1);
  }
}

}  // namespace deepmd_test
