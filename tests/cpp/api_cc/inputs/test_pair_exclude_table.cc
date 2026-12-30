// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <utility>

#include "common.h"
#ifdef BUILD_PYTORCH
#include "graph/tensors.h"
#endif

namespace {

TEST(PairExcludeTable, empty_exclude_is_identity_table) {
  // No excluded pairs -> empty table -> callers treat as "no exclusion".
  const auto table = deepmd::buildPairExcludeTable(2, {});
  EXPECT_TRUE(table.empty());
}

TEST(PairExcludeTable, symmetric_and_correct_for_one_pair) {
  // ntypes=2, exclude the (0,1) pair. Table is flat (ntypes+1)^2 = 9.
  const int ntypes = 2;
  const int n1 = ntypes + 1;
  const auto table =
      deepmd::buildPairExcludeTable(ntypes, {std::make_pair(0, 1)});
  ASSERT_EQ(table.size(), static_cast<size_t>(n1) * n1);
  // Excluded (both directions): center 0 <-> neighbour 1.
  EXPECT_EQ(table[0 * n1 + 1], 0);  // center type 0, neighbour type 1
  EXPECT_EQ(table[1 * n1 + 0], 0);  // center type 1, neighbour type 0
  // Kept: same-type and virtual-type (ntypes) rows/cols.
  EXPECT_EQ(table[0 * n1 + 0], 1);
  EXPECT_EQ(table[1 * n1 + 1], 1);
  EXPECT_EQ(table[0 * n1 + 2], 1);  // virtual (empty) neighbour type
  EXPECT_EQ(table[2 * n1 + 1], 1);
}

#ifdef BUILD_PYTORCH
TEST(PairExcludeTable, filters_edges_and_preserves_masked_slots) {
  const auto types = torch::tensor({0, 1, 1, 0}, torch::kInt64);
  const auto edges = torch::tensor(
      {{1, 2, 3, 0, 0, 2, 3, 1}, {0, 0, 0, 0, 1, 1, 1, 1}}, torch::kInt64);
  const auto valid = torch::tensor(
      {true, true, true, false, true, true, true, false}, torch::kBool);
  const auto expected = torch::tensor(
      {false, false, true, false, false, true, false, false}, torch::kBool);
  const auto keep =
      torch::tensor(deepmd::buildPairExcludeTable(2, {{0, 1}}), torch::kInt32);
  EXPECT_TRUE(torch::equal(
      deepmd::applyPairExclusion(edges, valid, types, keep, 2), expected));
  EXPECT_TRUE(torch::equal(
      deepmd::applyPairExclusion(edges, valid, types, {}, 2), valid));
}
#endif

}  // namespace
