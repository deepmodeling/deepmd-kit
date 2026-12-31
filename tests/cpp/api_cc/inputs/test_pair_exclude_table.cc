// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <vector>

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
  // The last row and column represent virtual atoms.
  const auto table = deepmd::buildPairExcludeTable(2, {{0, 1}});
  EXPECT_EQ(table, (std::vector<int>{1, 0, 1, 0, 1, 1, 1, 1, 1}));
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
      deepmd::runtime::apply_pair_mask(edges, valid, types, keep, 2),
      expected));
  EXPECT_TRUE(torch::equal(
      deepmd::runtime::apply_pair_mask(edges, valid, types, {}, 2), valid));
}
#endif

}  // namespace
