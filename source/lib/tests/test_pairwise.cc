// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <vector>

#include "pairwise.h"

TEST(TestGroupAtoms, group_atoms) {
  std::vector<int> idxs = {1, 1, 1, 0, 0, 2, 2, 2, 3, 3, 0, 1};
  std::vector<std::vector<int>> fragments;
  deepmd::group_atoms_cpu(fragments, idxs);
  const std::vector<std::vector<int>> expected = {
      {3, 4, 10}, {0, 1, 2, 11}, {5, 6, 7}, {8, 9}};
  EXPECT_EQ(fragments, expected);
}

TEST(TestPairwiseMap, pairwise_map) {
  std::vector<int> idxs = {1, 1, 1, 0, 0, 2, 2, 2, 3, 3, 0, 1};
  std::vector<std::vector<int>> fragments;
  deepmd::group_atoms_cpu(fragments, idxs);
  std::vector<int> forward_qm_map, backward_qm_map, forward_qmmm_map,
      backward_qmmm_map;
  int nloc_qm, nloc_qmmm, nall_qm, nall_qmmm;
  deepmd::dprc_pairwise_map_cpu(
      forward_qm_map, backward_qm_map, forward_qmmm_map, backward_qmmm_map,
      nloc_qm, nloc_qmmm, nall_qm, nall_qmmm, fragments, 10, 12);
  EXPECT_EQ(forward_qm_map, std::vector<int>({3, 4, 10}));
  EXPECT_EQ(backward_qm_map,
            std::vector<int>({-1, -1, -1, 0, 1, -1, -1, -1, -1, -1, 2, -1}));
  const std::vector<int> forward_qmmm = {3, 4,  0,  1, 2, 10, 11, 3,  4,  5, 6,
                                         7, 10, -1, 3, 4, 8,  9,  -1, 10, -1};
  const std::vector<int> backward_qmmm = {
      2, 3, 4,  0,  1, -1, -1, -1, -1, -1, 5, 6,  -1, -1, -1, 0, 1, 2,
      3, 4, -1, -1, 5, -1, -1, -1, -1, 0,  1, -1, -1, -1, 2,  3, 5, -1};
  EXPECT_EQ(forward_qmmm_map, forward_qmmm);
  EXPECT_EQ(backward_qmmm_map, backward_qmmm);
  EXPECT_EQ(nloc_qm, 2);
  EXPECT_EQ(nloc_qmmm, 5);
  EXPECT_EQ(nall_qm, 3);
  EXPECT_EQ(nall_qmmm, 7);
}

TEST(TestPairwiseMap, single_fragment_with_placeholders) {
  // Local atoms 1 and 3 are placeholders, while atoms 4 and 5 are QM ghosts.
  std::vector<int> idxs = {0, -1, 0, -1, 0, 0};
  std::vector<std::vector<int>> fragments;
  deepmd::group_atoms_cpu(fragments, idxs);
  ASSERT_EQ(fragments.size(), 1);

  std::vector<int> forward_qm_map, backward_qm_map, forward_qmmm_map,
      backward_qmmm_map;
  int nloc_qm, nloc_qmmm, nall_qm, nall_qmmm;
  deepmd::dprc_pairwise_map_cpu(forward_qm_map, backward_qm_map,
                                forward_qmmm_map, backward_qmmm_map, nloc_qm,
                                nloc_qmmm, nall_qm, nall_qmmm, fragments, 4, 6);

  EXPECT_EQ(forward_qm_map, std::vector<int>({0, 2, 4, 5}));
  EXPECT_EQ(backward_qm_map, std::vector<int>({0, -1, 1, -1, 2, 3}));
  EXPECT_TRUE(forward_qmmm_map.empty());
  EXPECT_TRUE(backward_qmmm_map.empty());
  EXPECT_EQ(nloc_qm, 2);
  EXPECT_EQ(nloc_qmmm, 2);
  EXPECT_EQ(nall_qm, 4);
  EXPECT_EQ(nall_qmmm, 4);
}
