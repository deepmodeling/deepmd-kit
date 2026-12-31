// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <limits>
#include <vector>

#include "common.h"
#include "neighbor_list.h"

namespace deepmd {

TEST(TestNeighborListData, RoundTripWithEmptyRows) {
  using Rows = std::vector<std::vector<int>>;
  for (Rows input :
       {Rows(4),
        Rows{{}, {3, -1, 4}, {}, {std::numeric_limits<int>::min() | 1}}}) {
    SCOPED_TRACE(::testing::PrintToString(input));
    const auto check = [&](const InputNlist& list) {
      ASSERT_EQ(list.inum, input.size());
      ASSERT_NE(list.ilist, nullptr);
      ASSERT_NE(list.numneigh, nullptr);
      ASSERT_NE(list.firstneigh, nullptr);
      for (int i = 0; i < list.inum; ++i) {
        EXPECT_EQ(list.ilist[i], i);
        ASSERT_EQ(list.numneigh[i], input[i].size());
        if (!input[i].empty()) {
          ASSERT_NE(list.firstneigh[i], nullptr);
          EXPECT_EQ(std::vector<int>(list.firstneigh[i],
                                     list.firstneigh[i] + list.numneigh[i]),
                    input[i]);
        }
      }
    };
    std::vector<int> centers(input.size()), counts(input.size());
    std::vector<int*> first(input.size());
    InputNlist src(input.size(), centers.data(), counts.data(), first.data());
    convert_nlist(src, input);
    for (int row = 0; row < src.inum; ++row) {
      if (!counts[row]) {
        first[row] = nullptr;
      }
    }
    ASSERT_NO_FATAL_FAILURE(check(src));
    NeighborListData data;
    data.copy_from_nlist(src, 2);
    EXPECT_EQ(data.jlist, (Rows{input[0], input[1]}));
    EXPECT_THROW(data.copy_from_nlist(src, 5), deepmd_exception);
    data.copy_from_nlist(src);
    EXPECT_EQ(data.jlist, input);
    InputNlist out;
    data.make_inlist(out);
    check(out);
    src.mask = 3;
    data.copy_from_nlist(src);
    const int width = max_numneigh(src);
    data.padding();
    data.make_inlist(src);
    EXPECT_EQ(src.mask, ~0);
    for (int i = 0; i < src.inum; ++i) {
      ASSERT_EQ(src.numneigh[i], width);
      for (int j = 0; j < width; ++j) {
        const int expected =
            j < input[i].size() && input[i][j] != -1 ? input[i][j] & 3 : -1;
        EXPECT_EQ(src.firstneigh[i][j], expected);
      }
    }
  }
}

TEST(TestNeighborListData, CopyFromNlistInumZero) {
  InputNlist src;
  src.inum = 0;
  src.ilist = nullptr;
  src.numneigh = nullptr;
  src.firstneigh = nullptr;
  src.mask = ~0;

  NeighborListData data;
  ASSERT_NO_THROW(data.copy_from_nlist(src));
  EXPECT_TRUE(data.ilist.empty());
  EXPECT_TRUE(data.jlist.empty());
  data.ilist = {0};
  EXPECT_THROW(data.make_inlist(src), deepmd_exception);
  EXPECT_THROW(data.shuffle_exclude_empty({0}), deepmd_exception);
}

TEST(TestNeighborListData, MakeInlistClearsPriorPlanAndMapping) {
  std::vector<int> centers{0, 1}, counts{1, 1}, r0{1}, r1{0};
  std::vector<int*> first{r0.data(), r1.data()};
  int owners[2] = {0, 1};
  int swap_data[1] = {1};
  int* sendlist[1] = {swap_data};
  int comm = 0;
  InputNlist list(2, centers.data(), counts.data(), first.data(), 1, swap_data,
                  swap_data, swap_data, sendlist, swap_data, swap_data, &comm,
                  2);
  list.set_mapping(owners);

  NeighborListData data;
  data.copy_from_nlist(list);
  data.shuffle_exclude_empty({-1, 0});
  data.make_inlist(list);

  EXPECT_EQ(list.inum, 1);
  EXPECT_EQ(list.mask, ~0);
  EXPECT_EQ(list.mapping, nullptr);
  EXPECT_EQ(list.nswap, 0);
  EXPECT_EQ(list.sendnum, nullptr);
  EXPECT_EQ(list.recvnum, nullptr);
  EXPECT_EQ(list.firstrecv, nullptr);
  EXPECT_EQ(list.sendlist, nullptr);
  EXPECT_EQ(list.sendproc, nullptr);
  EXPECT_EQ(list.recvproc, nullptr);
  EXPECT_EQ(list.world, nullptr);
  EXPECT_EQ(list.nprocs, 1);
}

}  // namespace deepmd
