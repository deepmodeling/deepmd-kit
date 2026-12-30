// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <vector>

#include "common.h"
#include "neighbor_list.h"

// The two swaps receive atoms [6, 8) and [7, 10), independently of
// the send lists. Atoms 4, 7 and 9 are virtual in the mixed case.
class TestRemapCommSendlist : public ::testing::Test {
 protected:
  std::vector<int> fwd_map = {0, 1, 2, 3, -1, 4, 5, -1, 6, -1};

  std::vector<int> sendlist_swap0 = {2, 4, 5};
  std::vector<int> sendlist_swap1 = {6, 7, 8, 9};
  int* sendlist_ptrs[2];

  int sendnum_arr[2] = {3, 4};
  int recvnum_arr[2] = {2, 3};
  int firstrecv_arr[2] = {6, 7};

  deepmd::InputNlist lmp_list;

  void SetUp() override {
    sendlist_ptrs[0] = sendlist_swap0.data();
    sendlist_ptrs[1] = sendlist_swap1.data();
    lmp_list.nswap = 2;
    lmp_list.sendnum = sendnum_arr;
    lmp_list.recvnum = recvnum_arr;
    lmp_list.firstrecv = firstrecv_arr;
    lmp_list.sendlist = sendlist_ptrs;
  }

  void check(const std::vector<int>& mapping,
             const std::vector<std::vector<int>>& rows,
             const std::vector<int>& sent,
             const std::vector<int>& received) {
    std::vector<std::vector<int>> sendlist;
    std::vector<int> sendnum, recvnum;
    deepmd::remap_comm_sendlist(sendlist, sendnum, recvnum, lmp_list, mapping);
    EXPECT_EQ(sendlist, rows);
    EXPECT_EQ(sendnum, sent);
    EXPECT_EQ(recvnum, received);
  }
};

TEST_F(TestRemapCommSendlist, filters_each_direction_independently) {
  check(fwd_map, {{2, 4}, {5, 6}}, {2, 2}, {1, 1});
}

TEST_F(TestRemapCommSendlist, no_virtual_atoms) {
  check({0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, {sendlist_swap0, sendlist_swap1},
        {3, 4}, {2, 3});
}

TEST_F(TestRemapCommSendlist, all_virtual_in_swap) {
  check(std::vector<int>(10, -1), {{}, {}}, {0, 0}, {0, 0});
}
