// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <vector>

#include "deepmd.hpp"
#include "selection.h"

TEST(TestSelectMap, type_selection) {
  deepmd_test::check_selection<double, deepmd::hpp::deepmd_exception>(
      deepmd::hpp::select_by_type<double>);
  deepmd_test::check_selection<float, deepmd::hpp::deepmd_exception>(
      deepmd::hpp::select_by_type<float>);
}

TEST(TestSelectMapLayout, checks_local_prefix_and_empty_selection) {
  std::vector<int> out;
  const std::vector<int> values = {1, 2, 3, 4};
  deepmd::hpp::select_map(out, values, {1, -1, 0, -1}, 1);
  EXPECT_EQ(out, (std::vector<int>{3, 1}));
  deepmd::hpp::select_map(out, values, {0, -1, 1}, 2);
  EXPECT_EQ(out, (std::vector<int>{1, 2}));
  deepmd::hpp::select_map(out, values, {-1, -1}, 2);
  EXPECT_TRUE(out.empty());
  auto inplace = values;
  deepmd::hpp::select_map(inplace, inplace, {-1, 0}, 2);
  EXPECT_EQ(inplace, (std::vector<int>{3, 4}));
  std::vector<int> indices{1, -1, -1, 0};
  deepmd::hpp::select_map(indices, values, indices, 1);
  EXPECT_EQ(indices, (std::vector<int>{4, 1}));
  EXPECT_THROW(deepmd::hpp::select_map(out, values, {0}, 2),
               deepmd::hpp::deepmd_exception);
  EXPECT_THROW(deepmd::hpp::select_map(out, values, {0, 0}, 2),
               deepmd::hpp::deepmd_exception);
  EXPECT_THROW(deepmd::hpp::select_map(out, values, {0, 2}, 2),
               deepmd::hpp::deepmd_exception);
  EXPECT_THROW(deepmd::hpp::select_map(out, values, {}, 0),
               deepmd::hpp::deepmd_exception);
}

TEST(TestSelectMapC,
     rejects_invalid_counts_and_null_pointers_without_crashing) {
  const int atype[] = {0, 1};
  const int sel[] = {0};
  int nreal = 9;
  int nghost_real = 9;
  DP_SelectByType(-1, atype, 0, 1, sel, nullptr, &nreal, nullptr, &nghost_real);
  EXPECT_EQ(nreal, 0);
  EXPECT_EQ(nghost_real, 0);

  nreal = 9;
  nghost_real = 9;
  DP_SelectByType(2, nullptr, 0, 1, sel, nullptr, &nreal, nullptr,
                  &nghost_real);
  EXPECT_EQ(nreal, 0);
  EXPECT_EQ(nghost_real, 0);

  const int in[] = {10, 20, 30, 40};
  const int good_fwd[] = {0, 1};
  const int oob_fwd[] = {0, 2};
  int out[] = {-7, -7, -7, -7};
  DP_SelectMapInt(in, good_fwd, 0, 2, 2, out);
  DP_SelectMapInt(in, good_fwd, -1, 2, 2, out);
  DP_SelectMapInt(in, nullptr, 2, 2, 2, out);
  DP_SelectMapInt(in, oob_fwd, 2, 2, 2, out);
  for (int value : out) {
    EXPECT_EQ(value, -7);
  }
}
