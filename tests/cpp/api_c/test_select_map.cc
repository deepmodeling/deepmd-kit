// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <vector>

#include "deepmd.hpp"
#include "selection.h"

TEST(TestSelectMap, type_selection) {
  deepmd_test::check_selection<double>(deepmd::hpp::select_by_type<double>);
  deepmd_test::check_selection<float>(deepmd::hpp::select_by_type<float>);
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
  EXPECT_THROW(deepmd::hpp::select_map(out, values, {0}, 2),
               deepmd::hpp::deepmd_exception);
  EXPECT_THROW(deepmd::hpp::select_map(out, values, {0, 2}, 2),
               deepmd::hpp::deepmd_exception);
  EXPECT_THROW(deepmd::hpp::select_map(out, values, {}, 0),
               deepmd::hpp::deepmd_exception);
}
