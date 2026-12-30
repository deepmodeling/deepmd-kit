// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <vector>

#include "common.h"
#include "selection.h"
#include "test_utils.h"

TEST(TestSelectMap, type_selection) {
  deepmd_test::check_selection<double>(deepmd::select_by_type<double>);
  deepmd_test::check_selection<float>(deepmd::select_by_type<float>);
}

TEST(TestSelectMap, integer_rows) {
  const std::vector<int> values = {1, 2, 3, 4};
  std::vector<int> selected(2);
  deepmd::select_map(selected, values, {1, -1, 0, -1}, 1);
  EXPECT_EQ(selected, (std::vector<int>{3, 1}));
}

template <typename T>
class TestSelectCoordinates : public ::testing::Test {};

TYPED_TEST_SUITE(TestSelectCoordinates, ValueTypes);

TYPED_TEST(TestSelectCoordinates, vector_rows) {
  const std::vector<TypeParam> values = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  std::vector<TypeParam> selected(6);
  deepmd::select_map(selected, values, {1, -1, 0}, 3);
  EXPECT_EQ(selected, (std::vector<TypeParam>{7, 8, 9, 1, 2, 3}));
}

TYPED_TEST(TestSelectCoordinates,
           frame_stride_with_local_and_ghost_parameters) {
  const std::vector<int> types = {0, 2, 1, 0, 2};
  const int frames = 2, width = 2, ghosts = 2, ntypes = 2;
  const int nall = static_cast<int>(types.size());
  const std::vector<TypeParam> coord(3 * frames * nall);
  // Atoms 1 and 4 are virtual. Only atom 3 contributes a ghost row.
  for (const bool include_ghosts : {false, true}) {
    SCOPED_TRACE(include_ghosts ? "all atoms" : "local atoms");
    const std::vector<TypeParam> input =
        include_ghosts
            ? std::vector<TypeParam>{10, 11, 20, 21, 30, 31, 40, 41, 50,  51,
                                     60, 61, 70, 71, 80, 81, 90, 91, 100, 101}
            : std::vector<TypeParam>{10, 11, 20, 21, 30, 31,
                                     40, 41, 50, 51, 60, 61};
    const std::vector<TypeParam> expected =
        include_ghosts ? std::vector<TypeParam>{10, 11, 30, 31, 40, 41,
                                                60, 61, 80, 81, 90, 91}
                       : std::vector<TypeParam>{10, 11, 30, 31, 40, 41, 60, 61};
    std::vector<TypeParam> positions, parameters(expected.size());
    std::vector<int> selected, forward, backward;
    int nimages = 0, count = 0, local = 0;
    deepmd::select_real_atoms_coord(positions, selected, parameters, nimages,
                                    forward, backward, count, local, coord,
                                    types, input, ghosts, ntypes, frames, width,
                                    nall, include_ghosts);
    EXPECT_EQ(parameters, expected);
    EXPECT_EQ(local, 2);
    EXPECT_EQ(nimages, 1);
  }
}
