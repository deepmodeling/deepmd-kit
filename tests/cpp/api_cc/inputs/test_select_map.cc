// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <numeric>
#include <vector>

#include "common.h"
#include "selection.h"
#include "test_utils.h"

TEST(TestSelectMap, type_selection) {
  deepmd_test::check_selection<double, deepmd::deepmd_exception>(
      deepmd::select_by_type<double>);
  deepmd_test::check_selection<float, deepmd::deepmd_exception>(
      deepmd::select_by_type<float>);
}

TEST(TestSelectMap, integer_rows) {
  const std::vector<int> values = {1, 2, 3, 4};
  std::vector<int> selected(2);
  deepmd::select_map(selected, values, {1, -1, 0, -1}, 1);
  EXPECT_EQ(selected, (std::vector<int>{3, 1}));

  const std::vector<int> map{1, 0, -1};
  deepmd::select_map(selected, values, {0, -1, 1}, 1, 2, 1, 2);
  EXPECT_EQ(selected, (std::vector<int>{1, 3}));
  EXPECT_THROW(deepmd::select_map(selected, values, map, 0),
               deepmd::deepmd_exception);
  EXPECT_THROW(deepmd::select_map(selected, values, map, 0, 0),
               deepmd::deepmd_exception);
  EXPECT_THROW(deepmd::select_map(selected, values, map, 3),
               deepmd::deepmd_exception);
  std::vector<int> odd_out(3);
  EXPECT_THROW(deepmd::select_map(odd_out, {10, 20}, {0}, 2),
               deepmd::deepmd_exception);
  EXPECT_THROW(deepmd::select_map(selected, values, map, 1),
               deepmd::deepmd_exception);
  EXPECT_THROW(deepmd::select_map(selected, values, map, 1, 2, 1, 2),
               deepmd::deepmd_exception);
  EXPECT_THROW(deepmd::select_map_inv(selected, values, {0, 4}, 1),
               deepmd::deepmd_exception);

  const std::vector<int> types = {2, 0, 1, 0};
  deepmd::AtomMap grouping(types.begin(), types.end());
  selected.resize(values.size());
  grouping.forward<int>(selected.begin(), values.begin());
  EXPECT_EQ(selected, (std::vector<int>{2, 4, 3, 1}));
  std::vector<int> restored(values.size());
  grouping.backward<int>(restored.begin(), selected.begin());
  EXPECT_EQ(restored, values);
}

TEST(TestSelectMap, in_place_selection_preserves_unmapped_rows) {
  std::vector<int> values{1, 2, 3};
  const std::vector<int> map{2, -1, 0};
  deepmd::select_map(values, values, map, 1);
  EXPECT_EQ(values, (std::vector<int>{3, 2, 1}));
  deepmd::select_map_inv(values, values, map, 1);
  EXPECT_EQ(values, (std::vector<int>{1, 2, 3}));

  auto indices = map;
  deepmd::select_map(indices, values, indices, 1);
  EXPECT_EQ(indices, (std::vector<int>{3, -1, 1}));
  indices = map;
  deepmd::select_map_inv(indices, values, indices, 1);
  EXPECT_EQ(indices, (std::vector<int>{3, -1, 1}));
}

TEST(TestSelectMap, fold_ghosts_into_local_owners_per_frame) {
  std::vector<double> values{1, 2, 3, 4, 5, 6, 7, 8};
  const auto input = values;
  for (const std::vector<int>& map :
       {std::vector<int>{0, 1, 1}, {0, 1, 1, -1}, {0, 1, 2, 1}}) {
    EXPECT_THROW(deepmd::fold_back(values, values, map, 2, 4, 1, 2),
                 deepmd::deepmd_exception);
  }
  EXPECT_THROW(deepmd::fold_back(values, values, {}, 4, 4, 3),
               deepmd::deepmd_exception);
  EXPECT_THROW(deepmd::fold_back(values, values, {}, 5, 4, 1, 2),
               deepmd::deepmd_exception);
  EXPECT_THROW(deepmd::fold_back(values, values, {}, 4, 4, 0),
               deepmd::deepmd_exception);
  EXPECT_THROW(deepmd::fold_back(values, values, {}, 4, 4, 1, -1),
               deepmd::deepmd_exception);
  EXPECT_EQ(values, input);

  deepmd::fold_back(values, values, {0, 1, 1, 1}, 2, 4, 1, 2);
  EXPECT_EQ(values, (std::vector<double>{1, 9, 5, 21}));
  deepmd::fold_back(values, input, {}, 4, 4, 1, 2);
  EXPECT_EQ(values, input);
  deepmd::fold_back(values, {}, {}, 4, 4, 1, 0);
  EXPECT_TRUE(values.empty());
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
  // The last coordinate triplet of each frame has no type or parameters.
  std::vector<TypeParam> coord(3 * frames * (nall + 1));
  std::iota(coord.begin(), coord.end(), TypeParam(0));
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
    std::vector<TypeParam> positions,
        parameters(include_ghosts ? 0 : expected.size());
    std::vector<int> selected, forward, backward;
    int nimages = 0, count = 0, local = 0;
    deepmd::select_real_atoms_coord(positions, selected, parameters, nimages,
                                    forward, backward, count, local, coord,
                                    types, input, ghosts, ntypes, frames, width,
                                    nall, include_ghosts);
    EXPECT_EQ(positions,
              (std::vector<TypeParam>{0, 1, 2, 6, 7, 8, 9, 10, 11, 18, 19, 20,
                                      24, 25, 26, 27, 28, 29}));
    EXPECT_EQ(selected, (std::vector<int>{0, 1, 0}));
    EXPECT_EQ(parameters, expected);
    EXPECT_EQ(count, 3);
    EXPECT_EQ(local, 2);
    EXPECT_EQ(nimages, 1);
    deepmd::select_real_atoms_coord(positions, selected, parameters, nimages,
                                    forward, backward, count, local, coord,
                                    types, {}, ghosts, ntypes, frames, 0, nall,
                                    include_ghosts);
    EXPECT_TRUE(parameters.empty());

    // In-place aliasing preserves values across virtual-atom filtering and
    // leaves inputs untouched when parameter validation fails.
    auto inplace_coord = coord;
    auto inplace_types = types;
    auto inplace_param = input;
    deepmd::select_real_atoms_coord(
        inplace_coord, inplace_types, inplace_param, nimages, forward, backward,
        count, local, inplace_coord, inplace_types, inplace_param, ghosts,
        ntypes, frames, width, nall, include_ghosts);
    EXPECT_EQ(inplace_coord, positions);
    EXPECT_EQ(inplace_types, selected);
    EXPECT_EQ(inplace_param, expected);

    auto untouched_coord = coord;
    auto untouched_types = types;
    std::vector<TypeParam> bad_param{TypeParam(1)};
    EXPECT_THROW(
        deepmd::select_real_atoms_coord(
            untouched_coord, untouched_types, bad_param, nimages, forward,
            backward, count, local, untouched_coord, untouched_types, bad_param,
            ghosts, ntypes, frames, width, nall, include_ghosts),
        deepmd::deepmd_exception);
    EXPECT_EQ(untouched_coord, coord);
    EXPECT_EQ(untouched_types, types);
    EXPECT_EQ(bad_param, (std::vector<TypeParam>{TypeParam(1)}));
  }
}
