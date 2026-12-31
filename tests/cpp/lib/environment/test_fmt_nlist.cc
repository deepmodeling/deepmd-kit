// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <numeric>
#include <string>
#include <vector>

#include "errors.h"
#include "neighbor_rows.h"

namespace {

using deepmd_test::BatchedNeighborRows;
using deepmd_test::image_neighbors;
using deepmd_test::two_cells;

const std::vector<int> kFullRows = {
    33, -1, -1, -1, -1, -1, -1, -1, -1, -1, 1,  32, 34, 35, -1, -1, -1, -1,
    -1, -1, 0,  33, -1, -1, -1, -1, -1, -1, -1, -1, 32, 34, 35, -1, -1, -1,
    -1, -1, -1, -1, 6,  3,  -1, -1, -1, -1, -1, -1, -1, -1, 7,  4,  5,  -1,
    -1, -1, -1, -1, -1, -1, 6,  -1, -1, -1, -1, -1, -1, -1, -1, -1, 4,  5,
    2,  7,  -1, -1, -1, -1, -1, -1, 3,  6,  -1, -1, -1, -1, -1, -1, -1, -1,
    5,  2,  7,  -1, -1, -1, -1, -1, -1, -1, 3,  6,  -1, -1, -1, -1, -1, -1,
    -1, -1, 4,  2,  7,  -1, -1, -1, -1, -1, -1, -1,
};

struct Quota {
  std::vector<int> sections;
  int overflow;

  std::vector<int> expected() const {
    const int width = sections[1];
    std::vector<int> result;
    for (auto it = kFullRows.begin(); it != kFullRows.end(); it += 10) {
      result.insert(result.end(), it, it + width);
    }
    return result;
  }
};

const Quota kQuotas[] = {{{0, 10, 20}, -1}, {{0, 2, 4}, 1}};

TEST(TestFormatNlist, skips_inactive_candidates) {
  const std::vector<double> positions{0, 0, 0, 1, 0, 0, 2, 0, 0, 3, 0, 0};
  std::vector<int> angular, radial;
  const SimulationRegion<double> region;
  EXPECT_EQ(
      format_nlist_i_fill_a(angular, radial, positions, 1, {0, -1, 0, 0},
                            region, false, 0, {1, 3}, {2}, 4., {0, 1}, {0, 1}),
      -1);
  EXPECT_EQ(angular, (std::vector<int>{2}));
  EXPECT_EQ(radial, (std::vector<int>{3}));
}

TEST(TestFormatNlist, standalone_input_bounds) {
  const std::vector<double> coord{0., 0., 0., 1., 0., 0.};
  std::vector<int> types{-1, 1}, candidates{-1, 1}, slots;
  int center = 0, count = candidates.size(), *row = candidates.data();
  deepmd::InputNlist input(1, &center, &count, &row);
  const auto single = [&](const std::vector<int>& sec) {
    return format_nlist_i_cpu(slots, coord, types, 0, candidates, 2.f, sec);
  };
  const auto batch = [&](const std::vector<int>& sec) {
    deepmd::format_nlist_cpu(slots.data(), input, coord.data(), types.data(), 0,
                             0, 2.f, sec);
  };
  for (int t : {-1, 0}) {
    types[0] = t;
    ASSERT_EQ(single({0, 0, 1}), -1);
    EXPECT_EQ(slots, (std::vector<int>{t < 0 ? -1 : 1}));
    slots[0] = -2;
    batch({0, 0, 1});
    EXPECT_EQ(slots.front(), t < 0 ? -1 : 1);
  }
  EXPECT_THROW(single({0, 1}), deepmd::deepmd_exception);
  EXPECT_THROW(batch({0, 1}), deepmd::deepmd_exception);
  EXPECT_THROW(single({}), deepmd::deepmd_exception);
  EXPECT_THROW(batch({0, 1, 0}), deepmd::deepmd_exception);
  candidates[1] = 2;
  EXPECT_THROW(single({0, 1}), deepmd::deepmd_exception);
}

TEST(TestFormatNlist, cpu) {
  const auto& coord = two_cells.expected_coordinates;
  const auto& types = two_cells.expected_types;
  const int nloc = two_cells.types.size();
  const auto local = deepmd_test::full_neighbors(nloc);
  SimulationRegion<double> region;
  region.reinitBox(two_cells.box.data());
  BatchedNeighborRows rows;
  rows.add_neighbor_flags();
  for (const auto& quota : kQuotas) {
    const int width = quota.sections.back();
    SCOPED_TRACE(width);
    const auto expected = quota.expected();
    for (int i = 0; i < nloc; ++i) {
      SCOPED_TRACE(i);
      const auto start = expected.begin() + i * width;
      std::vector<int> reference(start, start + width);
      std::vector<int> slots(width, -2), radial;
      EXPECT_EQ(
          format_nlist_i_fill_a(slots, radial, coord, 2, types, region, false,
                                i, image_neighbors[i], {}, two_cells.cutoff,
                                quota.sections, {0, 0, 0}),
          quota.overflow);
      EXPECT_EQ(slots, reference);
      slots.assign(width, -2);
      EXPECT_EQ(format_nlist_i_cpu(slots, coord, types, i, image_neighbors[i],
                                   two_cells.cutoff, quota.sections),
                quota.overflow);
      EXPECT_EQ(slots, reference);

      for (int& j : reference) {
        if (j >= 0) {
          j = two_cells.expected_owners[j];
        }
      }
      slots.assign(width, -2);
      EXPECT_EQ(
          format_nlist_i_fill_a(slots, radial, two_cells.coordinates, 2,
                                two_cells.types, region, true, i, local[i], {},
                                two_cells.cutoff, quota.sections, {0, 0, 0}),
          quota.overflow);
      EXPECT_EQ(slots, reference);
    }
    std::vector<int> formatted(nloc * width);
    deepmd::format_nlist_cpu(formatted.data(), rows.list, coord.data(),
                             types.data(), nloc, types.size(), two_cells.cutoff,
                             quota.sections);
    EXPECT_EQ(formatted, expected);
  }
}

#if DEEPMD_USE_CUDA || DEEPMD_USE_ROCM
using deepmd_test::DeviceBuffer;

void check_gpu(deepmd::InputNlist& input,
               const std::vector<double>& coord,
               const std::vector<int>& types,
               int capacity,
               float cutoff,
               const std::vector<int>& sections,
               const std::vector<int>& expected) {
  ASSERT_LE(deepmd::max_numneigh(input), capacity);
  const int nloc = input.inum;
  const deepmd::NeighborSortWorkspace layout(1, nloc, sections.size(),
                                             capacity);
  deepmd_test::DeviceNeighbors rows(input, capacity, layout);
  DeviceBuffer<double> positions(coord);
  DeviceBuffer<int> species(types);
  std::vector<int> formatted(nloc * sections.back(), -2);
  DeviceBuffer<int> result(formatted);
  deepmd::format_nbor_list_gpu(result.data(), positions.data(), species.data(),
                               rows.list, rows.scratch.data(), rows.keys.data(),
                               capacity, nloc, types.size(), 1, cutoff,
                               sections);
  deepmd::memcpy_device_to_host(result.data(), formatted);
  ASSERT_EQ(formatted.size(), expected.size());
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_EQ(formatted[i], expected[i]) << "slot " << i;
  }
}

TEST(TestFormatNlist, gpu) {
  BatchedNeighborRows rows;
  rows.add_neighbor_flags();
  for (const auto& quota : kQuotas) {
    SCOPED_TRACE(quota.sections.back());
    check_gpu(rows.list, two_cells.expected_coordinates,
              two_cells.expected_types, deepmd_test::kRowCapacity,
              two_cells.cutoff, quota.sections, quota.expected());
  }
}

TEST(FormatNlistGpu, rejects_missing_centers) {
  int centers[2] = {0, 0}, counts[2] = {};
  int* rows[2] = {};
  deepmd::InputNlist input(2, centers, counts, rows);
  for (int invalid : {-1, 0, 2}) {
    centers[1] = invalid;
    EXPECT_THROW(check_gpu(input, {0., 0., 0., 1., 0., 0.}, {0, 0},
                           deepmd_test::kRowCapacity, 2.f, {0, 1}, {-1, -1}),
                 deepmd::deepmd_exception);
  }
}

TEST(FormatNlistGpu, preserves_exact_capacity_rows) {
  // Exercise every supported radix-sort size without leaving a padding slot.
  // These exact boundaries are reachable after the caller rounds row capacity.
  for (const int max_nbor_size : deepmd::NeighborSortWorkspace::capacities) {
    SCOPED_TRACE("max_nbor_size=" + std::to_string(max_nbor_size));
    const int nloc = 1;
    const int nall = max_nbor_size + 1;
    const float rcut = 2.0f;
    const std::vector<int> sec = {0, max_nbor_size - 1, max_nbor_size};
    std::vector<double> coord(static_cast<size_t>(nall) * 3, 0.0);
    std::vector<int> type(nall, 0);
    std::vector<int> neighbors(max_nbor_size);
    std::iota(neighbors.rbegin(), neighbors.rend(), 1);
    std::vector<int> expected(max_nbor_size);
    std::iota(expected.begin(), expected.end(), 1);
    for (int ii = 0; ii < max_nbor_size; ++ii) {
      coord[static_cast<size_t>(ii + 1) * 3] = 1.0;
    }
    // The last valid slot starts a new type and must survive formatting.
    type[max_nbor_size] = 1;
    int center = 0;
    int count = max_nbor_size;
    int* row = neighbors.data();
    deepmd::InputNlist input(nloc, &center, &count, &row);
    check_gpu(input, coord, type, max_nbor_size, rcut, sec, expected);
  }
}

#endif

TEST(TestFormatNlist, close_distances) {
  const std::vector<double> coord = {0.,         0., 0., 1.00000005, 0., 0.,
                                     1.00000001, 0., 0., 1.5,        0., 0.};
  const std::vector<int> types = {0, 0, 0, -1};
  int center = 0, count = 3;
  int candidates[] = {1, 3, 2};
  int* row = candidates;
  deepmd::InputNlist input(1, &center, &count, &row);
#if DEEPMD_USE_CUDA || DEEPMD_USE_ROCM
  check_gpu(input, coord, types, deepmd_test::kRowCapacity, 2.f, {0, 1}, {2});
#endif
  // CPU single-precision coordinates round both candidates to the same value.
  int selected = -1;
  deepmd::format_nlist_cpu(&selected, input, coord.data(), types.data(), 1,
                           types.size(), 2.f, {0, 1});
  EXPECT_EQ(selected, 1);
}

#if DEEPMD_USE_CUDA || DEEPMD_USE_ROCM
TEST(FormatNlistGpu, distinguishes_full_key_from_padding) {
  constexpr int capacity = deepmd_test::kRowCapacity;
  constexpr int nall = 1 << 24;
  int center = 0, count = 1, index = nall - 1;
  int* row = &index;
  deepmd::InputNlist input(1, &center, &count, &row);
  std::vector<int> sections(129, 0);
  sections.back() = 2;
  const deepmd::NeighborSortWorkspace layout(1, 1, sections.size(), capacity);
  deepmd_test::DeviceNeighbors rows(input, capacity, layout);
  DeviceBuffer<double> positions(nall * 3);
  DeviceBuffer<int> types(nall), result(2);
  deepmd::memcpy_host_to_device(types.data(), &center, 1);
  deepmd::memcpy_host_to_device(types.data() + index, std::vector<int>{127});
  deepmd::memcpy_host_to_device(positions.data(), std::vector<double>(3, 0.));
  const std::vector<double> point = {128. - 0x1p-26, 0., 0.};
  deepmd::memcpy_host_to_device(positions.data() + index * 3, point);
  const auto format = [&] {
    deepmd::format_nbor_list_gpu(result.data(), positions.data(), types.data(),
                                 rows.list, rows.scratch.data(),
                                 rows.keys.data(), capacity, 1, nall, 128.f,
                                 sections);
  };
  format();
  EXPECT_EQ(deepmd_test::read_output(result, 2), (std::vector<int>{index, -1}));
  deepmd::memcpy_host_to_device(types.data() + index, std::vector<int>{128});
  EXPECT_THROW(format(), deepmd::deepmd_exception);
}

TEST(FormatNlistGpu, rejects_overflow_before_filtering) {
  constexpr int capacity = deepmd_test::kRowCapacity;
  int center = 0, count = capacity + 1;
  std::vector<int> neighbors(count, 1);
  neighbors.back() = 2;
  int* row = neighbors.data();
  deepmd::InputNlist input(1, &center, &count, &row);
  const deepmd::NeighborSortWorkspace layout(1, 1, 2, capacity);
  deepmd_test::DeviceNeighbors rows(input, count, layout);
  DeviceBuffer<double> positions(
      std::vector<double>{0, 0, 0, 2, 0, 0, 1, 0, 0});
  DeviceBuffer<int> types(std::vector<int>(3, 0)), result(1);
  EXPECT_THROW(
      deepmd::format_nbor_list_gpu(
          result.data(), positions.data(), types.data(), rows.list,
          rows.scratch.data(), rows.keys.data(), capacity, 1, 3, 2.f, {0, 1}),
      deepmd::deepmd_exception_nlist_capacity);
}
#endif

}  // namespace
