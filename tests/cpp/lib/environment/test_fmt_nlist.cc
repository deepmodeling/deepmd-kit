// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <numeric>
#include <string>
#include <vector>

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

TEST(FormatNlistGpu, close_distances) {
  const std::vector<double> coord = {0.,         0., 0., 1.00000005, 0., 0.,
                                     1.00000001, 0., 0., 1.5,        0., 0.};
  const std::vector<int> types = {0, 0, 0, -1};
  int center = 0, count = 3;
  int candidates[] = {1, 3, 2};
  int* row = candidates;
  deepmd::InputNlist input(1, &center, &count, &row);
  check_gpu(input, coord, types, deepmd_test::kRowCapacity, 2.f, {0, 1}, {2});
  // CPU single-precision coordinates round both candidates to the same value.
  int selected = -1;
  deepmd::format_nlist_cpu(&selected, input, coord.data(), types.data(), 1,
                           types.size(), 2.f, {0, 1});
  EXPECT_EQ(selected, 1);
}

TEST(TestEncodingDecodingNborInfo, valid_nbor_info_gpu) {
  const std::vector<int> valid_type = {0, 127};
  const std::vector<double> valid_dist = {0., 128. - 0x1p-26};
  const std::vector<int> valid_index = {0, (1 << 24) - 1};
  const std::vector<uint_64> expect_key = {0, static_cast<uint_64>(-1)};

  const int count = valid_type.size();
  DeviceBuffer<int> types(valid_type), indices(valid_index);
  DeviceBuffer<double> distances(valid_dist);
  DeviceBuffer<int> decoded_types(count), decoded_indices(count);
  DeviceBuffer<uint_64> keys(count);
  deepmd::test_encoding_decoding_nbor_info_gpu(
      keys.data(), decoded_types.data(), decoded_indices.data(), types.data(),
      distances.data(), indices.data(), count);

  std::vector<int> out_type(count), out_index(count);
  std::vector<uint_64> key(count);
  deepmd::memcpy_device_to_host(keys.data(), key);
  deepmd::memcpy_device_to_host(decoded_types.data(), out_type);
  deepmd::memcpy_device_to_host(decoded_indices.data(), out_index);
  EXPECT_EQ(key, expect_key);
  EXPECT_EQ(out_type, valid_type);
  EXPECT_EQ(out_index, valid_index);
}
#endif

}  // namespace
