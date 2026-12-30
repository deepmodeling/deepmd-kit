// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <algorithm>
#include <string>
#include <vector>

#include "device_buffer.h"
#include "errors.h"
#include "fmt_nlist.h"
#include "neighbor_list.h"

namespace {

using Rows = std::vector<std::vector<int>>;

#if DEEPMD_USE_CUDA || DEEPMD_USE_ROCM
using deepmd_test::DeviceBuffer;

void check_gpu(const std::vector<double>& coordinates,
               int nloc,
               int nall,
               float cutoff,
               int capacity,
               const Rows& expected,
               int expected_max) {
  const int nrows = expected.size();
  const int nframes = nrows / nloc;
  DeviceBuffer<double> positions(coordinates);
  DeviceBuffer<int> workspace(2 * nrows * capacity);
  DeviceBuffer<int> neighbors(nrows * capacity), centers(nrows), counts(nrows);
  std::vector<int*> row_ptr(nrows);
  for (int row = 0; row < nrows; ++row) {
    row_ptr[row] = neighbors.data() + row * capacity;
  }
  DeviceBuffer<int*> rows(row_ptr);
  deepmd::InputNlist list(nrows, centers.data(), counts.data(), rows.data());

  int max_size = -1;
  const int result = deepmd::build_nlist_gpu(list, &max_size, workspace.data(),
                                             positions.data(), nloc, nall,
                                             capacity, cutoff, nframes);
  // The GPU scan needs one candidate slot per atom, including images.
  ASSERT_EQ(result, capacity < nall ? 1 : 0);
  if (result != 0) {
    return;
  }
  ASSERT_EQ(list.inum, nrows);
  EXPECT_EQ(max_size, expected_max);
  std::vector<int> ilist(nrows), numneigh(nrows);
  deepmd::memcpy_device_to_host(centers.data(), ilist);
  deepmd::memcpy_device_to_host(counts.data(), numneigh);
  for (int row = 0; row < nrows; ++row) {
    SCOPED_TRACE(row);
    EXPECT_EQ(ilist[row], row % nloc);
    ASSERT_EQ(numneigh[row], expected[row].size());
    // The tail of each row is scratch capacity, even in a nonempty frame.
    std::vector<int> actual(numneigh[row]);
    deepmd::memcpy_device_to_host(row_ptr[row], actual);
    std::sort(actual.begin(), actual.end());
    EXPECT_EQ(actual, expected[row]);
  }
}
#endif

class TestNeighborList : public ::testing::Test {
 protected:
  std::vector<double> coordinates;
  int nloc, nall;
  const float cutoff = 6;
  Rows expected = {{1, 32, 33, 34, 35}, {0, 32, 33, 34, 35}, {3, 4, 5, 6, 7},
                   {2, 4, 5, 6, 7},     {2, 3, 5, 6, 7},     {2, 3, 4, 6, 7}};

  void SetUp() override {
    const std::vector<double> positions = {
        12.83, 2.56, 2.18, 12.09, 2.87, 2.74, 0.25, 3.32, 1.68,
        3.36,  3.00, 1.81, 3.51,  2.51, 2.60, 4.27, 3.22, 1.56};
    const std::vector<int> types = {0, 1, 1, 0, 1, 1};
    double box[] = {13., 0., 0., 0., 13., 0., 0., 0., 13.};
    SimulationRegion<double> region;
    region.reinitBox(box);
    std::vector<int> copied_types, mapping, cells, ghost_cells;
    copy_coord(coordinates, copied_types, mapping, cells, ghost_cells,
               positions, types, cutoff, region);
    nloc = types.size();
    nall = coordinates.size() / 3;
    ASSERT_EQ(expected.size(), nloc);
    ASSERT_EQ(nall, 48);
  }

  void add_sparse_frame() {
    // The second frame has just one pair. Reusing the first frame's
    // coordinates or counts would populate its isolated centers.
    const auto offset = coordinates.size();
    for (int i = 0; i < nall; ++i) {
      coordinates.insert(coordinates.end(), {10.0 * i, 0., 0.});
    }
    coordinates[offset + 3] = 1.;
    expected.push_back({1});
    expected.push_back({0});
    expected.resize(2 * nloc);
  }

  void check_cpu(int capacity) const {
    const int nrows = expected.size();
    const int nframes = nrows / nloc;
    std::vector<int> centers(nrows), counts(nrows);
    Rows neighbors(nrows, std::vector<int>(capacity));
    std::vector<int*> rows(nrows);
    for (int row = 0; row < nrows; ++row) {
      rows[row] = neighbors[row].data();
    }
    deepmd::InputNlist list(nrows, centers.data(), counts.data(), rows.data());
    int max_size = -1;
    const int result =
        deepmd::build_nlist_cpu(list, &max_size, coordinates.data(), nloc, nall,
                                capacity, cutoff, nframes);
    ASSERT_EQ(list.inum, nrows);
    EXPECT_EQ(max_size, 5);
    ASSERT_EQ(result, capacity < 5 ? 1 : 0);
    if (result != 0) {
      return;
    }
    for (int row = 0; row < nrows; ++row) {
      SCOPED_TRACE(row);
      EXPECT_EQ(centers[row], row % nloc);
      ASSERT_EQ(counts[row], expected[row].size());
      neighbors[row].resize(counts[row]);
      std::sort(neighbors[row].begin(), neighbors[row].end());
      EXPECT_EQ(neighbors[row], expected[row]);
    }
  }
};

TEST_F(TestNeighborList, cpu) { check_cpu(10); }
TEST_F(TestNeighborList, cpu_lessmem) { check_cpu(2); }
TEST_F(TestNeighborList, cpu_multiple_frames) {
  add_sparse_frame();
  check_cpu(10);
}

#if DEEPMD_USE_CUDA || DEEPMD_USE_ROCM
TEST(TestNeighborListGpuConversion, rejects_row_larger_than_capacity) {
  std::vector<int> ilist = {0};
  std::vector<int> numneigh = {GPU_MAX_NBOR_SIZE + 1};
  std::vector<int> neighbors(numneigh[0], 0);
  std::vector<int*> firstneigh = {neighbors.data()};
  deepmd::InputNlist cpu_nlist(1, ilist.data(), numneigh.data(),
                               firstneigh.data());
  deepmd::InputNlist gpu_nlist;
  int* gpu_memory = nullptr;

  // Capacity validation must precede any allocation or device copy.
  try {
    deepmd::convert_nlist_gpu_device(gpu_nlist, cpu_nlist, gpu_memory,
                                     GPU_MAX_NBOR_SIZE);
    FAIL() << "Expected an oversized neighbor-list row to be rejected";
  } catch (const deepmd::deepmd_exception_nlist_capacity& error) {
    const std::string message = error.what();
    EXPECT_NE(message.find("4097 neighbors"), std::string::npos);
    EXPECT_NE(message.find("capacity 4096"), std::string::npos);
  }

  EXPECT_EQ(gpu_nlist.inum, 0);
  EXPECT_EQ(gpu_nlist.ilist, nullptr);
  EXPECT_EQ(gpu_nlist.numneigh, nullptr);
  EXPECT_EQ(gpu_nlist.firstneigh, nullptr);
}

TEST_F(TestNeighborList, gpu) {
  check_gpu(coordinates, nloc, nall, cutoff, nall, expected, 5);
}

TEST_F(TestNeighborList, gpu_lessmem) {
  check_gpu(coordinates, nloc, nall, cutoff, nall - 1, expected, 5);
}

TEST_F(TestNeighborList, gpu_multiple_frames) {
  add_sparse_frame();
  check_gpu(coordinates, nloc, nall, cutoff, nall, expected, 5);
}

TEST(TestNeighborListStandalone, gpu_tail_segment_prefix_scan) {
  const int nloc = 2;
  const int nall = TPB + 68;
  std::vector<double> coordinates(nall * 3);
  for (int i = 0; i < nall; ++i) {
    coordinates[3 * i] = i * 10.0;
  }
  check_gpu(coordinates, nloc, nall, 1.0, nall, Rows(nloc), 0);
}
#endif

}  // namespace
