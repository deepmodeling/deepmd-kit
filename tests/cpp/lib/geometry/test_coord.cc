// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <tuple>
#include <vector>

#include "coord.h"
#include "device_buffer.h"

namespace {

#if DEEPMD_USE_CUDA || DEEPMD_USE_ROCM
using deepmd_test::DeviceBuffer;

std::vector<double> box_data(const deepmd::Region<double>& region) {
  std::vector<double> values(region.boxt, region.boxt + 9);
  values.insert(values.end(), region.rec_boxt, region.rec_boxt + 9);
  return values;
}
#endif

class TestNormCoord : public ::testing::Test {
 protected:
  std::vector<double> posi = {
      1.83, 1.56, 1.18, 1.09, 1.87, 1.74,
  };
  std::vector<double> boxt = {3.27785716,  0.09190842,  0.14751448,
                              0.02331264,  3.36482777,  -0.2999871,
                              -0.47510999, -0.38123489, 3.33561809};
  // 10, 11, 12
  std::vector<double> r0 = {29.16369076, 34.91737099, 39.38270378,
                            28.42369076, 35.22737099, 39.94270378};
  // -10, 11, -12
  std::vector<double> r1 = {-24.990812680000005, 42.22883995,
                            -43.622419980000004, -25.730812680000003,
                            42.538839949999996,  -43.06241998};
  // 10, -11, 12
  std::vector<double> r2 = {28.65081268, -39.10883995, 45.98241998,
                            27.91081268, -38.79883995, 46.54241998};

  void check(const std::vector<double>& coordinates) const {
    for (size_t i = 0; i < posi.size(); ++i) {
      EXPECT_LT(std::abs(coordinates[i] - posi[i]), 1e-12);
    }
  }

  void check_cpu(std::vector<double> coordinates) const {
    deepmd::Region<double> region;
    deepmd::init_region_cpu(region, boxt.data());
    deepmd::normalize_coord_cpu(coordinates.data(), posi.size() / 3, region);
    check(coordinates);
  }

#if DEEPMD_USE_CUDA || DEEPMD_USE_ROCM
  void check_gpu(std::vector<double> coordinates) const {
    deepmd::Region<double> region;
    deepmd::init_region_cpu(region, boxt.data());
    DeviceBuffer<double> box(box_data(region));
    deepmd::Region<double> device_region(box.data(), box.data() + 9);
    DeviceBuffer<double> input(coordinates);
    deepmd::normalize_coord_gpu(input.data(), posi.size() / 3, device_region);
    deepmd::memcpy_device_to_host(input.data(), coordinates);
    check(coordinates);
  }
#endif
};

TEST_F(TestNormCoord, cpu_case0) { check_cpu(r0); }
TEST_F(TestNormCoord, cpu_case1) { check_cpu(r1); }
TEST_F(TestNormCoord, cpu_case2) { check_cpu(r2); }

#if DEEPMD_USE_CUDA || DEEPMD_USE_ROCM
TEST_F(TestNormCoord, gpu_case0) { check_gpu(r0); }
TEST_F(TestNormCoord, gpu_case1) { check_gpu(r1); }
TEST_F(TestNormCoord, gpu_case2) { check_gpu(r2); }
#endif

struct CopyCase {
  std::vector<double> coordinates;
  std::vector<int> types;
  std::vector<double> box;
  float cutoff;
  std::vector<double> expected_coordinates;
  std::vector<int> expected_types;
  std::vector<int> expected_owners;
};

const CopyCase two_cells{
    {12.83, 2.56, 2.18, 12.09, 2.87, 2.74, 0.25, 3.32, 1.68, 3.36, 3.00, 1.81,
     3.51, 2.51, 2.60, 4.27, 3.22, 1.56},
    {0, 1, 1, 0, 1, 1},
    {13., 0., 0., 0., 13., 0., 0., 0., 13.},
    6,
    {
        12.83, 2.56,  2.18,  12.09, 2.87,  2.74,  0.25,  3.32,  1.68,  3.36,
        3.00,  1.81,  3.51,  2.51,  2.60,  4.27,  3.22,  1.56,  -0.17, 2.56,
        2.18,  -0.91, 2.87,  2.74,  -0.17, 2.56,  15.18, -0.91, 2.87,  15.74,
        -0.17, 15.56, 2.18,  -0.91, 15.87, 2.74,  -0.17, 15.56, 15.18, -0.91,
        15.87, 15.74, 0.25,  3.32,  14.68, 3.36,  3.00,  14.81, 3.51,  2.51,
        15.60, 4.27,  3.22,  14.56, 0.25,  16.32, 1.68,  3.36,  16.00, 1.81,
        3.51,  15.51, 2.60,  4.27,  16.22, 1.56,  0.25,  16.32, 14.68, 3.36,
        16.00, 14.81, 3.51,  15.51, 15.60, 4.27,  16.22, 14.56, 12.83, 2.56,
        15.18, 12.09, 2.87,  15.74, 12.83, 15.56, 2.18,  12.09, 15.87, 2.74,
        12.83, 15.56, 15.18, 12.09, 15.87, 15.74, 13.25, 3.32,  1.68,  16.36,
        3.00,  1.81,  16.51, 2.51,  2.60,  17.27, 3.22,  1.56,  13.25, 3.32,
        14.68, 16.36, 3.00,  14.81, 16.51, 2.51,  15.60, 17.27, 3.22,  14.56,
        13.25, 16.32, 1.68,  16.36, 16.00, 1.81,  16.51, 15.51, 2.60,  17.27,
        16.22, 1.56,  13.25, 16.32, 14.68, 16.36, 16.00, 14.81, 16.51, 15.51,
        15.60, 17.27, 16.22, 14.56,
    },
    {
        0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0,
        1, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1,
    },
    {
        0, 1, 2, 3, 4, 5, 0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 2, 3,
        4, 5, 0, 1, 0, 1, 0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 2, 3, 4, 5, 2, 3, 4, 5,
    },
};

const CopyCase five_cells{
    {0.041, 0.072, 0.100, 4.053, 0.041, 0.068, 1.130, 0.014, 0.109, 0.018,
     1.134, 0.139, 5.120, 0.087, 0.002, 4.067, 1.141, 0.055},
    {0, 0, 1, 1, 1, 1},
    {20., 0., 0., 0., 20., 0., 0., 0., 20.},
    4,
    {
        0.041,  0.072,  0.1,    4.053,  0.041,  0.068,  1.13,   0.014,  0.109,
        0.018,  1.134,  0.139,  5.12,   0.087,  0.002,  4.067,  1.141,  0.055,
        0.018,  1.134,  20.139, 0.018,  21.134, 0.139,  0.018,  21.134, 20.139,
        0.041,  0.072,  20.1,   0.041,  20.072, 0.1,    0.041,  20.072, 20.1,
        1.13,   0.014,  20.109, 1.13,   20.014, 0.109,  1.13,   20.014, 20.109,
        4.053,  0.041,  20.068, 4.053,  20.041, 0.068,  4.053,  20.041, 20.068,
        4.067,  1.141,  20.055, 4.067,  21.141, 0.055,  4.067,  21.141, 20.055,
        5.12,   0.087,  20.002, 5.12,   20.087, 0.002,  5.12,   20.087, 20.002,
        20.018, 1.134,  0.139,  20.018, 1.134,  20.139, 20.018, 21.134, 0.139,
        20.018, 21.134, 20.139, 20.041, 0.072,  0.1,    20.041, 0.072,  20.1,
        20.041, 20.072, 0.1,    20.041, 20.072, 20.1,   21.13,  0.014,  0.109,
        21.13,  0.014,  20.109, 21.13,  20.014, 0.109,  21.13,  20.014, 20.109,
        24.053, 0.041,  0.068,  24.053, 0.041,  20.068, 24.053, 20.041, 0.068,
        24.053, 20.041, 20.068, 24.067, 1.141,  0.055,  24.067, 1.141,  20.055,
        24.067, 21.141, 0.055,  24.067, 21.141, 20.055, 25.12,  0.087,  0.002,
        25.12,  0.087,  20.002, 25.12,  20.087, 0.002,  25.12,  20.087, 20.002,
    },
    {
        0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
    },
    {
        0, 1, 2, 3, 4, 5, 3, 3, 3, 0, 0, 0, 2, 2, 2, 1, 1, 1, 5, 5, 5, 4, 4, 4,
        3, 3, 3, 3, 0, 0, 0, 0, 2, 2, 2, 2, 1, 1, 1, 1, 5, 5, 5, 5, 4, 4, 4, 4,
    },
};

using Atom = std::tuple<std::array<double, 3>, int, int>;

std::vector<Atom> ordered_atoms(const std::vector<double>& coordinates,
                                const std::vector<int>& types,
                                const std::vector<int>& owners,
                                int nloc,
                                int nall) {
  std::vector<Atom> atoms(nall);
  for (int i = 0; i < nall; ++i) {
    std::copy_n(coordinates.data() + 3 * i, 3, std::get<0>(atoms[i]).begin());
    std::get<1>(atoms[i]) = types[i];
    std::get<2>(atoms[i]) = owners[i];
  }
  // Local atoms keep their input order. Periodic images can be emitted in
  // any order, but their coordinates, types and owners must stay together.
  std::sort(atoms.begin() + nloc, atoms.end());
  return atoms;
}

void check_atoms(const CopyCase& input,
                 const std::vector<double>& coordinates,
                 const std::vector<int>& types,
                 const std::vector<int>& owners) {
  const int nloc = input.types.size();
  const int nall = input.expected_types.size();
  ASSERT_EQ(input.expected_coordinates.size(), 3 * nall);
  ASSERT_EQ(input.expected_owners.size(), nall);
  const auto expected =
      ordered_atoms(input.expected_coordinates, input.expected_types,
                    input.expected_owners, nloc, nall);
  const auto atoms = ordered_atoms(coordinates, types, owners, nloc, nall);
  for (int i = 0; i < nall; ++i) {
    SCOPED_TRACE(i);
    for (int d = 0; d < 3; ++d) {
      EXPECT_LT(
          std::abs(std::get<0>(atoms[i])[d] - std::get<0>(expected[i])[d]),
          1e-12);
    }
    EXPECT_EQ(std::get<1>(atoms[i]), std::get<1>(expected[i]));
    EXPECT_EQ(std::get<2>(atoms[i]), std::get<2>(expected[i]));
  }
}

void check_copy_cpu(const CopyCase& input, int capacity) {
  deepmd::Region<double> region;
  deepmd::init_region_cpu(region, input.box.data());
  std::vector<double> coordinates(3 * capacity);
  std::vector<int> types(capacity), owners(capacity);
  int nall = -1;
  const int result = deepmd::copy_coord_cpu(
      coordinates.data(), types.data(), owners.data(), &nall,
      input.coordinates.data(), input.types.data(), input.types.size(),
      capacity, input.cutoff, region);
  ASSERT_EQ(nall, input.expected_types.size());
  ASSERT_EQ(result, nall > capacity ? 1 : 0);
  if (result == 0) {
    check_atoms(input, coordinates, types, owners);
  }
}

TEST(TestCopyCoord, cpu) { check_copy_cpu(two_cells, 1000); }
TEST(TestCopyCoord, cpu_lessmem) { check_copy_cpu(two_cells, 40); }
TEST(TestCopyCoordMoreCell, cpu) { check_copy_cpu(five_cells, 1000); }
TEST(TestCopyCoordMoreCell, cpu_lessmem) { check_copy_cpu(five_cells, 40); }

#if DEEPMD_USE_CUDA || DEEPMD_USE_ROCM
void check_copy_gpu(const CopyCase& input, int capacity) {
  deepmd::Region<double> region;
  deepmd::init_region_cpu(region, input.box.data());
  std::vector<int> cells(23);
  deepmd::compute_cell_info(cells.data(), input.cutoff, region);
  const int local_cells = cells[21];
  const int total_cells = cells[22];
  const int nloc = input.types.size();

  DeviceBuffer<double> box(box_data(region));
  deepmd::Region<double> device_region(box.data(), box.data() + 9);
  DeviceBuffer<int> cell_info(cells);
  DeviceBuffer<double> in_coord(input.coordinates), out_coord(3 * capacity);
  DeviceBuffer<int> in_type(input.types), out_type(capacity), mapping(capacity);
  DeviceBuffer<int> workspace(4 * nloc + 2 * local_cells + 7 * total_cells + 2);
  int nall = -1;
  const int result = deepmd::copy_coord_gpu(
      out_coord.data(), out_type.data(), mapping.data(), &nall,
      workspace.data(), in_coord.data(), in_type.data(), nloc, capacity,
      local_cells, total_cells, cell_info.data(), device_region);
  ASSERT_EQ(nall, input.expected_types.size());
  ASSERT_EQ(result, nall > capacity ? 1 : 0);
  if (result == 0) {
    // Only a successful call writes output, and only for the reported atoms.
    std::vector<double> coordinates(3 * nall);
    std::vector<int> types(nall), owners(nall);
    deepmd::memcpy_device_to_host(out_coord.data(), coordinates);
    deepmd::memcpy_device_to_host(out_type.data(), types);
    deepmd::memcpy_device_to_host(mapping.data(), owners);
    check_atoms(input, coordinates, types, owners);
  }
}

TEST(TestCopyCoord, gpu) { check_copy_gpu(two_cells, 1000); }
TEST(TestCopyCoord, gpu_lessmem) { check_copy_gpu(two_cells, 40); }
TEST(TestCopyCoordMoreCell, gpu) { check_copy_gpu(five_cells, 1000); }
TEST(TestCopyCoordMoreCell, gpu_lessmem) { check_copy_gpu(five_cells, 40); }
#endif

}  // namespace
