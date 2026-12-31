// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <tuple>
#include <vector>

#include "components.h"
#include "coord.h"
#include "device_box.h"
#include "device_buffer.h"
#include "errors.h"
#include "periodic_images.h"

namespace {

using deepmd_test::CopyCase;
using deepmd_test::two_cells;

#if DEEPMD_USE_CUDA || DEEPMD_USE_ROCM
using deepmd_test::box_data;
using deepmd_test::DeviceBuffer;
#endif

template <typename Normalize>
void check_translations(Normalize normalize) {
  const std::vector<double> positions = {1.83, 1.56, 1.18, 1.09, 1.87, 1.74};
  const std::vector<double> box = {3.27785716,  0.09190842,  0.14751448,
                                   0.02331264,  3.36482777,  -0.2999871,
                                   -0.47510999, -0.38123489, 3.33561809};
  deepmd::Region<double> region;
  deepmd::init_region_cpu(region, box.data());
  const std::array<int, 3> shifts[] = {
      {10, 11, 12}, {-10, 11, -12}, {10, -11, 12}};
  for (const auto& shift : shifts) {
    SCOPED_TRACE(::testing::PrintToString(shift));
    auto translated = positions;
    for (size_t i = 0; i < translated.size(); ++i) {
      for (int d = 0; d < 3; ++d) {
        translated[i] += shift[d] * box[3 * d + i % 3];
      }
    }
    normalize(translated, region);
    deepmd_test::expect_components(translated, positions, 1e-12, 3);
  }
}

TEST(TestNormCoord, cpu) {
  check_translations([](auto& coordinates, const auto& region) {
    deepmd::normalize_coord_cpu(coordinates.data(), coordinates.size() / 3,
                                region);
  });
}

#if DEEPMD_USE_CUDA || DEEPMD_USE_ROCM
TEST(TestNormCoord, gpu) {
  deepmd::Region<double> empty(nullptr, nullptr);
  deepmd::normalize_coord_gpu<double>(nullptr, 0, empty);
  check_translations([](auto& coordinates, const auto& region) {
    DeviceBuffer<double> box(box_data(region)), input(coordinates);
    deepmd::Region<double> device_region(box.data(), box.data() + 9);
    deepmd::normalize_coord_gpu(input.data(), coordinates.size() / 3,
                                device_region);
    deepmd::memcpy_device_to_host(input.data(), coordinates);
  });
}
#endif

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

void check_copy_cpu(const CopyCase& input, int capacity, int expected_status) {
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
  ASSERT_EQ(result, expected_status);
  if (result == 0) {
    check_atoms(input, coordinates, types, owners);
  }
}

TEST(TestCopyCoord, rejects_image_index_overflow) {
  const double box[] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  deepmd::Region<double> region;
  deepmd::init_region_cpu(region, box);
  constexpr int n = 1200;
  const std::vector<double> coord(3 * n);
  const std::vector<int> types(n);
  int count;
  EXPECT_THROW(deepmd::copy_coord_cpu<double>(nullptr, nullptr, nullptr, &count,
                                              coord.data(), types.data(), n, 0,
                                              60.f, region),
               deepmd::deepmd_exception_nlist_capacity);
}

TEST(TestCopyCoord, cpu_capacity_boundary) {
  for (const auto* input : {&two_cells, &five_cells}) {
    SCOPED_TRACE(input->cutoff);
    const int count = input->expected_types.size();
    check_copy_cpu(*input, 0, 1);
    check_copy_cpu(*input, count, 0);
    check_copy_cpu(*input, count - 1, 1);
  }
}

#if DEEPMD_USE_CUDA || DEEPMD_USE_ROCM
void check_copy_gpu(const CopyCase& input, int capacity, int expected_status) {
  deepmd::Region<double> region;
  deepmd::init_region_cpu(region, input.box.data());
  std::vector<int> cells(deepmd::CellInfo::size);
  deepmd::compute_cell_info(cells.data(), input.cutoff, region);
  const int local_cells = cells[deepmd::CellInfo::local_count];
  const int total_cells = cells[deepmd::CellInfo::total_count];
  const int nloc = input.types.size();

  DeviceBuffer<double> box(box_data(region));
  deepmd::Region<double> device_region(box.data(), box.data() + 9);
  DeviceBuffer<int> cell_info(cells);
  DeviceBuffer<double> in_coord(input.coordinates), out_coord(3 * capacity);
  DeviceBuffer<int> in_type(input.types), out_type(capacity), mapping(capacity);
  const deepmd::CoordWorkspace layout(nloc, local_cells, total_cells);
  DeviceBuffer<int> workspace(layout.int_count);
  int nall = -1;
  const int result = deepmd::copy_coord_gpu(
      out_coord.data(), out_type.data(), mapping.data(), &nall,
      workspace.data(), in_coord.data(), in_type.data(), nloc, capacity,
      local_cells, total_cells, cell_info.data(), device_region);
  ASSERT_EQ(nall, input.expected_types.size());
  ASSERT_EQ(result, expected_status);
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

TEST(TestCopyCoord, gpu_capacity_boundary) {
  for (const auto* input : {&two_cells, &five_cells}) {
    SCOPED_TRACE(input->cutoff);
    const int count = input->expected_types.size();
    check_copy_gpu(*input, count, 0);
    check_copy_gpu(*input, count - 1, 1);
  }
}
#endif

}  // namespace
