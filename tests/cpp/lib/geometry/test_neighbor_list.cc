// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <string>
#include <vector>

#include "SimulationRegion.h"
#include "device_buffer.h"
#include "errors.h"
#include "fmt_nlist.h"
#include "neighbor_list.h"
#include "periodic_images.h"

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
               int expected_max,
               const std::vector<int>& types = {}) {
  const int nrows = expected.size();
  const int nframes = nrows / nloc;
  DeviceBuffer<double> positions(coordinates);
  DeviceBuffer<int> species(types);
  DeviceBuffer<int> workspace(1);
  DeviceBuffer<int> neighbors(nrows * capacity), centers(nrows), counts(nrows);
  std::vector<int*> row_ptr(nrows);
  for (int row = 0; row < nrows; ++row) {
    row_ptr[row] = neighbors.data() + row * capacity;
  }
  DeviceBuffer<int*> rows(row_ptr);
  deepmd::InputNlist list(nrows, centers.data(), counts.data(), rows.data());

  int max_size = -1;
  const int result = deepmd::build_nlist_gpu(
      list, &max_size, workspace.data(), positions.data(), nloc, nall, capacity,
      cutoff, nframes, types.empty() ? nullptr : species.data());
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
    EXPECT_EQ(actual, expected[row]);
  }
}
#endif

class TestNeighborList : public ::testing::Test {
 protected:
  const int nloc = deepmd_test::two_cells.types.size();
  const int nall = deepmd_test::two_cells.expected_types.size();
  const float cutoff = deepmd_test::two_cells.cutoff;
  std::vector<double> coordinates = deepmd_test::two_cells.expected_coordinates;
  Rows expected = deepmd_test::image_neighbors;
  std::vector<int> types;

  void add_sparse_frame() {
    // The second frame has two close pairs. Only the first is active.
    const auto offset = coordinates.size();
    for (int i = 0; i < nall; ++i) {
      coordinates.insert(coordinates.end(), {10.0 * i, 0., 0.});
    }
    coordinates[offset + 3] = 1.;
    coordinates[offset + 9] = 21.;
    types.assign(2 * nall, 0);
    types[nall + 2] = -1;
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
    const int result = deepmd::build_nlist_cpu(
        list, &max_size, coordinates.data(), nloc, nall, capacity, cutoff,
        nframes, types.empty() ? nullptr : types.data());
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

TEST(TestNeighborListStandalone, cutoff_squared_in_coordinate_precision) {
  constexpr float cutoff = 1.1f;
  const double inside = std::nextafter(double(cutoff), 0.);
  const std::vector<double> coord{0., 0., 0., inside, 0., 0., -cutoff, 0., 0.};
  int center = 0, count, selected, capacity = 1;
  int* row = &selected;
  deepmd::InputNlist list(1, &center, &count, &row);
  ASSERT_EQ(deepmd::build_nlist_cpu(list, &capacity, coord.data(), 1, 3,
                                    capacity, cutoff, 1),
            0);
  ASSERT_EQ(count, 1);
  EXPECT_EQ(selected, 1);
#if DEEPMD_USE_CUDA || DEEPMD_USE_ROCM
  check_gpu(coord, 1, 3, cutoff, 3, {{1}}, 1);
#endif
}

TEST(TestNeighborListStandalone, cpu_empty_axes) {
  deepmd::InputNlist list(1, nullptr, nullptr, nullptr);
  int max_size = -1;
  EXPECT_EQ(deepmd::build_nlist_cpu<double>(list, &max_size, nullptr, 0, 0, 0,
                                            1.0f, 1),
            0);
  EXPECT_EQ(list.inum, 0);
  EXPECT_EQ(max_size, 0);

  max_size = -1;
  EXPECT_EQ(deepmd::build_nlist_cpu<double>(list, &max_size, nullptr, 2, 2, 2,
                                            1.0f, 0),
            0);
  EXPECT_EQ(list.inum, 0);
  EXPECT_EQ(max_size, 0);

  const double coord[] = {0., 0., 0.};
  for (int nall : {0, 1}) {
    std::vector<int> centers(2, -1), counts(2, -1);
    deepmd::InputNlist rows(0, centers.data(), counts.data(), nullptr);
    max_size = -1;
    EXPECT_EQ(deepmd::build_nlist_cpu(rows, &max_size, nall ? coord : nullptr,
                                      2, nall, 0, 1.0f),
              0);
    EXPECT_EQ(rows.inum, 2);
    EXPECT_EQ(max_size, 0);
    EXPECT_EQ(centers, std::vector<int>({0, 1}));
    EXPECT_EQ(counts, std::vector<int>({0, 0}));
  }
}

void sort_rows(Rows& rows) {
  for (auto& row : rows) {
    std::sort(row.begin(), row.end());
  }
}

void reference_open_shells(Rows& inner,
                           Rows& outer,
                           const std::vector<double>& coord,
                           int nloc,
                           double rc0,
                           double rc1) {
  const int nall = coord.size() / 3;
  const double rc02 = rc0 > 0 ? rc0 * rc0 : 0.0;
  const double rc12 = rc1 * rc1;
  inner.assign(nloc, {});
  outer.assign(nloc, {});
  for (int i = 0; i < nloc; ++i) {
    for (int j = 0; j < nall; ++j) {
      if (j == i) {
        continue;
      }
      double r2 = 0.0;
      for (int d = 0; d < 3; ++d) {
        const double diff = coord[3 * i + d] - coord[3 * j + d];
        r2 += diff * diff;
      }
      if (r2 < rc02) {
        inner[i].push_back(j);
      } else if (r2 < rc12) {
        outer[i].push_back(j);
      }
    }
  }
}

TEST(TestNeighborListGrid, extended_grid_nonzero_local_and_extended_origins) {
  // Verify absolute cell indexing, extended-origin flattening, and search
  // radius computation from global_grid rather than nat_end.
  double box[] = {8., 0., 0., 0., 8., 0., 0., 0., 8.};
  SimulationRegion<double> region;
  region.reinitBox(box);
  const std::vector<int> global_grid = {8, 8, 8};
  const std::vector<int> nat_stt = {3, 2, 1};
  const std::vector<int> nat_end = {5, 4, 3};
  // Distinct extended origins: positive, zero, and negative across axes.
  const std::vector<int> ext_stt = {1, 0, -1};
  const std::vector<int> ext_end = {7, 6, 5};
  // With global_grid = 8 (cell width 1.0), rc1 = 1.3 requires radius 2.
  // Using nat_end instead of global_grid would compute radius 1 and miss
  // atoms two cells away in cell 1 on axis 0 and cell -1 on axis 2.
  const double rc0 = 0.5;
  const double rc1 = 1.3;
  const int nloc = 3;
  const std::vector<double> coord = {
      3.1,  2.1, 1.1,   // local in (3, 2, 1), at nat_stt boundary
      3.4,  2.1, 1.1,   // local in (3, 2, 1), within rc0 of atom 0
      4.85, 3.9, 2.9,   // local in (4, 3, 2), at nat_end - 1 boundary
      1.9,  2.1, 1.1,   // image in (1, 2, 1), 2 cells below atom 0 on x
      3.1,  2.1, -0.1,  // image in (3, 2, -1), 2 cells below atom 0 on z
      6.05, 3.9, 2.9,   // image in (6, 3, 2), 2 cells above atom 2 on x
      3.9,  2.1, 1.1,   // image in (3, 2, 1), within rc1 of atoms 0 and 1
  };

  Rows inner, outer, expected_inner, expected_outer;
  build_nlist(inner, outer, coord, nloc, rc0, rc1, nat_stt, nat_end, ext_stt,
              ext_end, region, global_grid);
  reference_open_shells(expected_inner, expected_outer, coord, nloc, rc0, rc1);
  sort_rows(inner);
  sort_rows(outer);
  EXPECT_EQ(inner, expected_inner);
  EXPECT_EQ(outer, expected_outer);

  // Zero-origin full-grid control matching the original subdomain boundary.
  double box4[] = {4., 0., 0., 0., 4., 0., 0., 0., 4.};
  region.reinitBox(box4);
  const std::vector<int> grid4 = {4, 4, 4};
  const std::vector<double> pair = {2.8, 1.5, 1.5, 3.2, 1.5, 1.5};
  for (bool nonzero : {false, true}) {
    SCOPED_TRACE(nonzero);
    const std::vector<int> lo = {nonzero ? 1 : 0, 0, 0};
    const std::vector<int> hi = {3, 4, 4};
    const std::vector<int> elo = {nonzero ? 0 : -1, -1, -1};
    const std::vector<int> ehi = {4, 5, 5};
    build_nlist(inner, outer, pair, 1, -1.0, 0.6, lo, hi, elo, ehi, region,
                grid4);
    EXPECT_TRUE(inner[0].empty());
    EXPECT_EQ(outer[0], std::vector<int>({1}));
  }
}

TEST(TestNeighborListGrid, projected_cell_boundaries) {
  SimulationRegion<double> region;
  const double box[] = {5., 0., 0., 0., 5., 0., 0., 0., 5.};
  region.reinitBox(box);
  const std::vector<int> grid{5, 4, 4};
  const std::vector<double> pair{1.9999999999999998, .2, .2,
                                 2.9999999999999996, .2, .2};
  Rows inner, outer;
  const Rows expected{{1}, {0}};
  // Fractional binning rounds the second atom up into cell three.
  build_nlist(inner, outer, pair, -1., 1., grid, region);
  EXPECT_EQ(outer, expected);
  build_nlist(inner, outer, pair, {0}, {1}, -1., 1., grid, region);
  EXPECT_EQ(outer, (Rows{{1}, {}}));
  // The explicit grid has only one layer of image cells.
  build_nlist(inner, outer, pair, 2, -1., 1., {0, 0, 0}, grid, {-1, -1, -1},
              {6, 5, 5}, region, grid);
  EXPECT_EQ(outer, expected);

  // Cancellation in the skew projection can exceed a grid-size-only bound.
  const double skew[] = {
      174.53553390593282, 167.46446609406718, 0., 171., 171., 0., 0., 0., 5.1};
  region.reinitBox(skew);
  const std::vector<double> coord{233.97421356237317, 231.1457864376269,  2.,
                                  234.68132034355969, 230.43867965644034, 2.};
  const double cutoff = std::nextafter(1., 2.);
  std::vector<double> positions;
  std::vector<int> types, owners, cells, ghosts;
  copy_coord(positions, types, owners, cells, ghosts, coord, {0, 0}, cutoff,
             region);
  std::vector<int> start(3), stop(3);
  for (int d = 0; d < 3; ++d) {
    start[d] = -ghosts[d];
    stop[d] = cells[d] + ghosts[d];
  }
  build_nlist(inner, outer, positions, 2, -1., cutoff, {0, 0, 0}, cells, start,
              stop, region, cells);
  EXPECT_EQ(outer, expected);
}

TEST(TestNeighborListGrid, periodic_grid_matches_minimum_image) {
  double box[] = {6.0, 0.4, 0.0, 0.0, 6.2, 0.3, 0.2, 0.0, 6.5};
  SimulationRegion<double> region;
  region.reinitBox(box);
  const std::vector<int> grid = {4, 4, 4};
  const double rc0 = 0.8;
  const double rc1 = 1.4;
  // Pairs straddle the periodic faces in both positive and negative directions.
  const std::vector<double> coord = {
      0.2, 0.3, 0.2, 5.9, 0.7, 0.2, 0.4, 5.4, 0.3, 3.0, 3.1, 3.2, 3.5, 3.1, 3.2,
  };

  Rows grid_inner, grid_outer, ref_inner, ref_outer;
  build_nlist(grid_inner, grid_outer, coord, rc0, rc1, grid, region);
  build_nlist(ref_inner, ref_outer, coord, rc0, rc1, &region);
  sort_rows(grid_inner);
  sort_rows(grid_outer);
  sort_rows(ref_inner);
  sort_rows(ref_outer);
  EXPECT_EQ(grid_inner, ref_inner);
  EXPECT_EQ(grid_outer, ref_outer);

  const std::vector<int> sel0 = {0, 3};
  const std::vector<int> sel1 = {1, 2, 4};
  Rows sel_inner, sel_outer;
  build_nlist(sel_inner, sel_outer, coord, sel0, sel1, rc0, rc1, grid, region);
  sort_rows(sel_inner);
  sort_rows(sel_outer);
  EXPECT_EQ(sel_inner[0], std::vector<int>({1}));
  EXPECT_EQ(sel_outer[0], std::vector<int>({2}));
  EXPECT_EQ(sel_inner[3], std::vector<int>({4}));
  EXPECT_TRUE(sel_outer[3].empty());
  EXPECT_TRUE(sel_inner[1].empty() && sel_outer[1].empty());
}

struct PeriodicOwnerReference {
  Rows inner;
  Rows outer;
  bool ambiguous = false;
};

PeriodicOwnerReference reference_periodic_shells(
    const std::vector<double>& coord,
    const std::vector<int>& sel0,
    const std::vector<int>& sel1,
    double rc0,
    double rc1,
    const SimulationRegion<double>& region) {
  const int nloc = static_cast<int>(coord.size() / 3);
  PeriodicOwnerReference result;
  result.inner.resize(nloc);
  result.outer.resize(nloc);
  const double rc02 = rc0 > 0. ? rc0 * rc0 : 0.;
  const double rc12 = rc1 > 0. ? rc1 * rc1 : 0.;
  double height[3];
  region.toFaceDistance(height);
  const double* box = region.getBoxTensor();

  std::vector<std::array<int, 3>> winding(nloc);
  for (int i = 0; i < nloc; ++i) {
    double fractional[3];
    region.phys2Inter(fractional, coord.data() + std::size_t(i) * 3);
    for (int d = 0; d < 3; ++d) {
      winding[i][d] = static_cast<int>(std::floor(fractional[d]));
    }
  }
  int bound[3];
  for (int d = 0; d < 3; ++d) {
    bound[d] = static_cast<int>(std::ceil(rc1 / height[d])) + 2;
  }

  for (int i : sel0) {
    std::map<int, int> hits;
    for (int j : sel1) {
      for (int s0 = -bound[0]; s0 <= bound[0]; ++s0) {
        for (int s1 = -bound[1]; s1 <= bound[1]; ++s1) {
          for (int s2 = -bound[2]; s2 <= bound[2]; ++s2) {
            if (i == j && s0 == 0 && s1 == 0 && s2 == 0) {
              continue;
            }
            const int shift[3] = {s0 + winding[j][0] - winding[i][0],
                                  s1 + winding[j][1] - winding[i][1],
                                  s2 + winding[j][2] - winding[i][2]};
            double diff[3];
            for (int d = 0; d < 3; ++d) {
              diff[d] = coord[std::size_t(i) * 3 + d] -
                        coord[std::size_t(j) * 3 + d] + shift[0] * box[d] +
                        shift[1] * box[3 + d] + shift[2] * box[6 + d];
            }
            const double r2 = deepmd::dot3(diff, diff);
            if (r2 < rc12) {
              if (i == j || ++hits[j] > 1) {
                result.ambiguous = true;
              }
              (r2 < rc02 ? result.inner[i] : result.outer[i]).push_back(j);
            }
          }
        }
      }
    }
    std::sort(result.inner[i].begin(), result.inner[i].end());
    std::sort(result.outer[i].begin(), result.outer[i].end());
  }
  return result;
}

TEST(TestNeighborListGrid, periodic_grid_owner_uniqueness_and_boundaries) {
  struct PeriodicCase {
    const char* name;
    std::array<double, 9> box;
    std::vector<double> coord;
    double rc0;
    double rc1;
    std::vector<int> grid;
    bool expected_ambiguous;
  };

  auto cubic_lattice = [](int n) {
    std::vector<double> pos;
    pos.reserve(std::size_t(n * n * n) * 3);
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j) {
        for (int k = 0; k < n; ++k) {
          pos.insert(pos.end(), {0.5 + i * 3.5, 0.5 + j * 3.5, 0.5 + k * 3.5});
        }
      }
    }
    return pos;
  };

  const std::vector<PeriodicCase> cases = {
      {"cubic-1",
       {3.5, 0., 0., 0., 3.5, 0., 0., 0., 3.5},
       cubic_lattice(1),
       -1.,
       4.,
       {1, 1, 1},
       true},
      {"cubic-2",
       {7., 0., 0., 0., 7., 0., 0., 0., 7.},
       cubic_lattice(2),
       -1.,
       4.,
       {2, 2, 2},
       true},
      {"cubic-3",
       {10.5, 0., 0., 0., 10.5, 0., 0., 0., 10.5},
       cubic_lattice(3),
       -1.,
       4.,
       {3, 3, 3},
       false},
      {"far",
       {1., 0., 0., 0., 1., 0., 0., 0., 1.},
       {0.2, 0.3, 0.4},
       -1.,
       4.,
       {1, 1, 1},
       true},
      {"isolated",
       {5., 0., 0., 0., 5., 0., 0., 0., 5.},
       {1., 1., 1.},
       -1.,
       4.,
       {1, 1, 1},
       false},
      // Perpendicular height 0.9 < rc1 = 1.0, yet shortest lattice vector > 1
      // and the pair has a single unique periodic image within rc1.
      {"skew-unique",
       {3., 0., 0., 2.5, 0.9, 0., 0., 0., 10.},
       {0., 0., 0., 2.4, 0.8, 0.},
       -1.,
       1.,
       {1, 1, 1},
       false},
      // Left-handed orientation of the same skew cell.
      {"skew-unique-lh",
       {2.5, 0.9, 0., 3., 0., 0., 0., 0., 10.},
       {0., 0., 0., 2.4, 0.8, 0.},
       -1.,
       1.,
       {1, 1, 1},
       false},
      // Basis vectors exceed rc1, but a1 - a0 has length sqrt(0.5) < rc1.
      {"skew-ambig-self",
       {3., 0., 0., 2.5, 0.5, 0., 0., 0., 10.},
       {0.5, 0.2, 1.},
       -1.,
       1.,
       {1, 1, 1},
       true},
      {"tie-out",
       {4., 0., 0., 0., 10., 0., 0., 0., 10.},
       {0., 1., 1., 2., 1., 1.},
       -1.,
       2.,
       {2, 2, 2},
       false},
      {"tie-in",
       {4., 0., 0., 0., 10., 0., 0., 0., 10.},
       {0., 1., 1., 2., 1., 1.},
       -1.,
       std::nextafter(2., 3.),
       {2, 2, 2},
       true},
      // One image lies in inner (< 1.5) and another in outer [1.5, 3.0).
      {"split-lists",
       {4., 0., 0., 0., 10., 0., 0., 0., 10.},
       {0., 1., 1., 1.2, 1., 1.},
       1.5,
       3.,
       {2, 2, 2},
       true},
      {"equal-radii-unique",
       {5., 0., 0., 0., 10., 0., 0., 0., 10.},
       {0., 1., 1., 1.2, 1., 1.},
       2.,
       2.,
       {2, 2, 2},
       false},
      {"equal-radii-ambig",
       {4., 0., 0., 0., 10., 0., 0., 0., 10.},
       {0., 1., 1., 1.2, 1., 1.},
       3.,
       3.,
       {2, 2, 2},
       true},
  };

  for (const auto& tc : cases) {
    SCOPED_TRACE(tc.name);
    SimulationRegion<double> region;
    region.reinitBox(tc.box.data());
    const int nloc = static_cast<int>(tc.coord.size() / 3);
    std::vector<int> all_indices(nloc);
    std::iota(all_indices.begin(), all_indices.end(), 0);
    const auto ref = reference_periodic_shells(
        tc.coord, all_indices, all_indices, tc.rc0, tc.rc1, region);
    ASSERT_EQ(ref.ambiguous, tc.expected_ambiguous);

    Rows inner, outer;
    if (tc.expected_ambiguous) {
      EXPECT_THROW(
          build_nlist(inner, outer, tc.coord, tc.rc0, tc.rc1, tc.grid, region),
          deepmd::deepmd_exception);
      EXPECT_EQ(inner.size(), static_cast<std::size_t>(nloc));
      EXPECT_EQ(outer.size(), static_cast<std::size_t>(nloc));
      for (int i = 0; i < nloc; ++i) {
        EXPECT_TRUE(inner[i].empty() && outer[i].empty());
      }
      EXPECT_THROW(build_nlist(inner, outer, tc.coord, all_indices, all_indices,
                               tc.rc0, tc.rc1, tc.grid, region),
                   deepmd::deepmd_exception);
      EXPECT_EQ(inner.size(), static_cast<std::size_t>(nloc));
      EXPECT_EQ(outer.size(), static_cast<std::size_t>(nloc));
      for (int i = 0; i < nloc; ++i) {
        EXPECT_TRUE(inner[i].empty() && outer[i].empty());
      }
    } else {
      build_nlist(inner, outer, tc.coord, tc.rc0, tc.rc1, tc.grid, region);
      sort_rows(inner);
      sort_rows(outer);
      EXPECT_EQ(inner, ref.inner);
      EXPECT_EQ(outer, ref.outer);

      build_nlist(inner, outer, tc.coord, all_indices, all_indices, tc.rc0,
                  tc.rc1, tc.grid, region);
      sort_rows(inner);
      sort_rows(outer);
      EXPECT_EQ(inner, ref.inner);
      EXPECT_EQ(outer, ref.outer);
    }
  }

  // Disjoint sel0/sel1 in a small cell avoids unqueried self-images while
  // overlapping selections that query them fail.
  {
    const double box[] = {3.5, 0., 0., 0., 10., 0., 0., 0., 10.};
    SimulationRegion<double> region;
    region.reinitBox(box);
    const std::vector<double> coord = {0.5, 0.5, 0.5, 0.5, 1.0, 0.5};
    Rows inner, outer;
    build_nlist(inner, outer, coord, {0}, {1}, -1., 3.52, {1, 2, 2}, region);
    EXPECT_TRUE(inner[0].empty());
    EXPECT_EQ(outer[0], std::vector<int>({1}));
    EXPECT_TRUE(outer[1].empty());
    EXPECT_THROW(build_nlist(inner, outer, coord, {0}, {0}, -1., 3.52,
                             {1, 2, 2}, region),
                 deepmd::deepmd_exception);
  }

  // Duplicate indices in sel0/sel1 are deduplicated consistently across both
  // unchecked (height > 2 * rc1) and checked (height <= 2 * rc1) regimes.
  {
    const double box[] = {6., 0., 0., 0., 6., 0., 0., 0., 6.};
    SimulationRegion<double> region;
    region.reinitBox(box);
    const std::vector<double> coord = {1., 1., 1., 2., 1., 1.};
    for (double rc1 : {2.5, 3.5}) {
      Rows inner, outer;
      build_nlist(inner, outer, coord, {0, 0}, {1}, -1., rc1, {2, 2, 2},
                  region);
      EXPECT_EQ(outer, (Rows{{1}, {}}));
      build_nlist(inner, outer, coord, {0}, {1, 1}, -1., rc1, {2, 2, 2},
                  region);
      EXPECT_EQ(outer, (Rows{{1}, {}}));
    }
  }

  // High-degree thin slab exercising the checked path above ordinary small-cell
  // degrees, followed by a perturbation that creates a duplicate z-image.
  {
    const double slab[] = {20., 0., 0., 0., 20., 0., 0., 0., 5.};
    SimulationRegion<double> region;
    region.reinitBox(slab);
    std::vector<double> coord;
    for (int i = 0; i < 40; ++i) {
      const double angle = 2. * 3.14159265358979323846 * i / 40.;
      coord.insert(coord.end(), {10. + 2. * std::cos(angle),
                                 10. + 2. * std::sin(angle), 2.5});
    }
    const int nloc = 40;
    std::vector<int> all_indices(nloc);
    std::iota(all_indices.begin(), all_indices.end(), 0);
    const auto ref = reference_periodic_shells(coord, all_indices, all_indices,
                                               1.5, 4.5, region);
    ASSERT_FALSE(ref.ambiguous);
    ASSERT_EQ(ref.inner[0].size() + ref.outer[0].size(), 39u);

    Rows inner, outer;
    build_nlist(inner, outer, coord, 1.5, 4.5, {4, 4, 1}, region);
    sort_rows(inner);
    sort_rows(outer);
    EXPECT_EQ(inner, ref.inner);
    EXPECT_EQ(outer, ref.outer);

    coord[2] = 0.2;
    coord[5] = 4.6;
    EXPECT_THROW(build_nlist(inner, outer, coord, 1.5, 4.5, {4, 4, 1}, region),
                 deepmd::deepmd_exception);
    EXPECT_THROW(build_nlist(inner, outer, coord, all_indices, all_indices, 1.5,
                             4.5, {4, 4, 1}, region),
                 deepmd::deepmd_exception);
  }
}

TEST(TestNeighborListGrid, periodic_grid_sparse_coarse_unwrapped_and_invalid) {
  Rows inner, outer;

  // Coarse 1x1x1 grid on a large box wraps back to the same cell with nonzero
  // shifts; every pair must still be emitted exactly once in each direction.
  {
    const double box[] = {10., 0., 0., 0., 10., 0., 0., 0., 10.};
    SimulationRegion<double> region;
    region.reinitBox(box);
    const std::vector<double> coord = {0.2, 0.5, 0.5, 9.8, 0.5, 0.5};
    build_nlist(inner, outer, coord, -1., 1., {1, 1, 1}, region);
    EXPECT_EQ(outer, (Rows{{1}, {0}}));
    build_nlist(inner, outer, coord, {0, 1}, {0, 1}, -1., 1., {1, 1, 1},
                region);
    EXPECT_EQ(outer, (Rows{{1}, {0}}));
  }

  // Sparse huge grid dimensions must coarsen safely without overflow or OOM.
  {
    const double box[] = {10000., 0., 0., 0., 10000., 0., 0., 0., 10000.};
    SimulationRegion<double> region;
    region.reinitBox(box);
    const std::vector<double> coord = {0.2, 0.5, 0.5, 9999.8, 0.5, 0.5};
    build_nlist(inner, outer, coord, -1., 1., {100000, 100000, 100000}, region);
    EXPECT_EQ(outer, (Rows{{1}, {0}}));
    build_nlist(inner, outer, coord, {0}, {1}, -1., 1.,
                {100000, 100000, 100000}, region);
    EXPECT_EQ(outer, (Rows{{1}, {}}));
  }

  // Unwrapped, face-boundary, and large opposite-winding coordinates stay
  // wrapped at cell scale and never emit duplicate owners when height > 2*rc1.
  {
    const double box[] = {10., 0., 0., 0., 10., 0., 0., 0., 10.};
    SimulationRegion<double> region;
    region.reinitBox(box);
    const std::vector<double> coord = {24.2, -9.5, 0.5, 4.5, 0.5, 10.5};
    build_nlist(inner, outer, coord, -1., 1., {5, 5, 5}, region);
    EXPECT_EQ(outer, (Rows{{1}, {0}}));
    build_nlist(inner, outer, coord, {0, 1}, {0, 1}, -1., 1., {5, 5, 5},
                region);
    EXPECT_EQ(outer, (Rows{{1}, {0}}));

    const std::vector<double> face = {-1e-17, 0.2, 0.2, 10., 0.2, 0.2};
    build_nlist(inner, outer, face, -1., 1., {5, 4, 4}, region);
    EXPECT_EQ(outer, (Rows{{1}, {0}}));

    const double side = 10.3;
    const double box_wide[] = {side, 0., 0., 0., side, 0., 0., 0., side};
    SimulationRegion<double> wide;
    wide.reinitBox(box_wide);
    const double winding = static_cast<double>(50000000000001LL) * side;
    const std::vector<double> far_opposite = {winding,         1., 1.,
                                              -winding + 5.10, 1., 1.};
    build_nlist(inner, outer, far_opposite, -1., 5.14, {2, 2, 2}, wide);
    EXPECT_LE(outer[0].size(), 1u);
    EXPECT_LE(outer[1].size(), 1u);
  }

  // Zero outer cutoff succeeds with empty rows even on a small cell.
  {
    const double box[] = {1., 0., 0., 0., 1., 0., 0., 0., 1.};
    SimulationRegion<double> region;
    region.reinitBox(box);
    const std::vector<double> coord = {0.2, 0.3, 0.4};
    build_nlist(inner, outer, coord, -1., 0., {1, 1, 1}, region);
    EXPECT_EQ(inner, (Rows{{}}));
    EXPECT_EQ(outer, (Rows{{}}));
  }

  // Invalid inputs raise deepmd_exception consistently across cell sizes and
  // cutoffs.
  {
    const double box[] = {10., 0., 0., 0., 10., 0., 0., 0., 10.};
    const double small_box[] = {1., 0., 0., 0., 1., 0., 0., 0., 1.};
    SimulationRegion<double> region, small_region, uninit;
    region.reinitBox(box);
    small_region.reinitBox(small_box);
    const std::vector<double> coord = {1., 2., 3.};
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(build_nlist(inner, outer, coord, 2., 1., {2, 2, 2}, region),
                 deepmd::deepmd_exception);
    EXPECT_THROW(build_nlist(inner, outer, coord, -2., -1., {2, 2, 2}, region),
                 deepmd::deepmd_exception);
    EXPECT_THROW(build_nlist(inner, outer, coord, -1., 1., {0, 2, 2}, region),
                 deepmd::deepmd_exception);
    EXPECT_THROW(build_nlist(inner, outer, coord, -1., 1., {2, 2, 2}, uninit),
                 deepmd::deepmd_exception);
    EXPECT_THROW(
        build_nlist(inner, outer, coord, {0}, {1}, -1., 1., {2, 2, 2}, region),
        deepmd::deepmd_exception);
    try {
      build_nlist(inner, outer, {nan, 0., 0.}, -1., 4., {1, 1, 1},
                  small_region);
      FAIL() << "Expected non-finite coordinates to be rejected before search";
    } catch (const deepmd::deepmd_exception& error) {
      EXPECT_NE(std::string(error.what()).find("Non-finite"),
                std::string::npos);
    }
    const std::vector<double> with_nan = {1., 1., 1., 2., 1., 1., nan, 0., 0.};
    EXPECT_THROW(build_nlist(inner, outer, with_nan, {0}, {1}, -1., 1.5,
                             {2, 2, 2}, region),
                 deepmd::deepmd_exception);
    EXPECT_THROW(build_nlist(inner, outer, with_nan, {0}, {1}, -1., 0.,
                             {2, 2, 2}, region),
                 deepmd::deepmd_exception);
  }
}

#if DEEPMD_USE_CUDA || DEEPMD_USE_ROCM
TEST(TestNeighborListGpuConversion, rejects_invalid_counts) {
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
    EXPECT_NE(message.find(std::to_string(numneigh.front()) + " neighbors"),
              std::string::npos);
    EXPECT_NE(message.find("capacity " + std::to_string(GPU_MAX_NBOR_SIZE)),
              std::string::npos);
  }

  numneigh.front() = -1;
  EXPECT_THROW(deepmd::convert_nlist_gpu_device(gpu_nlist, cpu_nlist,
                                                gpu_memory, GPU_MAX_NBOR_SIZE),
               deepmd::deepmd_exception_nlist_capacity);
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
  check_gpu(coordinates, nloc, nall, cutoff, nall, expected, 5, types);
}

TEST(TestNeighborListStandalone, gpu_tail_segment_prefix_scan) {
  const int nloc = 2;
  const int nall = TPB + 68;
  std::vector<double> coordinates(nall * 3);
  for (int i = 0; i < nall; ++i) {
    coordinates[3 * i] = i * 10.0;
  }
  // The first row carries a count across the block boundary. The second
  // has a single neighbor in the last position of the partial block.
  coordinates[3 * (TPB - 1)] = -0.25;
  coordinates[3 * TPB] = 0.25;
  coordinates[3 * (nall - 2)] = 0.5;
  coordinates[3 * (nall - 1)] = 10.5;
  const Rows expected = {{TPB - 1, TPB, nall - 2}, {nall - 1}};
  check_gpu(coordinates, nloc, nall, 1.0, nall, expected, 3);
}

TEST(TestNeighborListStandalone, gpu_empty_axes_skip_zero_block_launches) {
  deepmd::InputNlist list(1, nullptr, nullptr, nullptr);
  int max_size = -1;
  EXPECT_EQ(deepmd::build_nlist_gpu<double>(list, &max_size, nullptr, nullptr,
                                            0, 0, 0, 1.0f, 1),
            0);
  EXPECT_EQ(list.inum, 0);
  EXPECT_EQ(max_size, 0);

  max_size = -1;
  EXPECT_EQ(deepmd::build_nlist_gpu<double>(list, &max_size, nullptr, nullptr,
                                            2, 2, 2, 1.0f, 0),
            0);
  EXPECT_EQ(list.inum, 0);
  EXPECT_EQ(max_size, 0);

  DeviceBuffer<int> centers(2), counts(2);
  deepmd::InputNlist zero_nall(0, centers.data(), counts.data(), nullptr);
  max_size = -1;
  EXPECT_EQ(deepmd::build_nlist_gpu<double>(zero_nall, &max_size, nullptr,
                                            nullptr, 2, 0, 0, 1.0f, 1),
            0);
  EXPECT_EQ(zero_nall.inum, 2);
  EXPECT_EQ(max_size, 0);
  std::vector<int> host_centers(2), host_counts(2, -1);
  deepmd::memcpy_device_to_host(centers.data(), host_centers);
  deepmd::memcpy_device_to_host(counts.data(), host_counts);
  EXPECT_EQ(host_centers, std::vector<int>({0, 1}));
  EXPECT_EQ(host_counts, std::vector<int>({0, 0}));

  deepmd::use_nlist_map(nullptr, nullptr, 0, 4);
  deepmd::use_nlist_map(nullptr, nullptr, 4, 0);
  deepmd::use_nei_info_gpu(nullptr, nullptr, nullptr, nullptr, nullptr, 0, 4, 2,
                           false);
  deepmd::use_nei_info_gpu(nullptr, nullptr, nullptr, nullptr, nullptr, 4, 0, 2,
                           false);
  deepmd::filter_ftype_gpu(nullptr, nullptr, 0);
}
#endif

}  // namespace
