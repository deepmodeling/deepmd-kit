// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <vector>

#include "graph/ranked.h"
#include "host/frame.h"
#include "program_metadata.h"
#include "test_utils.h"

namespace {
template <typename T>
void check_images(std::vector<std::vector<int>> rows,
                  const std::vector<int>& centers,
                  std::vector<int> mapping,
                  const std::vector<T>& coord) {
  deepmd_test::NeighborRows neighbors(std::move(rows));
  auto list = neighbors.view(mapping.data());
  std::copy(centers.begin(), centers.end(), list.ilist);
  const int ghosts = static_cast<int>(mapping.size() - centers.size());
  const deepmd::runtime::ExternalFrame<T> frame(
      coord, std::vector<int>(mapping.size()), {}, ghosts, 1, 0);
  const auto skin =
      frame.skin(list, ghosts, deepmd::runtime::SourceRows::Folded, true);
  std::size_t count = 0;
  for (const auto& row : neighbors.jlist) {
    count += row.size();
  }
  const auto graph = deepmd::runtime::assemble_graph(skin, frame.coord.data(),
                                                     nullptr, nullptr, 1, 10.,
                                                     false, false, torch::kCPU);
  EXPECT_EQ(graph.destination_row_ptr[-1].template item<int64_t>(), count);
  EXPECT_LT(graph.edge_vec.sum(0).abs().max().template item<double>(), 1e-12);
}
}  // namespace

template <typename Value>
class TestReciprocalNlist : public ::testing::Test {};

TYPED_TEST_SUITE(TestReciprocalNlist, ValueTypes);

TYPED_TEST(TestReciprocalNlist, PeriodicCoordinateRoundoff) {
  std::vector<TypeParam> coord{99.9, 0, 0, 0.1, 1, 0, 100.1, 1, 0, -0.1, 0, 0};
  const std::vector<int> mapping{0, 1, 1, 0};
  EXPECT_NO_THROW(check_images({{2}, {3}}, {0, 1}, mapping, coord));
  // A geometric mismatch above the coordinate uncertainty is still rejected.
  coord[9] = -0.11;
  EXPECT_THROW(check_images({{2}, {3}}, {0, 1}, mapping, coord),
               deepmd::deepmd_exception);
}

TYPED_TEST(TestReciprocalNlist, PeriodicImageMultiplicity) {
  const std::vector<TypeParam> coord{0, 0, 0, 0, 1,     0,  1e-7, 1,
                                     0, 0, 2, 0, -1e-7, -1, 0};
  const std::vector<int> mapping{0, 1, 1, 1, 0};
  EXPECT_NO_THROW(check_images({{0, 4}, {3, 2}}, {1, 0}, mapping, coord));
  EXPECT_THROW(check_images({{2, 2}, {0, 4}}, {0, 1}, mapping, coord),
               deepmd::deepmd_exception);
  EXPECT_THROW(check_images({{2, 3}, {0}}, {0, 1}, mapping, coord),
               deepmd::deepmd_exception);
  const std::vector<TypeParam> self{0, 0, 0, 1, 0, 0, -1, 0, 0};
  EXPECT_NO_THROW(check_images({{1, 2}}, {0}, {0, 0, 0}, self));
  // Both transverse components can round in the same direction. The
  // signed image pair must still produce exactly two directed edges.
  const std::vector<TypeParam> transverse{0, 0, 0, 1e-7, 1, 0, 1e-7, -1, 0};
  EXPECT_NO_THROW(check_images({{1, 2}}, {0}, {0, 0, 0}, transverse));
  EXPECT_NO_THROW(check_images({{1, 1, 2, 2}}, {0}, {0, 0, 0}, transverse));
  // The zero is within tolerance of both short images. The longer pair
  // straddles them in sorted order, requiring a displacement match.
  const std::vector<TypeParam> near_origin{
      0, 0, 0, 0, 0, 0, 1e-6, 0, 0, -1e-6, 0, 0, 1e-7, 1, 0, 1.5e-6, -1, 0};
  EXPECT_NO_THROW(
      check_images({{1, 2, 3, 4, 5}}, {0}, {0, 0, 0, 0, 0, 0}, near_origin));
  EXPECT_THROW(check_images({{1, 1}}, {0}, {0, 0, 0}, self),
               deepmd::deepmd_exception);
}

TYPED_TEST(TestReciprocalNlist, AmbiguousImagesRequireOneToOneMatching) {
  const std::vector<TypeParam> coord{0,          0, 0, 0,          0, 0,
                                     1,          0, 0, 1.000005,   0, 0,
                                     -1.0000025, 0, 0, -0.9999975, 0, 0};
  // The first forward image fits either reverse image. Only the first
  // reverse image fits the second forward image, so greedy matching fails.
  EXPECT_NO_THROW(
      check_images({{2, 3}, {4, 5}}, {0, 1}, {0, 1, 1, 1, 0, 0}, coord));
}

TEST(TestNeighborList, RoundedSelfImagesRetainTheirTranslations) {
  // Near 2^22 the two sides of an FP32 center have different spacings.
  // A sorted match can pass the displacement tolerance while duplicating
  // an image. Keep the integer translations as an independent reference.
  constexpr float origin = 0x1p22f;
  std::vector<float> xyz(3, origin);
  std::vector<std::array<int, 2>> shifts{{0, 0}};
  std::vector<int> row;
  for (int j = -2; j <= 2; ++j) {
    for (int k = -1; k <= 1; ++k) {
      const float x = 0.1875f * k, y = 0.75f * j - 0.5f * k, z = 1.25f * k;
      if ((j || k) && x * x + y * y + z * z < 1.85f * 1.85f) {
        xyz.insert(xyz.end(), {origin + x, origin + y, origin + z});
        row.push_back(static_cast<int>(shifts.size()));
        shifts.push_back({j, k});
      }
    }
  }
  const int ghosts = static_cast<int>(row.size());
  std::vector<int> owners(ghosts + 1);
  deepmd_test::NeighborRows neighbors({row});
  const deepmd::runtime::ExternalFrame<float> frame(xyz, owners, {}, ghosts, 1,
                                                    0);
  const auto skin = frame.skin(neighbors.view(owners.data()), ghosts,
                               deepmd::runtime::SourceRows::Folded, true);
  ASSERT_EQ(skin.source_ext.size(), row.size());
  ASSERT_EQ(skin.center_ext.size(), row.size());
  for (int e = 0; e < ghosts; ++e) {
    const auto& source = shifts[skin.source_ext[e]];
    const auto& center = shifts[skin.center_ext[e]];
    for (int axis : {0, 1}) {
      EXPECT_EQ(source[axis] - center[axis], shifts[row[e]][axis]);
    }
  }
}

TEST(TestNeighborList, ReciprocalSelfImages) {
  // At a power of two, adding the tilt rounds to the center in one
  // direction only. Both images are one lattice period from their owner.
  for (double x : {-1., 1.}) {
    const std::vector<double> box{2 * x, 0, 0, -0x1.8p-54, 1, 0, 0, 0, 2};
    const deepmd::runtime::StandaloneFrame frame(
        std::vector<double>{x, 0.5, 0.5}, {0}, box, 1, 1.5, false);
    const auto graph = deepmd::runtime::assemble_graph(
        frame.skin(true), frame.coord.data(), nullptr, nullptr, 1, 1.5, false,
        false, torch::kCPU);
    EXPECT_EQ(graph.destination_row_ptr[-1].item<int64_t>(), 2);
    EXPECT_EQ(graph.edge_vec.select(1, 1).abs().sum().item<double>(), 2.);
    EXPECT_TRUE(graph.edge_vec[0].equal(-graph.edge_vec[1]));
  }
}

TEST(TestNeighborList, RankedPeriodicImages) {
  // The cutoff reaches a second image layer but rounds below the period
  // in float32. Each center sees two self images and three of its neighbor.
  const double period = 1. + 1.e-8;
  const double cutoff = 1. + 3.e-8;
  const std::vector<double> coord{0., 0., 0., 1., 0., 0.};
  const std::vector<double> box{period, 0., 0., 0., 2., 0., 0., 0., 2.};
  deepmd::runtime::StandaloneFrame frame(coord, {0, 0}, box, 1, cutoff,
                                         /*ranked=*/true);
  auto metadata = deepmd_test::bounded_program_metadata();
  metadata["ntypes"] = 1;
  metadata["type_map"] = {"O"};
  metadata["rcut"] = cutoff;
  metadata["graph_selection_limit"] = 3;
  const deepmd::runtime::ProgramMetadata program(metadata);
  const deepmd::runtime::RankedGraph model{program, {}};
  const auto [index, images] = model.upload(frame.skin(), torch::kCPU);
  ASSERT_EQ(images.numel(), 10);
  const auto graph = model.assemble(
      index, images,
      deepmd::runtime::cartesian_tensor(frame.coord, torch::kCPU),
      deepmd::runtime::type_tensor(frame.types, frame.owned, torch::kCPU),
      frame.owned, frame.owned, &frame.shift_rank);

  // The two closest sources share their owner but have distinct images.
  const auto expected =
      torch::tensor({{1, 1, 0, 0, 0, 1}, {0, 0, 0, 1, 1, 1}}, torch::kInt64);
  EXPECT_TRUE(graph.edge_index.equal(expected));
  // The last slot selects the negative translation of the center itself.
  const auto dx = torch::tensor(
      {1. - period, 1., -period, period - 1., -1., -period}, torch::kFloat64);
  EXPECT_TRUE(graph.displacements.select(1, 0).allclose(dx, 0., 1.e-15));
}

TEST(TestNeighborList, RankedCoordinates) {
  auto metadata = deepmd_test::bounded_program_metadata();
  metadata["rcut"] = 1.;
  const deepmd::runtime::ProgramMetadata program(metadata);
  const deepmd::runtime::RankedGraph model{program, {}};
  const auto build = [&](deepmd::runtime::StandaloneFrame& frame) {
    return frame.ranked_graph(
        model, deepmd::runtime::cartesian_tensor(frame.coord, torch::kCPU),
        torch::kCPU);
  };

  // Both self images lie exactly at the inclusive cutoff.
  const std::vector<double> origin{0, 0, 0};
  const std::vector<double> box{1, 0, 0, 0, 3, 0, 0, 0, 3};
  deepmd::runtime::StandaloneFrame periodic(origin, {0}, box, 2, program.rcut,
                                            program.bounded);
  const auto images = build(periodic).edge_vec.select(1, 0);
  ASSERT_EQ(images.numel(), 2);
  EXPECT_EQ(images.sum().item<float>(), 0.f);
  EXPECT_EQ(images.abs().sum().item<float>(), 2.f);

  // The last pair lies just inside the cutoff. Translating both endpoints
  // by the bin origin before subtraction rounds its distance above 6.
  const std::vector<double> line{-5., 0, 0, 0.024, 0, 0, 6.023999999999999,
                                 0,   0};
  const deepmd::runtime::StandaloneFrame chain(line, {0, 1, 1}, {}, 2, 6.,
                                               true);
  EXPECT_EQ(chain.neighbors, (std::vector<std::vector<int>>{{1}, {0, 2}, {1}}));

  // A nonperiodic search may translate the origin for binning. At model
  // precision this translation changes the rounded endpoint difference.
  const std::vector<double> coord{0.123456, 0, 0, 0.500001, 0, 0};
  deepmd::runtime::StandaloneFrame cluster(coord, {0, 1}, {}, 2, program.rcut,
                                           program.bounded);
  const auto graph = build(cluster);
  EXPECT_TRUE(
      graph.centers.equal(torch::tensor(coord, torch::kFloat64).view({2, 3})));
  const auto dx = static_cast<float>(coord[3]) - static_cast<float>(coord[0]);
  EXPECT_TRUE(graph.edge_vec.select(1, 0).equal(torch::tensor({dx, -dx})));
}

TEST(TestNeighborList, CellBoundaryPairs) {
  using Rows = std::vector<std::vector<int>>;
  const deepmd::runtime::StandaloneFrame cluster(
      std::vector<double>{0., 0., 0., 24., 0., 0., 29.999999999999996, 0., 0.,
                          126.00000000000001, 0., 0.},
      {0, 0, 0, 0}, {}, 1, 6., true);
  EXPECT_EQ(cluster.neighbors, (Rows{{}, {2}, {1}, {}}));
  const deepmd::runtime::StandaloneFrame sparse(
      std::vector<double>{0., 0., 0., 1., 0., 0., 10000., 10000., 10000.},
      {0, 0, 0}, {}, 1, 6., true);
  EXPECT_EQ(sparse.neighbors, (Rows{{1}, {0}, {}}));

  // The domain contains more than INT_MAX cutoff-sized bins.
  const deepmd::runtime::StandaloneFrame vacuum(
      std::vector<double>{0., 0., 0., 1., 0., 0.}, {0, 0},
      {8400., 0., 0., 0., 8400., 0., 0., 0., 8400.}, 1, 6., true);
  EXPECT_EQ(vacuum.neighbors, (Rows{{1}, {0}}));

  // Fractional projections can place a pair almost one cutoff apart
  // on opposite sides of two consecutive cell faces.
  const deepmd::runtime::StandaloneFrame periodic(
      std::vector<double>{48.000000000000007, 3., 3., 54., 3., 3.}, {0, 0},
      {294.00000000000006, 0., 0., 0., 12.2, 0., 0., 0., 12.2}, 1, 6., true);
  EXPECT_EQ(periodic.neighbors, (Rows{{1}, {0}}));
}
