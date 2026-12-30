// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "graph/ranked.h"
#include "host/frame.h"
#include "program_metadata.h"
#include "test_utils.h"

template <typename Value>
class TestReciprocalNlist : public ::testing::Test {};

TYPED_TEST_SUITE(TestReciprocalNlist, ValueTypes);

TYPED_TEST(TestReciprocalNlist, PeriodicCoordinateRoundoff) {
  std::vector<TypeParam> coord{99.9, 0, 0, 0.1, 1, 0, 100.1, 1, 0, -0.1, 0, 0};
  const std::vector<std::int64_t> mapping{0, 1, 1, 0};
  EXPECT_NO_THROW(deepmd::runtime::check_reciprocal_nlist(
      {{2}, {3}}, {0, 1}, mapping, coord, 2, 4));
  // A geometric mismatch above the coordinate uncertainty is still rejected.
  coord[9] = -0.11;
  EXPECT_THROW(deepmd::runtime::check_reciprocal_nlist({{2}, {3}}, {0, 1},
                                                       mapping, coord, 2, 4),
               deepmd::deepmd_exception);
}

TYPED_TEST(TestReciprocalNlist, PeriodicImageMultiplicity) {
  const std::vector<TypeParam> coord{0, 0, 0, 0, 1,     0,  1e-7, 1,
                                     0, 0, 2, 0, -1e-7, -1, 0};
  const std::vector<std::int64_t> mapping{0, 1, 1, 1, 0};
  EXPECT_NO_THROW(deepmd::runtime::check_reciprocal_nlist(
      {{0, 4}, {3, 2}}, {1, 0}, mapping, coord, 2, 5));
  EXPECT_THROW(deepmd::runtime::check_reciprocal_nlist({{2, 2}, {0, 4}}, {0, 1},
                                                       mapping, coord, 2, 5),
               deepmd::deepmd_exception);
  EXPECT_THROW(deepmd::runtime::check_reciprocal_nlist({{2, 3}, {0}}, {0, 1},
                                                       mapping, coord, 2, 5),
               deepmd::deepmd_exception);
  const std::vector<TypeParam> self{0, 0, 0, 1, 0, 0, -1, 0, 0};
  EXPECT_NO_THROW(deepmd::runtime::check_reciprocal_nlist(
      {{1, 2}}, {0}, {0, 0, 0}, self, 1, 3));
  EXPECT_THROW(deepmd::runtime::check_reciprocal_nlist({{1, 1}}, {0}, {0, 0, 0},
                                                       self, 1, 3),
               deepmd::deepmd_exception);
}

TYPED_TEST(TestReciprocalNlist, AmbiguousImagesRequireOneToOneMatching) {
  const std::vector<TypeParam> coord{0,          0, 0, 0,          0, 0,
                                     1,          0, 0, 1.000005,   0, 0,
                                     -1.0000025, 0, 0, -0.9999975, 0, 0};
  // The first forward image fits either reverse image. Only the first
  // reverse image fits the second forward image, so greedy matching fails.
  const deepmd::runtime::ReciprocalEdge forward[]{{0, 1, 2}, {0, 1, 3}};
  const deepmd::runtime::ReciprocalEdge reverse[]{{1, 0, 4}, {1, 0, 5}};
  EXPECT_TRUE(
      deepmd::runtime::reciprocal_images_match(forward, reverse, 2, coord));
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
      frame.owned, frame.owned, &frame);

  // The two closest sources share their owner but have distinct images.
  const auto expected =
      torch::tensor({{1, 1, 0, 0, 0, 1}, {0, 0, 0, 1, 1, 1}}, torch::kInt64);
  EXPECT_TRUE(graph.edge_index.equal(expected));
  const auto distance = torch::tensor(
      {period - 1., 1., period, period - 1., 1., period}, torch::kFloat64);
  EXPECT_TRUE(
      graph.displacements.select(1, 0).abs().allclose(distance, 0., 1.e-15));
}

TEST(TestNeighborList, RankedCoordinates) {
  auto metadata = deepmd_test::bounded_program_metadata();
  metadata["rcut"] = 1.;
  const deepmd::runtime::ProgramMetadata program(metadata);
  const deepmd::runtime::RankedGraph model{program, {}};
  const auto build = [&](deepmd::runtime::StandaloneFrame& frame) {
    return model.standalone(
        frame, deepmd::runtime::cartesian_tensor(frame.coord, torch::kCPU),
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
