// SPDX-License-Identifier: LGPL-3.0-or-later
// A corrupt nested communication program leaves the independent single-rank
// program available. Every distributed evaluation must reject the missing
// feature exchange, including ranks with no neighbor swaps.
#include <gtest/gtest.h>

#ifdef USE_MPI
#include <mpi.h>
#endif

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "DeepPot.h"
#include "DeepSpin.h"
#include "common.h"
#include "neighbor_list.h"
#include "spin_reference.h"

namespace {
constexpr const char* kPotCorrupt =
    DP_TEST_MODELS "/deeppot_dpa3_mpi_corrupt_with_comm.pt2";
constexpr const char* kSpinCorrupt =
    DP_TEST_MODELS "/deeppot_dpa3_spin_mpi_corrupt_with_comm.pt2";

template <class Evaluate>
void check_exchange_failure(deepmd::InputNlist& list, Evaluate evaluate) {
  const auto reference = evaluate();
  ASSERT_FALSE(reference.force.empty());
  ASSERT_EQ(reference.virial.size(), 9u);
  list.nprocs = 2;
  deepmd_test::expect_error(evaluate, "failed to load");
  deepmd_test::expect_error(evaluate, "failed to load");
  list.nprocs = 1;
  evaluate().check(reference);
}
}  // namespace

// The local-mapping model cannot exchange features across domains. A rank
// with no ghosts must make the same dispatch decision as its neighbors.
TEST(TestPotentialModelCommunication, local_mapping_without_ghosts) {
  deepmd::DeepPot model(DP_TEST_MODELS "/deeppot_dpa3.pt2");
  std::vector<double> coord{1, 1, 1, 2, 2, 2, 3, 2, 3};
  std::vector<int> types{0, 1, 1};
  deepmd_test::NeighborRows rows(deepmd_test::full_neighbors(types.size()));
  auto list = rows.view();
  double energy;
  std::vector<double> force, virial;
  model.compute(energy, force, virial, coord, types, {}, 0, list, 0);
  const double reference = energy;
  list.nprocs = 2;
  EXPECT_THROW(
      model.compute(energy, force, virial, coord, types, {}, 0, list, 0),
      deepmd::deepmd_exception);

  // Even a rank with no ghosts must supply the exchange communicator.
  deepmd::DeepPot distributed(DP_TEST_MODELS "/deeppot_dpa3_mpi.pt2");
  ASSERT_EQ(list.world, nullptr);
  deepmd_test::expect_error(
      [&] {
        distributed.compute(energy, force, virial, coord, types, {}, 0, list,
                            0);
      },
      "InputNlist::world");

  // A discarded ghost needs no owner on a single rank.
  list.nprocs = 1;
  coord.insert(coord.end(), {1.2, 1, 1});
  types.push_back(-1);
  model.compute(energy, force, virial, coord, types, {}, 1, list, 0);
  EXPECT_NEAR(energy, reference, 1e-10);

  // A retained image must address an owned feature row on this rank.
  types.back() = 0;
  int owners[] = {0, 1, 2, 3};
  list.mapping = owners;
  EXPECT_THROW(
      model.compute(energy, force, virial, coord, types, {}, 1, list, 0),
      deepmd::deepmd_exception);
}

TEST(TestPotentialModelCommunication, corrupt_exchange_program) {
  using namespace deepmd_test;
  deepmd::DeepPot model(kPotCorrupt);
  PeriodicNeighbors<double> input(model.cutoff());
  NeighborRows rows(std::move(input.neighbors));
  auto list = rows.view(input.mapping.data());
  check_exchange_failure(list, [&] {
    SpinOutput<double> out;
    model.compute(out.energy, out.force, out.virial, input.coord, input.types,
                  deeppot_box(), input.nall - input.nloc, list, 0);
    return out;
  });
}

TEST(TestVirtualSpinModelCommunication, corrupt_exchange_program) {
  using namespace deepmd_test;
  deepmd::DeepSpin model(kSpinCorrupt);
  const auto frame = virtual_frame<double>();
  const std::vector<double> aparam(frame.types.size(), 1.);
  NeighborRows rows(full_neighbors(frame.types.size()));
  auto list = rows.view();
  check_exchange_failure(list, [&] {
    SpinOutput<double> out;
    model.compute(out.energy, out.force, out.magnetic, out.virial, frame.coord,
                  frame.spin, frame.types, {}, 0, list, 0, {}, aparam);
    return out;
  });
}

TEST(TestPotentialModelCommunication,
     bounded_exchange_validates_physical_rows) {
  deepmd::DeepPot model(DP_TEST_MODELS "/deeppot_dpa3_mpi.pt2");
  std::vector<double> coord{1, 1, 1, 2, 2, 2};
  std::vector<int> types{0, 1};
  deepmd_test::NeighborRows rows(deepmd_test::full_neighbors(types.size()));
  auto list = rows.view();
  list.nprocs = 2;
#ifdef USE_MPI
  MPI_Comm world = MPI_COMM_NULL;
#else
  std::int64_t world = 0;
#endif
  list.world = &world;
  double energy = 0.0;
  std::vector<double> force, virial;
  ASSERT_NO_THROW(
      model.compute(energy, force, virial, coord, types, {}, 0, list, 0));
  energy = 1;
  force.assign(coord.size(), 1);
  virial.assign(9, 1);
  ASSERT_NO_THROW(
      model.compute(energy, force, virial, coord, {-1, -1}, {}, 0, list, 0));
  EXPECT_EQ(energy, 0);
  EXPECT_EQ(force, std::vector<double>(coord.size(), 0));
  EXPECT_EQ(virial, std::vector<double>(9, 0));
  coord[0] = std::numeric_limits<double>::quiet_NaN();
  deepmd_test::expect_error(
      [&] {
        model.compute(energy, force, virial, coord, types, {}, 0, list, 0);
      },
      "Non-finite atom coordinates at input row 0");

  ASSERT_NO_THROW(
      model.compute(energy, force, virial, coord, {-1, 1}, {}, 0, list, 0));

  // An empty plan is valid for a dropped image. Retaining that same image
  // requires the exchange to refresh its features before message passing.
  coord[0] = 1;
  coord.insert(coord.end(), {1, 1, 1});
  types.push_back(-1);
  ASSERT_NO_THROW(
      model.compute(energy, force, virial, coord, types, {}, 1, list, 0));
  types.back() = 0;
  deepmd_test::expect_error(
      [&] {
        model.compute(energy, force, virial, coord, types, {}, 1, list, 0);
      },
      "cover all ghost rows");
}

TEST(TestVirtualSpinModelCommunication,
     exchange_rejects_nonfinite_coordinates) {
  using namespace deepmd_test;
  deepmd::DeepSpin model(DP_TEST_MODELS "/deeppot_dpa3_spin_mpi.pt2");
  auto frame = virtual_frame<double>();
  const std::vector<double> aparam(frame.types.size(), 1.);
  NeighborRows rows(full_neighbors(frame.types.size()));
  auto list = rows.view();
  list.nprocs = 2;
#ifdef USE_MPI
  MPI_Comm world = MPI_COMM_NULL;
#else
  std::int64_t world = 0;
#endif
  list.world = &world;
  double energy = 0.0;
  std::vector<double> force, magnetic, virial;
  ASSERT_NO_THROW(model.compute(energy, force, magnetic, virial, frame.coord,
                                frame.spin, frame.types, {}, 0, list, 0, {},
                                aparam));
  const std::vector<int> empty_types(frame.types.size(), -1);
  energy = 1;
  force.assign(frame.coord.size(), 1);
  magnetic.assign(frame.spin.size(), 1);
  virial.assign(9, 1);
  ASSERT_NO_THROW(model.compute(energy, force, magnetic, virial, frame.coord,
                                frame.spin, empty_types, {}, 0, list, 0, {},
                                aparam));
  EXPECT_EQ(energy, 0);
  EXPECT_EQ(force, std::vector<double>(frame.coord.size(), 0));
  EXPECT_EQ(magnetic, std::vector<double>(frame.spin.size(), 0));
  EXPECT_EQ(virial, std::vector<double>(9, 0));
  frame.coord[0] = std::numeric_limits<double>::quiet_NaN();
  deepmd_test::expect_error(
      [&] {
        model.compute(energy, force, magnetic, virial, frame.coord, frame.spin,
                      frame.types, {}, 0, list, 0, {}, aparam);
      },
      "Non-finite atom coordinates");
}
