// SPDX-License-Identifier: LGPL-3.0-or-later
// Full and bounded DPA1 graphs share weights. With attention disabled and
// all neighbors inside the selection limit, both compute the same potential.
#include <ATen/ops/count_nonzero.h>
#include <ATen/ops/ones.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "DeepPot.h"
#include "deeppot_multiframe_test_common.h"
#include "model_test_utils.h"
#include "neighbor_list.h"
#include "session/archive.h"
#include "test_utils.h"

namespace {
constexpr const char* kGraphModel = DP_TEST_MODELS "/deeppot_dpa1_graph.pt2";
constexpr const char* kBoundedModel =
    DP_TEST_MODELS "/deeppot_dpa1_graph_bounded_ref.pt2";
constexpr const char* kRefPath = DP_TEST_MODELS "/deeppot_dpa1_graph.expected";
}  // namespace

template <class VALUETYPE>
class TestInferDpa1Graph : public ::testing::Test {
 protected:
  deepmd_test::universal::Frame<VALUETYPE> frame;
  static deepmd::DeepPot dp;
  static deepmd::DeepPot dp_ref;

  static void SetUpTestSuite() {
    dp.init(kGraphModel);
    dp_ref.init(kBoundedModel);
  }

  static void TearDownTestSuite() {
    dp = deepmd::DeepPot();
    dp_ref = deepmd::DeepPot();
  }
};

template <class VALUETYPE>
deepmd::DeepPot TestInferDpa1Graph<VALUETYPE>::dp;
template <class VALUETYPE>
deepmd::DeepPot TestInferDpa1Graph<VALUETYPE>::dp_ref;

TYPED_TEST_SUITE(TestInferDpa1Graph, ValueTypes);

TEST(Dpa1GraphMetadata, model_capabilities) {
  deepmd::DeepPot dp(kGraphModel), dp_ref(kBoundedModel);
  const std::vector<std::string> citations = {
      "Zhang_BookChap_NIPS_2018_v31_p4436",
      "Zhang_NpjComputMater_2024_v10_p94"};
  EXPECT_EQ(dp.get_citation_keys(), citations);
  EXPECT_EQ(dp_ref.get_citation_keys(), citations);
  deepmd::runtime::ArchiveReader reader(kGraphModel);
  const auto metadata = deepmd::runtime::read_metadata(reader);
  EXPECT_EQ(dp.supports_device_edge_inference(),
            metadata.at("program_layout").at("device") == "cuda");
  EXPECT_FALSE(dp_ref.supports_device_edge_inference());
  EXPECT_FALSE(dp.uses_fp32_edge_vectors());
  EXPECT_FALSE(dp.uses_canonical_graph_inference());
  EXPECT_EQ(dp.canonical_slab().hops, 0);
}

TYPED_TEST(TestInferDpa1Graph, rejects_aparam_for_zero_width_model) {
  using VALUETYPE = TypeParam;
  std::vector<double> ener;
  std::vector<VALUETYPE> force;
  std::vector<VALUETYPE> virial;
  std::vector<VALUETYPE> fparam;
  std::vector<VALUETYPE> invalid_aparam = {static_cast<VALUETYPE>(0)};

  EXPECT_THROW(this->dp.compute(ener, force, virial, this->frame.coord,
                                this->frame.types, this->frame.box, fparam,
                                invalid_aparam),
               deepmd::deepmd_exception);
}

TYPED_TEST(TestInferDpa1Graph, rejects_empty_coordinate_system) {
  using VALUETYPE = TypeParam;
  double ener = 0.0;
  std::vector<VALUETYPE> force;
  std::vector<VALUETYPE> virial;
  std::vector<VALUETYPE> coord;
  std::vector<int> atype;
  std::vector<VALUETYPE> box;

  EXPECT_THROW(this->dp.compute(ener, force, virial, coord, atype, box),
               deepmd::deepmd_exception);
}

// A larger system with a different edge count exercises the dynamic edge axis.
TYPED_TEST(TestInferDpa1Graph, cpu_build_nlist_sys2_dynamic_edges) {
  using VALUETYPE = TypeParam;
  deepmd::DeepPot& dp = this->dp;
  deepmd::DeepPot& dp_ref = this->dp_ref;

  // Stacking two cells changes the edge count without reaching the
  // bounded model's selection limit.
  using deepmd_test::multiframe::join;
  auto shifted = deepmd_test::deeppot_coord();
  auto box2 = this->frame.box;
  for (std::size_t i = 2; i < shifted.size(); i += 3) {
    shifted[i] += deepmd_test::deeppot_box()[8];
  }
  const auto coord2 = deepmd_test::universal::cast_values<VALUETYPE>(
      join(deepmd_test::deeppot_coord(), shifted));
  const auto atype2 = join(this->frame.types, this->frame.types);
  box2[8] *= 2;
  int natoms2 = atype2.size();

  double ener_g, ener_r;
  std::vector<VALUETYPE> force_g, virial_g, force_r, virial_r;
  dp.compute(ener_g, force_g, virial_g, coord2, atype2, box2);
  dp_ref.compute(ener_r, force_r, virial_r, coord2, atype2, box2);

  ASSERT_EQ(force_g.size(), static_cast<size_t>(natoms2 * 3));
  ASSERT_EQ(virial_g.size(), 9u);
  ASSERT_EQ(force_r.size(), force_g.size());
  ASSERT_EQ(virial_r.size(), virial_g.size());

  EXPECT_LT(fabs(ener_g - ener_r), deepmd_test::epsilon<TypeParam>);
  for (int ii = 0; ii < natoms2 * 3; ++ii) {
    EXPECT_LT(fabs(force_g[ii] - force_r[ii]), deepmd_test::epsilon<TypeParam>);
  }
  for (int ii = 0; ii < 9; ++ii) {
    EXPECT_LT(fabs(virial_g[ii] - virial_r[ii]),
              deepmd_test::epsilon<TypeParam>);
  }
}

TYPED_TEST(TestInferDpa1Graph, lammps_nlist_ago) {
  using namespace deepmd_test;
  auto& dp = this->dp;
  PeriodicNeighbors<TypeParam> input(dp.cutoff());
  NeighborRows rows(std::move(input.neighbors));
  auto list = rows.view(input.mapping.data());
  const int nloc = input.nloc, nall = input.nall;
  ASSERT_GT(nall, nloc);

  // Build the cache with totals only. The first request for atomic
  // quantities must populate every owned row and clear the ghost suffix.
  double energy;
  std::vector<TypeParam> force, virial;
  dp.compute(energy, force, virial, input.coord, input.types, this->frame.box,
             nall - nloc, list, 0);
  const auto nan = std::numeric_limits<TypeParam>::quiet_NaN();
  std::vector<TypeParam> sites(nall, nan), tensors(nall * 9, nan);
  energy = nan;
  force.assign(3 * nall, nan);
  virial.assign(9, nan);
  dp.compute(energy, force, virial, sites, tensors, input.coord, input.types,
             this->frame.box, nall - nloc, list, 1);
  const auto owned = [&](auto& values, int width) {
    ASSERT_EQ(values.size(), nall * width);
    EXPECT_TRUE(std::all_of(values.begin() + nloc * width, values.end(),
                            [](TypeParam value) { return value == 0; }));
    values.resize(nloc * width);
  };
  ASSERT_NO_FATAL_FAILURE(owned(force, 3));
  ASSERT_NO_FATAL_FAILURE(owned(sites, 1));
  ASSERT_NO_FATAL_FAILURE(owned(tensors, 9));
  ExpectedRef file;
  file.load(kRefPath);
  universal::expect_atomic_reference(energy, force, virial, sites, tensors,
                                     universal::read_reference(file, "pbc"),
                                     epsilon<TypeParam>);

  // Keep the mapping address and the selected rows unchanged. An owner
  // outside the local domain must invalidate the cached folded graph.
  input.mapping[nloc] = nloc;
  expect_error(
      [&] {
        dp.compute(energy, force, virial, input.coord, input.types,
                   this->frame.box, nall - nloc, list, 1);
      },
      "retained local owner");
}

TYPED_TEST(TestInferDpa1Graph, multi_rank_graph_input) {
  using namespace deepmd_test;
  PeriodicNeighbors<TypeParam> input(this->dp.cutoff());
  NeighborRows rows(std::move(input.neighbors));
  auto list = rows.view();
  list.nprocs = 2;
  double energy;
  std::vector<TypeParam> extended, force, virial;
  this->dp.compute(energy, extended, virial, input.coord, input.types,
                   this->frame.box, input.nall - input.nloc, list, 0);
  ASSERT_GT(input.nall, input.nloc);
  ASSERT_EQ(extended.size(), 3u * input.nall);
  EXPECT_TRUE(std::any_of(extended.begin() + 3 * input.nloc, extended.end(),
                          [](TypeParam value) { return value != 0; }));
  deepmd_test::fold_back(force, extended, input.mapping, input.nloc, input.nall,
                         3);
  ExpectedRef file;
  file.load(kRefPath);
  universal::expect_reference(energy, force, virial,
                              universal::read_reference(file, "pbc"),
                              epsilon<TypeParam>);
}

// Compact rows are indexed by their position in the list. Their centers
// may be permuted, and an isolated local atom need not appear in the list.
TYPED_TEST(TestInferDpa1Graph, compact_external_rows) {
  using VALUETYPE = TypeParam;
  using Values = std::vector<VALUETYPE>;
  const Values coord{0, 0, 0, 1, 0, 0, 15, 0, 0};
  const std::vector<int> types{0, 1, 1};
  double reference;
  Values forces, virial;
  this->dp_ref.compute(reference, forces, virial, coord, types, {});

  // A NULL atom between the interacting centers also appears as a neighbor.
  const Values extended{0, 0, 0, 0, 1, 0, 1, 0, 0, 15, 0, 0};
  const std::vector<int> extended_types{0, -1, 1, 1};
  deepmd::NeighborListData rows;
  rows.ilist = {2, 0};
  rows.jlist = {{1, 0}, {2, 1}};
  deepmd::InputNlist list;
  rows.make_inlist(list);
  forces.insert(forces.begin() + 3, 3, 0);
  for (auto* model : {&this->dp, &this->dp_ref}) {
    double energy;
    Values actual, stress;
    model->compute(energy, actual, stress, extended, extended_types, {}, 0,
                   list, 0);
    EXPECT_NEAR(energy, reference, deepmd_test::epsilon<TypeParam>);
    ASSERT_EQ(actual.size(), forces.size());
    ASSERT_EQ(stress.size(), virial.size());
    for (std::size_t i = 0; i < forces.size(); ++i) {
      EXPECT_NEAR(actual[i], forces[i], deepmd_test::epsilon<TypeParam>);
    }
    for (std::size_t i = 0; i < virial.size(); ++i) {
      EXPECT_NEAR(stress[i], virial[i], deepmd_test::epsilon<TypeParam>);
    }
  }
}

// Switching the excluded site preserves both the compact type sequence and
// the number of edges, but changes the two endpoints of the interacting pair.
TYPED_TEST(TestInferDpa1Graph, external_selection_reuse) {
  using VALUETYPE = TypeParam;
  using Values = std::vector<VALUETYPE>;
  const Values box{46, 0, 0, 0, 46, 0, 0, 0, 46};
  const std::vector<int> first{0, -1, 1, 0}, second{0, 1, -1, 0};
  for (auto* model : {&this->dp, &this->dp_ref}) {
    Values coord{0, 0, 0, 1, 0, 0, 20, 0, 0, 21.2, 0, 0};
    deepmd::NeighborListData rows;
    rows.ilist = {0, 1, 2, 3};
    rows.jlist = {{1}, {0}, {3}, {2}};
    deepmd::InputNlist list;
    rows.make_inlist(list);
    double energy, reference;
    Values force, virial, ref_force, ref_virial;
    const auto check = [&](const std::vector<int>& types, int ago) {
      SCOPED_TRACE(ago);
      model->compute(energy, force, virial, coord, types, box, 0, list, ago);
      model->compute(reference, ref_force, ref_virial, coord, types, box);
      check_filtered_totals(energy, virial, reference, ref_virial);
      ASSERT_EQ(force.size(), ref_force.size());
      for (std::size_t i = 0; i < force.size(); ++i) {
        EXPECT_NEAR(force[i], ref_force[i], deepmd_test::epsilon<TypeParam>);
      }
    };
    check(first, 0);
    check(second, 1);
    // A rebuild while all sites are excluded must retire the old pairs
    // even when exactly the same sites subsequently return.
    std::swap(coord[0], coord[9]);
    rows.jlist = {{2}, {3}, {0}, {1}};
    rows.make_inlist(list);
    check(std::vector<int>(4, -1), 0);
    check(second, 1);

    // Mask 3 retains a reciprocal pair. Mask 1 redirects both edges to
    // excluded atoms, leaving two isolated sites at the same positions.
    rows.jlist = {{}, {}, {3}, {2}};
    rows.make_inlist(list);
    coord[9] = 20.5;
    const auto evaluate = [&](int mask, int age) {
      list.mask = mask;
      model->compute(energy, force, virial, coord, {-1, -1, 0, 1}, box, 0, list,
                     age);
      return energy;
    };
    const double isolated = evaluate(1, 0);
    const double paired = evaluate(3, 0);
    ASSERT_GT(std::abs(paired - isolated), 2 * deepmd_test::epsilon<TypeParam>);
    EXPECT_NEAR(evaluate(1, 1), isolated, deepmd_test::epsilon<TypeParam>);
    EXPECT_NEAR(evaluate(3, 1), paired, deepmd_test::epsilon<TypeParam>);

    // Retire both edges even if the rebuilt list first arrives with a bad
    // position. The retry preserves the mask, row count and selected atoms.
    list.numneigh[2] = list.numneigh[3] = 0;
    coord[9] = std::numeric_limits<TypeParam>::quiet_NaN();
    EXPECT_THROW(evaluate(3, 0), deepmd::deepmd_exception);
    coord[9] = 20.5;
    EXPECT_NEAR(evaluate(3, 1), isolated, deepmd_test::epsilon<TypeParam>);
  }
}

// A tiny system with no in-cutoff neighbors retains only two masked guards.
TYPED_TEST(TestInferDpa1Graph, cpu_build_nlist_tiny_no_edges) {
  const std::vector<TypeParam> coord = {1, 1, 1, 20, 20, 20};
  const std::vector<int> types = {0, 1};
  const std::vector<TypeParam> box = {40, 0, 0, 0, 40, 0, 0, 0, 40};
  const auto evaluate = [&](deepmd::DeepPot& model) {
    double energy;
    std::vector<TypeParam> force, virial;
    model.compute(energy, force, virial, coord, types, box);
    EXPECT_EQ(force.size(), coord.size());
    EXPECT_EQ(virial.size(), 9u);
    EXPECT_TRUE(std::isfinite(energy));
    for (const auto* values : {&force, &virial}) {
      for (const auto value : *values) {
        EXPECT_NEAR(value, 0., deepmd_test::epsilon<TypeParam>);
      }
    }
    return energy;
  };
  EXPECT_NEAR(evaluate(this->dp), evaluate(this->dp_ref),
              deepmd_test::epsilon<TypeParam>);
}

TEST(TestInferDpa1GraphDeviceEdges, validates_extents_and_buffers) {
  using deepmd_test::expect_error;
  deepmd::DeepPot dp(kGraphModel);
  double value = 0.0;
  int index = 0;
  expect_error(
      [&] {
        dp.compute_edges_gpu(&value, &value, nullptr, nullptr, &index, &index,
                             &value, -1, 0);
      },
      "Expected nloc >= 0");
  expect_error(
      [&] {
        dp.compute_edges_gpu(&value, &value, nullptr, nullptr, &index, &index,
                             &value, 1, -1);
      },
      "Expected nloc >= 0");
  expect_error(
      [&] {
        dp.compute_edges_gpu(&value, &value, nullptr, nullptr, &index, &index,
                             &value, 1, 0, {}, {}, -1, nullptr);
      },
      "Expected nloc >= 0");
  expect_error(
      [&] {
        dp.compute_edges_gpu(&value, &value, nullptr, nullptr, &index, &index,
                             &value, 3, 0, {}, {}, 2, nullptr);
      },
      "Expected nloc >= 0");
  expect_error(
      [&] {
        dp.compute_edges_gpu(nullptr, nullptr, nullptr, nullptr, nullptr,
                             &index, &value, 0, 1);
      },
      "with zero nodes");
  expect_error(
      [&] {
        dp.compute_edges_gpu(&value, &value, nullptr, nullptr, nullptr, &index,
                             &value, 1, 1);
      },
      "d_atype");
  expect_error(
      [&] {
        dp.compute_edges_gpu(&value, nullptr, nullptr, nullptr, &index, &index,
                             &value, 1, 1);
      },
      "d_force");
  expect_error(
      [&] {
        dp.compute_edges_gpu(nullptr, &value, nullptr, nullptr, &index, &index,
                             &value, 1, 1);
      },
      "d_atom_energy");
  expect_error(
      [&] {
        dp.compute_edges_gpu(&value, &value, nullptr, nullptr, &index, nullptr,
                             &value, 1, 1);
      },
      "d_edge_index");
  expect_error(
      [&] {
        dp.compute_edges_gpu(&value, &value, nullptr, nullptr, &index, &index,
                             nullptr, 1, 1);
      },
      "d_edge_vec");
  // Empty and ghost-only domains omit buffers for absent local rows.
  const auto empty = [&] {
    dp.compute_edges_gpu(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                         nullptr, 0, 0);
  };
  const auto ghosts = [&](int* types, double* force) {
    dp.compute_edges_gpu(nullptr, force, nullptr, nullptr, types, nullptr,
                         static_cast<const double*>(nullptr), 0, 0, {}, {}, 2,
                         nullptr);
  };
  if (!dp.supports_device_edge_inference()) {
    expect_error(empty, "CUDA device");
    expect_error([&] { ghosts(&index, &value); }, "CUDA device");
    return;
  }
  ASSERT_NO_THROW(empty());
  const auto device = at::TensorOptions().device(at::kCUDA, 0);
  auto types = at::ones({2}, device.dtype(at::kInt));
  auto force = at::ones({2, 3}, device.dtype(at::kDouble));
  ASSERT_NO_THROW(ghosts(types.data_ptr<int>(), force.data_ptr<double>()));
  EXPECT_EQ(at::count_nonzero(force).item<int64_t>(), 0);
}
