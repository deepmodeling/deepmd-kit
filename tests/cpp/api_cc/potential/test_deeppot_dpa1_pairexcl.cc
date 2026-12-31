// SPDX-License-Identifier: LGPL-3.0-or-later
// Model-level exclusions apply to both full and bounded DPA1 neighborhoods.
// The two models share weights with a third model that includes O-H pairs.
#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "DeepPot.h"
#include "deeppot_universal_test_common.h"
#include "model_test_utils.h"

namespace {
constexpr const char* kGraphModel =
    DP_TEST_MODELS "/deeppot_dpa1_pairexcl_graph.pt2";
constexpr const char* kBoundedModel =
    DP_TEST_MODELS "/deeppot_dpa1_pairexcl_bounded.pt2";
constexpr const char* kNoneModel = DP_TEST_MODELS "/deeppot_dpa1_graph.pt2";
constexpr const char* kGraphRef =
    DP_TEST_MODELS "/deeppot_dpa1_pairexcl_graph.expected";
}  // namespace

template <class VALUETYPE>
class TestInferDpa1PairExcl : public ::testing::Test {
 protected:
  static deepmd::DeepPot dp_graph;
  static deepmd::DeepPot dp_bounded;
  static deepmd::DeepPot dp_none;

  static void SetUpTestSuite() {
    dp_graph.init(kGraphModel);
    dp_bounded.init(kBoundedModel);
    dp_none.init(kNoneModel);
  }

  static void TearDownTestSuite() {
    dp_graph = deepmd::DeepPot();
    dp_bounded = deepmd::DeepPot();
    dp_none = deepmd::DeepPot();
  }
};

template <class VALUETYPE>
deepmd::DeepPot TestInferDpa1PairExcl<VALUETYPE>::dp_graph;
template <class VALUETYPE>
deepmd::DeepPot TestInferDpa1PairExcl<VALUETYPE>::dp_bounded;
template <class VALUETYPE>
deepmd::DeepPot TestInferDpa1PairExcl<VALUETYPE>::dp_none;

TYPED_TEST_SUITE(TestInferDpa1PairExcl, ValueTypes);

// Neither neighborhood truncates this system. Compare both routes to
// the independent reference and to each other at the same precision.
TYPED_TEST(TestInferDpa1PairExcl, full_and_bounded_agree_below_limit) {
  using namespace deepmd_test;
  const universal::Frame<TypeParam> frame;
  ExpectedRef file;
  file.load(kGraphRef);
  const auto energy = file.get("pbc", "energy");
  const auto force = file.get("pbc", "force");
  const auto virial = file.get("pbc", "virial");
  ASSERT_EQ(energy.size(), 1u);
  ASSERT_EQ(force.size(), frame.coord.size());
  ASSERT_EQ(virial.size(), 9u);
  double baseline, graph_energy, bounded_energy;
  std::vector<TypeParam> f, v, graph_f, graph_v, bounded_f, bounded_v;
  this->dp_none.compute(baseline, f, v, frame.coord, frame.types, frame.box);
  ASSERT_TRUE(std::isfinite(baseline));
  const auto check = [&](deepmd::DeepPot& model, double& e, auto& forces,
                         auto& stress) {
    model.compute(e, forces, stress, frame.coord, frame.types, frame.box);
    EXPECT_GT(std::abs(e - baseline), 1e-6);
    EXPECT_LT(std::abs(e - energy[0]), epsilon<TypeParam>);
    compare_field("force", forces, force, {epsilon<TypeParam>});
    compare_field("virial", stress, virial, {epsilon<TypeParam>});
  };
  ASSERT_NO_FATAL_FAILURE(
      check(this->dp_graph, graph_energy, graph_f, graph_v));
  ASSERT_NO_FATAL_FAILURE(
      check(this->dp_bounded, bounded_energy, bounded_f, bounded_v));
  EXPECT_LT(std::abs(graph_energy - bounded_energy), epsilon<TypeParam>);
  compare_field("force", graph_f, bounded_f, {epsilon<TypeParam>});
  compare_field("virial", graph_v, bounded_v, {epsilon<TypeParam>});
  auto types = frame.types;
  types.front() = this->dp_graph.numb_types() + 1;
  EXPECT_THROW(
      this->dp_graph.compute(graph_energy, f, v, frame.coord, types, frame.box),
      deepmd::deepmd_exception);
}

TYPED_TEST(TestInferDpa1PairExcl, standalone_exclusion_before_selection) {
  // Center 0 has 29 nearby O neighbors. The last O fills slot 30 even
  // when the excluded H is closer or precedes it in a distance tie.
  std::vector<TypeParam> coord(31 * 3, 0);
  std::vector<int> types(31, 0);
  for (int i = 1; i <= 29; ++i) {
    coord[3 * i + 1] = TypeParam(i) / 16;
    coord[3 * i + 2] = TypeParam(i) / 64;
  }
  types[30] = 1;
  coord[3 * 30] = 2;
  const auto center_energy = [&](deepmd::DeepPot& model) {
    double energy;
    std::vector<TypeParam> force, virial, atom_energy, atom_virial;
    model.compute(energy, force, virial, atom_energy, atom_virial, coord, types,
                  {});
    return atom_energy.at(0);
  };
  const auto without_last = center_energy(this->dp_graph);
  coord.insert(coord.end(), {-2, 0, 0});
  types.push_back(0);
  const auto with_last = center_energy(this->dp_graph);
  ASSERT_GT(std::abs(with_last - without_last),
            deepmd_test::epsilon<TypeParam>);
  for (TypeParam offset : {-0.125, 0., 0.125}) {
    coord[3 * 30] = 2 + offset;
    EXPECT_NEAR(center_energy(this->dp_bounded), with_last,
                deepmd_test::epsilon<TypeParam>);
  }
}

TYPED_TEST(TestInferDpa1PairExcl, selection_on_cached_candidates) {
  // The local center and an excluded H must leave all 30 slots available
  // for 29 O atoms and two tied O images competing for the last slot.
  std::vector<TypeParam> coord{0, 0, 0, 0.5, 0, 0};
  std::vector<int> types(33, 0);
  types[1] = 1;
  deepmd::NeighborListData rows;
  rows.ilist = {0};
  rows.jlist = {{0, 1}};
  for (int i = 2; i <= 30; ++i) {
    coord.insert(coord.end(), {1 + TypeParam(i) / 20, 0, 0});
    rows.jlist[0].push_back(i);
  }
  coord.insert(coord.end(), {0, -3, 0, 0, 3, 0});
  rows.jlist[0].insert(rows.jlist[0].end(), {32, 31});
  deepmd::InputNlist list;
  rows.make_inlist(list);

  double energy;
  std::vector<TypeParam> force, virial;
  for (int ago : {0, 1}) {
    // A tie follows input row order. Moving image 31 closer reverses the
    // selection while the external candidate list stays unchanged.
    if (ago) {
      coord[31 * 3 + 1] = -2.75;
    }
    this->dp_bounded.compute(energy, force, virial, coord, types, {}, 32, list,
                             ago);
    ASSERT_EQ(force.size(), coord.size());
    EXPECT_EQ(force[3], 0);
    EXPECT_EQ(force[(31 + ago) * 3 + 1], 0);
    EXPECT_GT(std::abs(force[(32 - ago) * 3 + 1]), 0);
  }
}
