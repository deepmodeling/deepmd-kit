// SPDX-License-Identifier: LGPL-3.0-or-later
// Model-level exclusions apply to both full and bounded DPA1 neighborhoods.
// The two models share weights with a third model that includes O-H pairs.
#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "DeepPot.h"
#include "expected_ref.h"
#include "neighbor_list.h"
#include "test_utils.h"

namespace {
constexpr const char* kGraphModel =
    "../../tests/infer/deeppot_dpa1_pairexcl_graph.pt2";
constexpr const char* kBoundedModel =
    "../../tests/infer/deeppot_dpa1_pairexcl_bounded.pt2";
constexpr const char* kNoneModel =
    "../../tests/infer/deeppot_dpa1_pairexcl_none.pt2";
constexpr const char* kGraphRef =
    "../../tests/infer/deeppot_dpa1_pairexcl_graph.expected";
constexpr const char* kBoundedRef =
    "../../tests/infer/deeppot_dpa1_pairexcl_bounded.expected";
}  // namespace

template <class VALUETYPE>
class TestInferDpa1PairExclPtExpt : public ::testing::Test {
 protected:
  std::vector<VALUETYPE> coord = {12.83, 2.56, 2.18, 12.09, 2.87, 2.74,
                                  00.25, 3.32, 1.68, 3.36,  3.00, 1.81,
                                  3.51,  2.51, 2.60, 4.27,  3.22, 1.56};
  std::vector<int> atype = {0, 1, 1, 0, 1, 1};
  std::vector<VALUETYPE> box = {13., 0., 0., 0., 13., 0., 0., 0., 13.};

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

  // Load per-atom reference from a .expected sidecar and reduce to totals.
  void load_ref(const char* path,
                double& tot_e,
                std::vector<VALUETYPE>& per_f,
                std::vector<VALUETYPE>& tot_v,
                int& natoms) {
    deepmd_test::ExpectedRef ref;
    ref.load(path);
    const auto per_e = ref.get<VALUETYPE>("pbc", "expected_e");
    per_f = ref.get<VALUETYPE>("pbc", "expected_f");
    const auto per_v = ref.get<VALUETYPE>("pbc", "expected_v");
    natoms = per_e.size();
    tot_e = 0.;
    for (int ii = 0; ii < natoms; ++ii) {
      tot_e += per_e[ii];
    }
    tot_v.assign(9, 0.);
    for (int ii = 0; ii < natoms; ++ii) {
      for (int dd = 0; dd < 9; ++dd) {
        tot_v[dd] += per_v[ii * 9 + dd];
      }
    }
  }

  // Run one model through the standalone build-nlist path and check it against
  // its Python DeepEval reference at EPSILON.
  void check_against_ref(deepmd::DeepPot& dp, const char* ref_path) {
    double tot_e;
    std::vector<VALUETYPE> per_f, tot_v;
    int natoms;
    load_ref(ref_path, tot_e, per_f, tot_v, natoms);

    double ener;
    std::vector<VALUETYPE> force, virial;
    dp.compute(ener, force, virial, coord, atype, box);

    EXPECT_EQ(force.size(), static_cast<size_t>(natoms * 3));
    EXPECT_EQ(virial.size(), 9u);
    EXPECT_LT(fabs(ener - tot_e), EPSILON);
    for (int ii = 0; ii < natoms * 3; ++ii) {
      EXPECT_LT(fabs(force[ii] - per_f[ii]), EPSILON);
    }
    for (int ii = 0; ii < 9; ++ii) {
      EXPECT_LT(fabs(virial[ii] - tot_v[ii]), EPSILON);
    }
  }
};

template <class VALUETYPE>
deepmd::DeepPot TestInferDpa1PairExclPtExpt<VALUETYPE>::dp_graph;
template <class VALUETYPE>
deepmd::DeepPot TestInferDpa1PairExclPtExpt<VALUETYPE>::dp_bounded;
template <class VALUETYPE>
deepmd::DeepPot TestInferDpa1PairExclPtExpt<VALUETYPE>::dp_none;

TYPED_TEST_SUITE(TestInferDpa1PairExclPtExpt, ValueTypes);

TYPED_TEST(TestInferDpa1PairExclPtExpt, graph_route_matches_python_ref) {
  this->check_against_ref(this->dp_graph, kGraphRef);
  auto types = this->atype;
  types.front() = this->dp_graph.numb_types() + 1;
  double energy;
  std::vector<TypeParam> force, virial;
  EXPECT_THROW(this->dp_graph.compute(energy, force, virial, this->coord, types,
                                      this->box),
               deepmd::deepmd_exception);
}

TYPED_TEST(TestInferDpa1PairExclPtExpt, bounded_graph_matches_python_ref) {
  this->check_against_ref(this->dp_bounded, kBoundedRef);
}

// Neither neighborhood truncates the small periodic system.
TYPED_TEST(TestInferDpa1PairExclPtExpt, full_and_bounded_agree_below_limit) {
  using VALUETYPE = TypeParam;
  double e_g, e_b;
  std::vector<VALUETYPE> f_g, v_g, f_b, v_b;
  this->dp_graph.compute(e_g, f_g, v_g, this->coord, this->atype, this->box);
  this->dp_bounded.compute(e_b, f_b, v_b, this->coord, this->atype, this->box);
  EXPECT_LT(fabs(e_g - e_b), EPSILON);
  ASSERT_EQ(f_g.size(), f_b.size());
  for (size_t ii = 0; ii < f_g.size(); ++ii) {
    EXPECT_LT(fabs(f_g[ii] - f_b[ii]), EPSILON);
  }
  for (int ii = 0; ii < 9; ++ii) {
    EXPECT_LT(fabs(v_g[ii] - v_b[ii]), EPSILON);
  }
}

TYPED_TEST(TestInferDpa1PairExclPtExpt, standalone_exclusion_before_selection) {
  using VALUETYPE = TypeParam;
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
  ASSERT_GT(std::abs(with_last - without_last), EPSILON);
  for (TypeParam offset : {-0.125, 0., 0.125}) {
    coord[3 * 30] = 2 + offset;
    EXPECT_NEAR(center_energy(this->dp_bounded), with_last, EPSILON);
  }
}

TYPED_TEST(TestInferDpa1PairExclPtExpt, selection_on_cached_candidates) {
  // Only atom 0 is local. The closest candidate is an excluded H, followed
  // by 29 O atoms and two tied O images competing for the 30th slot.
  std::vector<TypeParam> coord{0, 0, 0, 0.5, 0, 0};
  std::vector<int> types(33, 0);
  types[1] = 1;
  deepmd::NeighborListData rows;
  rows.ilist = {0};
  rows.jlist = {{1}};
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

TYPED_TEST(TestInferDpa1PairExclPtExpt, exclusion_is_active_vs_baseline) {
  using VALUETYPE = TypeParam;
  double e_none, e_g, e_b;
  std::vector<VALUETYPE> f, v;
  this->dp_none.compute(e_none, f, v, this->coord, this->atype, this->box);
  this->dp_graph.compute(e_g, f, v, this->coord, this->atype, this->box);
  this->dp_bounded.compute(e_b, f, v, this->coord, this->atype, this->box);

  EXPECT_TRUE(std::isfinite(e_none));
  // Excluding all O-H pairs changes the energy well above the fp64 tolerance.
  EXPECT_GT(fabs(e_g - e_none), 1e-6);
  EXPECT_GT(fabs(e_b - e_none), 1e-6);
}
