// SPDX-License-Identifier: LGPL-3.0-or-later
// Full and bounded DPA1 graphs share weights. With attention disabled and
// all neighbors inside the selection limit, both compute the same potential.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <vector>

#include "DeepPot.h"
#include "expected_ref.h"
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
  std::vector<VALUETYPE> coord = {12.83, 2.56, 2.18, 12.09, 2.87, 2.74,
                                  00.25, 3.32, 1.68, 3.36,  3.00, 1.81,
                                  3.51,  2.51, 2.60, 4.27,  3.22, 1.56};
  std::vector<int> atype = {0, 1, 1, 0, 1, 1};
  std::vector<VALUETYPE> box = {13., 0., 0., 0., 13., 0., 0., 0., 13.};
  // Per-atom reference (energy/force/virial) loaded from the .expected sidecar.
  std::vector<VALUETYPE> expected_e;
  std::vector<VALUETYPE> expected_f;
  std::vector<VALUETYPE> expected_v;
  int natoms;
  double expected_tot_e;
  std::vector<VALUETYPE> expected_tot_v;

  static deepmd::DeepPot dp;
  static deepmd::DeepPot dp_ref;

  static void SetUpTestSuite() {
    dp.init(kGraphModel);
    dp_ref.init(kBoundedModel);
  }

  void SetUp() override {
    deepmd_test::ExpectedRef ref;
    ref.load(kRefPath);
    expected_e = ref.get<VALUETYPE>("pbc", "expected_e");
    expected_f = ref.get<VALUETYPE>("pbc", "expected_f");
    expected_v = ref.get<VALUETYPE>("pbc", "expected_v");

    natoms = expected_e.size();
    EXPECT_EQ(natoms * 3, static_cast<int>(expected_f.size()));
    EXPECT_EQ(natoms * 9, static_cast<int>(expected_v.size()));
    expected_tot_e = 0.;
    expected_tot_v.assign(9, 0.);
    for (int ii = 0; ii < natoms; ++ii) {
      expected_tot_e += expected_e[ii];
    }
    for (int ii = 0; ii < natoms; ++ii) {
      for (int dd = 0; dd < 9; ++dd) {
        expected_tot_v[dd] += expected_v[ii * 9 + dd];
      }
    }
  };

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

TYPED_TEST(TestInferDpa1Graph, model_capabilities) {
  deepmd::DeepPot& dp = this->dp;
  deepmd::DeepPot& dp_ref = this->dp_ref;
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

  EXPECT_THROW(this->dp.compute(ener, force, virial, this->coord, this->atype,
                                this->box, fparam, invalid_aparam),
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

  // 12 atoms: original 6 stacked with a +13 z-shifted copy, box doubled in z.
  // Same local density as the 6-atom fixture, so per-atom neighbor counts stay
  // far below the bounded model's limit of 30.
  std::vector<VALUETYPE> coord2 = {
      12.83, 2.56, 2.18,  12.09, 2.87, 2.74,  00.25, 3.32, 1.68,
      3.36,  3.00, 1.81,  3.51,  2.51, 2.60,  4.27,  3.22, 1.56,
      12.83, 2.56, 15.18, 12.09, 2.87, 15.74, 00.25, 3.32, 14.68,
      3.36,  3.00, 14.81, 3.51,  2.51, 15.60, 4.27,  3.22, 14.56};
  std::vector<int> atype2 = {0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1};
  std::vector<VALUETYPE> box2 = {13., 0., 0., 0., 13., 0., 0., 0., 26.};
  int natoms2 = atype2.size();

  double ener_g, ener_r;
  std::vector<VALUETYPE> force_g, virial_g, force_r, virial_r;
  dp.compute(ener_g, force_g, virial_g, coord2, atype2, box2);
  dp_ref.compute(ener_r, force_r, virial_r, coord2, atype2, box2);

  EXPECT_EQ(force_g.size(), static_cast<size_t>(natoms2 * 3));
  EXPECT_EQ(virial_g.size(), 9u);

  EXPECT_LT(fabs(ener_g - ener_r), EPSILON);
  for (int ii = 0; ii < natoms2 * 3; ++ii) {
    EXPECT_LT(fabs(force_g[ii] - force_r[ii]), EPSILON);
  }
  for (int ii = 0; ii < 9; ++ii) {
    EXPECT_LT(fabs(virial_g[ii] - virial_r[ii]), EPSILON);
  }
}

// The LAMMPS compute_inner graph branch must preserve results when ``ago``
// reuses the cached neighbor list and atom mapping.
TYPED_TEST(TestInferDpa1Graph, lammps_nlist_ago) {
  using VALUETYPE = TypeParam;
  std::vector<VALUETYPE>& coord = this->coord;
  std::vector<int>& atype = this->atype;
  std::vector<VALUETYPE>& box = this->box;
  std::vector<VALUETYPE>& expected_f = this->expected_f;
  int& natoms = this->natoms;
  double& expected_tot_e = this->expected_tot_e;
  std::vector<VALUETYPE>& expected_tot_v = this->expected_tot_v;
  deepmd::DeepPot& dp = this->dp;

  float rc = dp.cutoff();
  int nloc = coord.size() / 3;
  std::vector<VALUETYPE> coord_cpy;
  std::vector<int> atype_cpy, mapping;
  std::vector<std::vector<int> > nlist_data;
  _build_nlist<VALUETYPE>(nlist_data, coord_cpy, atype_cpy, mapping, coord,
                          atype, box, rc);
  int nall = coord_cpy.size() / 3;
  std::vector<int> ilist(nloc), numneigh(nloc);
  std::vector<int*> firstneigh(nloc);
  deepmd::InputNlist inlist(nloc, &ilist[0], &numneigh[0], &firstneigh[0]);
  convert_nlist(inlist, nlist_data);
  // The graph branch folds ghost neighbours onto their local owners via the
  // LAMMPS atom-map; without it periodic (ghost) edges would be dropped.
  inlist.mapping = mapping.data();

  // ago=0: rebuild the cached nlist/mapping, then run the graph branch.
  double ener;
  std::vector<VALUETYPE> force_, virial;
  dp.compute(ener, force_, virial, coord_cpy, atype_cpy, box, nall - nloc,
             inlist, 0);
  std::vector<VALUETYPE> force;
  _fold_back<VALUETYPE>(force, force_, mapping, nloc, nall, 3);

  EXPECT_EQ(force.size(), static_cast<size_t>(natoms * 3));
  EXPECT_EQ(virial.size(), 9u);
  EXPECT_LT(fabs(ener - expected_tot_e), EPSILON);
  for (int ii = 0; ii < natoms * 3; ++ii) {
    EXPECT_LT(fabs(force[ii] - expected_f[ii]), EPSILON);
  }
  for (int ii = 0; ii < 9; ++ii) {
    EXPECT_LT(fabs(virial[ii] - expected_tot_v[ii]), EPSILON);
  }

  // A cached folded graph writes the owned rows and clears the ghost
  // suffix, including on the first request for per-atom quantities.
  ASSERT_GT(nall, nloc);
  std::vector<VALUETYPE> sites(nall, 1), tensors(nall * 9, 1);
  std::fill(force_.begin(), force_.end(), 1);
  dp.compute(ener, force_, virial, sites, tensors, coord_cpy, atype_cpy, box,
             nall - nloc, inlist, 1);
  ASSERT_EQ(force_.size(), nall * 3);
  ASSERT_EQ(sites.size(), nall);
  ASSERT_EQ(tensors.size(), nall * 9);
  const auto zero = [](VALUETYPE value) { return value == 0; };
  EXPECT_TRUE(std::all_of(force_.begin() + nloc * 3, force_.end(), zero));
  EXPECT_TRUE(std::all_of(sites.begin() + nloc, sites.end(), zero));
  EXPECT_TRUE(std::all_of(tensors.begin() + nloc * 9, tensors.end(), zero));
  for (int ii = 0; ii < nloc; ++ii) {
    EXPECT_NEAR(sites[ii], this->expected_e[ii], EPSILON);
  }
  for (int ii = 0; ii < nloc * 9; ++ii) {
    EXPECT_NEAR(tensors[ii], this->expected_v[ii], EPSILON);
  }
  _fold_back<VALUETYPE>(force, force_, mapping, nloc, nall, 3);

  EXPECT_EQ(force.size(), static_cast<size_t>(natoms * 3));
  EXPECT_EQ(virial.size(), 9u);
  EXPECT_LT(fabs(ener - expected_tot_e), EPSILON);
  for (int ii = 0; ii < natoms * 3; ++ii) {
    EXPECT_LT(fabs(force[ii] - expected_f[ii]), EPSILON);
  }
  for (int ii = 0; ii < 9; ++ii) {
    EXPECT_LT(fabs(virial[ii] - expected_tot_v[ii]), EPSILON);
  }
}

TYPED_TEST(TestInferDpa1Graph, multi_rank_graph_input) {
  using VALUETYPE = TypeParam;
  std::vector<VALUETYPE>& coord = this->coord;
  std::vector<int>& atype = this->atype;
  std::vector<VALUETYPE>& box = this->box;
  std::vector<VALUETYPE>& expected_f = this->expected_f;
  double& expected_tot_e = this->expected_tot_e;
  std::vector<VALUETYPE>& expected_tot_v = this->expected_tot_v;
  deepmd::DeepPot& dp = this->dp;

  const int nloc = coord.size() / 3;
  std::vector<VALUETYPE> coord_ext;
  std::vector<int> atype_ext, mapping;
  std::vector<std::vector<int> > nlist_data;
  _build_nlist<VALUETYPE>(nlist_data, coord_ext, atype_ext, mapping, coord,
                          atype, box, dp.cutoff());
  const int nall = coord_ext.size() / 3;
  std::vector<int> ilist(nloc), numneigh(nloc);
  std::vector<int*> firstneigh(nloc);
  deepmd::InputNlist inlist(nloc, ilist.data(), numneigh.data(),
                            firstneigh.data());
  convert_nlist(inlist, nlist_data);
  inlist.mapping = mapping.data();
  inlist.nprocs = 2;

  double energy = 0.0;
  std::vector<VALUETYPE> force_ext, force, virial;
  ASSERT_NO_THROW(dp.compute(energy, force_ext, virial, coord_ext, atype_ext,
                             box, nall - nloc, inlist, 0));
  _fold_back<VALUETYPE>(force, force_ext, mapping, nloc, nall, 3);

  EXPECT_LT(fabs(energy - expected_tot_e), EPSILON);
  for (int ii = 0; ii < nloc * 3; ++ii) {
    EXPECT_LT(fabs(force[ii] - expected_f[ii]), EPSILON);
  }
  for (int ii = 0; ii < 9; ++ii) {
    EXPECT_LT(fabs(virial[ii] - expected_tot_v[ii]), EPSILON);
  }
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
    EXPECT_NEAR(energy, reference, EPSILON);
    ASSERT_EQ(actual.size(), forces.size());
    ASSERT_EQ(stress.size(), virial.size());
    for (std::size_t i = 0; i < forces.size(); ++i) {
      EXPECT_NEAR(actual[i], forces[i], EPSILON);
    }
    for (std::size_t i = 0; i < virial.size(); ++i) {
      EXPECT_NEAR(stress[i], virial[i], EPSILON);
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
        EXPECT_NEAR(force[i], ref_force[i], EPSILON);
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
  }
}

// A tiny system with no in-cutoff neighbors retains only two masked guards.
TYPED_TEST(TestInferDpa1Graph, cpu_build_nlist_tiny_no_edges) {
  using VALUETYPE = TypeParam;
  deepmd::DeepPot& dp = this->dp;
  deepmd::DeepPot& dp_ref = this->dp_ref;

  // Two atoms ~33 apart in a 40-box: no neighbor within rcut=6 and no periodic
  // image either, so the graph sees zero real edges (only the 2 dummy edges).
  std::vector<VALUETYPE> coord_t = {1.0, 1.0, 1.0, 20.0, 20.0, 20.0};
  std::vector<int> atype_t = {0, 1};
  std::vector<VALUETYPE> box_t = {40., 0., 0., 0., 40., 0., 0., 0., 40.};
  int natoms_t = atype_t.size();

  double ener_g, ener_r;
  std::vector<VALUETYPE> force_g, virial_g, force_r, virial_r;
  ASSERT_NO_THROW(
      dp.compute(ener_g, force_g, virial_g, coord_t, atype_t, box_t));
  dp_ref.compute(ener_r, force_r, virial_r, coord_t, atype_t, box_t);

  EXPECT_EQ(force_g.size(), static_cast<size_t>(natoms_t * 3));
  EXPECT_EQ(virial_g.size(), 9u);

  EXPECT_TRUE(std::isfinite(ener_g));
  // No interactions: force and virial must vanish.
  for (int ii = 0; ii < natoms_t * 3; ++ii) {
    EXPECT_TRUE(std::isfinite(force_g[ii]));
    EXPECT_LT(fabs(force_g[ii]), EPSILON);
  }
  for (int ii = 0; ii < 9; ++ii) {
    EXPECT_TRUE(std::isfinite(virial_g[ii]));
    EXPECT_LT(fabs(virial_g[ii]), EPSILON);
  }
  // Isolated atoms have the same energy in both programs.
  EXPECT_LT(fabs(ener_g - ener_r), EPSILON);
  for (int ii = 0; ii < natoms_t * 3; ++ii) {
    EXPECT_LT(fabs(force_g[ii] - force_r[ii]), EPSILON);
  }
}
