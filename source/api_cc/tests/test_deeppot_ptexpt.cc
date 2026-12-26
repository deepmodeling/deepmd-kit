// SPDX-License-Identifier: LGPL-3.0-or-later
// Test C++ inference for pt_expt (.pt2) backend.
// Uses the same model (converted from deeppot_sea.pth) and shared universal
// DeepPot reference values to verify PTExpt-specific behavior.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <vector>

#include "DeepPot.h"
#include "DeepPotPTExpt.h"
#if defined(BUILD_PYTORCH)
#include "../src/commonPTExpt.h"
#ifdef DEEPMD_TEST_LMP_KOKKOS
#include <c10/util/tempfile.h>
#include <caffe2/serialize/inline_container.h>

#include "../../lmp/pt2_metadata.h"
#endif
#endif
#include "neighbor_list.h"
#include "test_utils.h"

template <class VALUETYPE>
class TestInferDeepPotAPtExpt : public ::testing::Test {
 protected:
  std::vector<VALUETYPE> coord = {12.83, 2.56, 2.18, 12.09, 2.87, 2.74,
                                  00.25, 3.32, 1.68, 3.36,  3.00, 1.81,
                                  3.51,  2.51, 2.60, 4.27,  3.22, 1.56};
  // Alternative coords for multi-frame tests (must give different energy)
  std::vector<VALUETYPE> coord_alt = {10.06, 5.71,  11.16, 9.07, 1.22, 12.68,
                                      9.89,  10.22, 1.67,  5.86, 4.82, 12.05,
                                      8.37,  10.70, 5.76,  2.95, 7.21, 0.83};
  std::vector<int> atype = {0, 1, 1, 0, 1, 1};
  std::vector<VALUETYPE> box = {13., 0., 0., 0., 13., 0., 0., 0., 13.};
  // Same reference values as deeppot_universal_data.h.
  std::vector<VALUETYPE> expected_e = {-93.016873944029,  -185.923296645958,
                                       -185.927096544970, -93.019371018039,
                                       -185.926179995548, -185.924351901852};
  std::vector<VALUETYPE> expected_f = {
      0.006277522211,  -0.001117962774, 0.000618580445,  0.009928999655,
      0.003026035654,  -0.006941982227, 0.000667853212,  -0.002449963843,
      0.006506463508,  -0.007284129115, 0.000530662205,  -0.000028806821,
      0.000068097781,  0.006121331983,  -0.009019754602, -0.009658343745,
      -0.006110103225, 0.008865499697};
  std::vector<VALUETYPE> expected_v = {
      -0.000155238009, 0.000116605516,  -0.007869862476, 0.000465578340,
      0.008182547185,  -0.002398713212, -0.008112887338, -0.002423738425,
      0.007210716605,  -0.019203504012, 0.001724938709,  0.009909211091,
      0.001153857542,  -0.001600015103, -0.000560024090, 0.010727836276,
      -0.001034836404, -0.007973454377, -0.021517399106, -0.004064359664,
      0.004866398692,  -0.003360038617, -0.007241406162, 0.005920941051,
      0.004899151657,  0.006290788591,  -0.006478820311, 0.001921504710,
      0.001313470921,  -0.000304091236, 0.001684345981,  0.004124109256,
      -0.006396084465, -0.000701095618, -0.006356507032, 0.009818550859,
      -0.015230664587, -0.000110244376, 0.000690319396,  0.000045953023,
      -0.005726548770, 0.008769818495,  -0.000572380210, 0.008860603423,
      -0.013819348050, -0.021227082558, -0.004977781343, 0.006646239696,
      -0.005987066507, -0.002767831232, 0.003746502525,  0.007697590397,
      0.003746130152,  -0.005172634748};
  int natoms;
  double expected_tot_e;
  std::vector<VALUETYPE> expected_tot_v;

  static deepmd::DeepPot dp;

  static void SetUpTestSuite() {
#if defined(BUILD_PYTORCH) && BUILD_PT_EXPT
    dp.init("../../tests/infer/deeppot_sea.pt2");
#endif
  }

  void SetUp() override {
#if !defined(BUILD_PYTORCH) || !BUILD_PT_EXPT
    GTEST_SKIP() << "Skip because PyTorch support is not enabled.";
#endif

    natoms = expected_e.size();
    EXPECT_EQ(natoms * 3, expected_f.size());
    EXPECT_EQ(natoms * 9, expected_v.size());
    expected_tot_e = 0.;
    expected_tot_v.resize(9);
    std::fill(expected_tot_v.begin(), expected_tot_v.end(), 0.);
    for (int ii = 0; ii < natoms; ++ii) {
      expected_tot_e += expected_e[ii];
    }
    for (int ii = 0; ii < natoms; ++ii) {
      for (int dd = 0; dd < 9; ++dd) {
        expected_tot_v[dd] += expected_v[ii * 9 + dd];
      }
    }
  };

  void TearDown() override {};

  static void TearDownTestSuite() { dp = deepmd::DeepPot(); }
};

template <class VALUETYPE>
deepmd::DeepPot TestInferDeepPotAPtExpt<VALUETYPE>::dp;

TYPED_TEST_SUITE(TestInferDeepPotAPtExpt, ValueTypes);

#if defined(BUILD_PYTORCH)
template <typename Value>
class TestPtExptReciprocalNlist : public ::testing::Test {};

TYPED_TEST_SUITE(TestPtExptReciprocalNlist, ValueTypes);

TYPED_TEST(TestPtExptReciprocalNlist, PeriodicCoordinateRoundoff) {
  std::vector<TypeParam> coord{99.9, 0, 0, 0.1, 1, 0, 100.1, 1, 0, -0.1, 0, 0};
  const std::vector<std::int64_t> mapping{0, 1, 1, 0};
  EXPECT_NO_THROW(deepmd::ptexpt::check_reciprocal_nlist({{2}, {3}}, {0, 1},
                                                         mapping, coord, 2, 4));
  // A geometric mismatch above the coordinate uncertainty is still rejected.
  coord[9] = -0.11;
  EXPECT_THROW(deepmd::ptexpt::check_reciprocal_nlist({{2}, {3}}, {0, 1},
                                                      mapping, coord, 2, 4),
               deepmd::deepmd_exception);
}

TYPED_TEST(TestPtExptReciprocalNlist, PeriodicImageMultiplicity) {
  const std::vector<TypeParam> coord{0, 0, 0, 0, 1,     0,  1e-7, 1,
                                     0, 0, 2, 0, -1e-7, -1, 0};
  const std::vector<std::int64_t> mapping{0, 1, 1, 1, 0};
  EXPECT_NO_THROW(deepmd::ptexpt::check_reciprocal_nlist(
      {{0, 4}, {3, 2}}, {1, 0}, mapping, coord, 2, 5));
  EXPECT_THROW(deepmd::ptexpt::check_reciprocal_nlist({{2, 2}, {0, 4}}, {0, 1},
                                                      mapping, coord, 2, 5),
               deepmd::deepmd_exception);
  EXPECT_THROW(deepmd::ptexpt::check_reciprocal_nlist({{2, 3}, {0}}, {0, 1},
                                                      mapping, coord, 2, 5),
               deepmd::deepmd_exception);
  const std::vector<TypeParam> self{0, 0, 0, 1, 0, 0, -1, 0, 0};
  EXPECT_NO_THROW(deepmd::ptexpt::check_reciprocal_nlist(
      {{1, 2}}, {0}, {0, 0, 0}, self, 1, 3));
  EXPECT_THROW(deepmd::ptexpt::check_reciprocal_nlist({{1, 1}}, {0}, {0, 0, 0},
                                                      self, 1, 3),
               deepmd::deepmd_exception);
}

TYPED_TEST(TestPtExptReciprocalNlist, AmbiguousImagesRequireOneToOneMatching) {
  const std::vector<TypeParam> coord{0,          0, 0, 0,          0, 0,
                                     1,          0, 0, 1.000005,   0, 0,
                                     -1.0000025, 0, 0, -0.9999975, 0, 0};
  // The first forward image fits either reverse image. Only the first
  // reverse image fits the second forward image, so greedy matching fails.
  const deepmd::ptexpt::ReciprocalEdge forward[]{{0, 1, 2}, {0, 1, 3}};
  const deepmd::ptexpt::ReciprocalEdge reverse[]{{1, 0, 4}, {1, 0, 5}};
  EXPECT_TRUE(
      deepmd::ptexpt::reciprocal_images_match(forward, reverse, 2, coord));
}

TEST(TestPtExptMetadata, dpa46_global_count_preserves_the_replay_slot) {
  const std::string record = R"({
    "canonical_evaluator": "dpa46", "graph_reads_n_global": true,
    "canonical_slab": {"hops": 3, "node_bytes": 14400, "fixed_bytes": 1179648}
  })";
#ifdef DEEPMD_TEST_LMP_KOKKOS
  const auto archive = c10::make_tempfile("deepmd-pt2-");
  {
    caffe2::serialize::PyTorchStreamWriter writer(archive.name);
    writer.writeRecord("extra/metadata.json", record.data(), record.size(),
                       true);
  }
  const auto slab = LAMMPS_NS::detect_canonical_slab(archive.name);
  EXPECT_EQ(slab.hops, 3);
  EXPECT_EQ(slab.node_bytes, 14400);
  EXPECT_EQ(slab.fixed_bytes, 1179648);
#endif
  auto metadata = deepmd::ptexpt::parse_json(record);
  auto count = deepmd::ptexpt::read_global_atom_count(metadata, torch::kCPU);
  ASSERT_NE(count, nullptr);
  EXPECT_TRUE(count->required({0, 1}));

  metadata.obj_val["graph_neutral_requires_n_global"] =
      deepmd::ptexpt::parse_json("false");
  count = deepmd::ptexpt::read_global_atom_count(metadata, torch::kCPU);
  ASSERT_NE(count, nullptr);
  EXPECT_FALSE(count->required({0, 1}));
  EXPECT_TRUE(count->required({1, 1}));

  std::vector<torch::Tensor> inputs;
  count->append(inputs, torch::tensor({3}, torch::kInt64));
  const auto batch = torch::tensor({3, 5}, torch::kInt64);
  count->append(inputs, batch);
  count->set(8);
  EXPECT_EQ(inputs.at(0).item<std::int64_t>(), 8);
  EXPECT_TRUE(inputs.at(1).equal(batch));
  count->set(0);
  EXPECT_EQ(inputs.at(0).item<std::int64_t>(), 0);
}

TEST(TestPtExptMetadata, canonical_metadata_gating_and_slab_budget) {
  const auto non_canonical = deepmd::ptexpt::parse_json(R"({
    "canonical_evaluator": "dpa46",
    "canonical_requires_source_csr": true,
    "canonical_requires_reciprocal": true,
    "canonical_slab": {"hops": 3, "node_bytes": 14400, "fixed_bytes": 1179648}
  })");
  const auto off = deepmd::ptexpt::read_canonical_metadata(
      non_canonical, /*is_canonical=*/false, /*long_range=*/false);
  EXPECT_FALSE(off.requires_source_csr);
  EXPECT_FALSE(off.requires_reciprocal);
  EXPECT_FALSE(off.replicated_domain);

  // Presence of canonical_slab alone does not admit replicated domains.
  const auto generic_with_slab = deepmd::ptexpt::parse_json(R"({
    "canonical_evaluator": "graph",
    "canonical_requires_source_csr": true,
    "canonical_requires_reciprocal": false,
    "canonical_slab": {"hops": 2, "node_bytes": 4096, "fixed_bytes": 65536}
  })");
  const auto generic = deepmd::ptexpt::read_canonical_metadata(
      generic_with_slab, /*is_canonical=*/true, /*long_range=*/false);
  EXPECT_TRUE(generic.requires_source_csr);
  EXPECT_FALSE(generic.requires_reciprocal);
  EXPECT_FALSE(generic.replicated_domain);

  const auto dpa4c_meta = deepmd::ptexpt::parse_json(R"({
    "canonical_evaluator": "dpa4c",
    "canonical_requires_source_csr": false,
    "canonical_requires_reciprocal": true,
    "canonical_slab": {"hops": 2, "node_bytes": 4096, "fixed_bytes": 65536}
  })");
  const auto dpa4c = deepmd::ptexpt::read_canonical_metadata(
      dpa4c_meta, /*is_canonical=*/true, /*long_range=*/false);
  EXPECT_FALSE(dpa4c.requires_source_csr);
  EXPECT_TRUE(dpa4c.requires_reciprocal);
  EXPECT_FALSE(dpa4c.replicated_domain);

  const auto admitted_meta = deepmd::ptexpt::parse_json(R"({
    "canonical_evaluator": "dpa46",
    "canonical_requires_source_csr": true,
    "canonical_requires_reciprocal": false
  })");
  const auto short_range = deepmd::ptexpt::read_canonical_metadata(
      admitted_meta, /*is_canonical=*/true, /*long_range=*/false);
  EXPECT_TRUE(short_range.requires_source_csr);
  EXPECT_FALSE(short_range.requires_reciprocal);
  EXPECT_TRUE(short_range.replicated_domain);

  const auto long_range = deepmd::ptexpt::read_canonical_metadata(
      admitted_meta, /*is_canonical=*/true, /*long_range=*/true);
  EXPECT_TRUE(long_range.requires_source_csr);
  EXPECT_FALSE(long_range.replicated_domain);

  const auto no_source_csr = deepmd::ptexpt::parse_json(R"({
    "canonical_evaluator": "dpa46",
    "canonical_requires_source_csr": false,
    "canonical_requires_reciprocal": false
  })");
  const auto disallowed = deepmd::ptexpt::read_canonical_metadata(
      no_source_csr, /*is_canonical=*/true, /*long_range=*/false);
  EXPECT_FALSE(disallowed.requires_source_csr);
  EXPECT_FALSE(disallowed.requires_reciprocal);
  EXPECT_FALSE(disallowed.replicated_domain);
}

TEST(TestPtExptMetadata, dpa4c_global_count_defaults_neutral_without_flag) {
  const auto dpa4c = deepmd::ptexpt::parse_json(R"({
    "canonical_evaluator": "dpa4c",
    "graph_reads_n_global": true
  })");
  auto count = deepmd::ptexpt::read_global_atom_count(dpa4c, torch::kCPU);
  ASSERT_NE(count, nullptr);
  EXPECT_FALSE(count->required({0.0, 1.0}));
  EXPECT_TRUE(count->required({1.0, 1.0}));
  EXPECT_TRUE(count->required({0.0, 3.0}));

  const auto generic = deepmd::ptexpt::parse_json(R"({
    "canonical_evaluator": "graph",
    "graph_reads_n_global": true
  })");
  count = deepmd::ptexpt::read_global_atom_count(generic, torch::kCPU);
  ASSERT_NE(count, nullptr);
  EXPECT_TRUE(count->required({0.0, 1.0}));
}

TEST(TestPtExptMetadata, default_chg_spin_is_optional_when_dim_is_zero) {
  auto metadata = deepmd::ptexpt::parse_json("{}");
  auto value = deepmd::ptexpt::read_default_chg_spin(metadata, 0);
  EXPECT_TRUE(value.empty());
}

TEST(TestPtExptMetadata, default_chg_spin_is_read_when_required) {
  auto metadata =
      deepmd::ptexpt::parse_json(R"({"default_chg_spin": [0.0, 1.0]})");
  auto value = deepmd::ptexpt::read_default_chg_spin(metadata, 2);
  ASSERT_EQ(value.size(), 2);
  EXPECT_DOUBLE_EQ(value[0], 0.0);
  EXPECT_DOUBLE_EQ(value[1], 1.0);
}

TEST(TestPtExptMetadata, default_chg_spin_missing_throws) {
  auto metadata = deepmd::ptexpt::parse_json("{}");
  EXPECT_THROW(deepmd::ptexpt::read_default_chg_spin(metadata, 2),
               deepmd::deepmd_exception);
}

TEST(TestPtExptMetadata, default_chg_spin_length_mismatch_throws) {
  auto metadata = deepmd::ptexpt::parse_json(R"({"default_chg_spin": [0.0]})");
  EXPECT_THROW(deepmd::ptexpt::read_default_chg_spin(metadata, 2),
               deepmd::deepmd_exception);
}

// A compressed archive reports width zero at load and names its width only
// once the charge-state fold is read, so the ranges are read twice. The first
// read must yield nothing rather than judge the count it cannot yet know.
TEST(TestPtExptMetadata, chg_spin_table_ranges_await_a_known_width) {
  auto metadata = deepmd::ptexpt::parse_json(
      R"({"chg_spin_table_ranges": [[-100, 100], [0, 100]]})");
  EXPECT_TRUE(deepmd::ptexpt::read_chg_spin_table_ranges(metadata, 0).empty());
}

TEST(TestPtExptMetadata, chg_spin_table_ranges_are_read_per_value) {
  auto metadata = deepmd::ptexpt::parse_json(
      R"({"chg_spin_table_ranges": [[-100, 100], [0, 100]]})");
  auto ranges = deepmd::ptexpt::read_chg_spin_table_ranges(metadata, 2);
  ASSERT_EQ(ranges.size(), 2);
  EXPECT_DOUBLE_EQ(ranges[0].first, -100.0);
  EXPECT_DOUBLE_EQ(ranges[0].second, 100.0);
  EXPECT_DOUBLE_EQ(ranges[1].first, 0.0);
  EXPECT_DOUBLE_EQ(ranges[1].second, 100.0);
}

TEST(TestPtExptMetadata, chg_spin_table_ranges_are_optional) {
  auto metadata = deepmd::ptexpt::parse_json("{}");
  EXPECT_TRUE(deepmd::ptexpt::read_chg_spin_table_ranges(metadata, 2).empty());
}

// One range per value is the only count that lines the domain check up with
// the values it guards.
TEST(TestPtExptMetadata, chg_spin_table_ranges_count_mismatch_throws) {
  auto too_few =
      deepmd::ptexpt::parse_json(R"({"chg_spin_table_ranges": [[-100, 100]]})");
  EXPECT_THROW(deepmd::ptexpt::read_chg_spin_table_ranges(too_few, 2),
               deepmd::deepmd_exception);

  auto too_many = deepmd::ptexpt::parse_json(
      R"({"chg_spin_table_ranges": [[-100, 100], [0, 100], [0, 4]]})");
  EXPECT_THROW(deepmd::ptexpt::read_chg_spin_table_ranges(too_many, 2),
               deepmd::deepmd_exception);
}
#endif

TYPED_TEST(TestInferDeepPotAPtExpt, cpu_build_nlist) {
  using VALUETYPE = TypeParam;
  std::vector<VALUETYPE>& coord = this->coord;
  std::vector<int>& atype = this->atype;
  std::vector<VALUETYPE>& box = this->box;
  std::vector<VALUETYPE>& expected_f = this->expected_f;
  int& natoms = this->natoms;
  double& expected_tot_e = this->expected_tot_e;
  std::vector<VALUETYPE>& expected_tot_v = this->expected_tot_v;
  deepmd::DeepPot& dp = this->dp;
  EXPECT_FALSE(dp.supports_device_edge_inference());
  EXPECT_FALSE(dp.uses_canonical_graph_inference());
  double ener;
  std::vector<VALUETYPE> force, virial;
  dp.compute(ener, force, virial, coord, atype, box);

  EXPECT_EQ(force.size(), natoms * 3);
  EXPECT_EQ(virial.size(), 9);

  EXPECT_LT(fabs(ener - expected_tot_e), EPSILON);
  for (int ii = 0; ii < natoms * 3; ++ii) {
    EXPECT_LT(fabs(force[ii] - expected_f[ii]), EPSILON);
  }
  for (int ii = 0; ii < 3 * 3; ++ii) {
    EXPECT_LT(fabs(virial[ii] - expected_tot_v[ii]), EPSILON);
  }
}

TYPED_TEST(TestInferDeepPotAPtExpt, cpu_build_nlist_numfv) {
  using VALUETYPE = TypeParam;
  std::vector<VALUETYPE>& coord = this->coord;
  std::vector<int>& atype = this->atype;
  std::vector<VALUETYPE>& box = this->box;
  deepmd::DeepPot& dp = this->dp;
  class MyModel : public EnergyModelTest<VALUETYPE> {
    deepmd::DeepPot& mydp;
    const std::vector<int> atype;

   public:
    MyModel(deepmd::DeepPot& dp_, const std::vector<int>& atype_)
        : mydp(dp_), atype(atype_) {};
    virtual void compute(double& ener,
                         std::vector<VALUETYPE>& force,
                         std::vector<VALUETYPE>& virial,
                         const std::vector<VALUETYPE>& coord,
                         const std::vector<VALUETYPE>& box) {
      mydp.compute(ener, force, virial, coord, atype, box);
    }
  };
  MyModel model(dp, atype);
  model.test_f(coord, box);
  model.test_v(coord, box);
  std::vector<VALUETYPE> box_(box);
  box_[1] -= 0.4;
  model.test_f(coord, box_);
  model.test_v(coord, box_);
  box_[2] += 0.5;
  model.test_f(coord, box_);
  model.test_v(coord, box_);
  box_[4] += 0.2;
  model.test_f(coord, box_);
  model.test_v(coord, box_);
  box_[3] -= 0.3;
  model.test_f(coord, box_);
  model.test_v(coord, box_);
  box_[6] -= 0.7;
  model.test_f(coord, box_);
  model.test_v(coord, box_);
  box_[7] += 0.6;
  model.test_f(coord, box_);
  model.test_v(coord, box_);
}

TYPED_TEST(TestInferDeepPotAPtExpt, cpu_lmp_nlist) {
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

  double ener;
  std::vector<VALUETYPE> force_, virial;
  dp.compute(ener, force_, virial, coord_cpy, atype_cpy, box, nall - nloc,
             inlist, 0);
  std::vector<VALUETYPE> force;
  _fold_back<VALUETYPE>(force, force_, mapping, nloc, nall, 3);

  EXPECT_EQ(force.size(), natoms * 3);
  EXPECT_EQ(virial.size(), 9);

  EXPECT_LT(fabs(ener - expected_tot_e), EPSILON);
  for (int ii = 0; ii < natoms * 3; ++ii) {
    EXPECT_LT(fabs(force[ii] - expected_f[ii]), EPSILON);
  }
  for (int ii = 0; ii < 3 * 3; ++ii) {
    EXPECT_LT(fabs(virial[ii] - expected_tot_v[ii]), EPSILON);
  }

  ener = 0.;
  std::fill(force_.begin(), force_.end(), 0.0);
  std::fill(virial.begin(), virial.end(), 0.0);
  dp.compute(ener, force_, virial, coord_cpy, atype_cpy, box, nall - nloc,
             inlist, 1);
  _fold_back<VALUETYPE>(force, force_, mapping, nloc, nall, 3);

  EXPECT_EQ(force.size(), natoms * 3);
  EXPECT_EQ(virial.size(), 9);

  EXPECT_LT(fabs(ener - expected_tot_e), EPSILON);
  for (int ii = 0; ii < natoms * 3; ++ii) {
    EXPECT_LT(fabs(force[ii] - expected_f[ii]), EPSILON);
  }
  for (int ii = 0; ii < 3 * 3; ++ii) {
    EXPECT_LT(fabs(virial[ii] - expected_tot_v[ii]), EPSILON);
  }
}

TYPED_TEST(TestInferDeepPotAPtExpt, cpu_lmp_nlist_atomic) {
  using VALUETYPE = TypeParam;
  std::vector<VALUETYPE>& coord = this->coord;
  std::vector<int>& atype = this->atype;
  std::vector<VALUETYPE>& box = this->box;
  std::vector<VALUETYPE>& expected_e = this->expected_e;
  std::vector<VALUETYPE>& expected_f = this->expected_f;
  std::vector<VALUETYPE>& expected_v = this->expected_v;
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
  double ener;
  std::vector<VALUETYPE> force_, atom_ener_, atom_vir_, virial;
  std::vector<VALUETYPE> force, atom_ener, atom_vir;
  ASSERT_GT(nall, nloc);
  atom_ener_.assign(nall, 1);
  dp.compute(ener, force_, virial, atom_ener_, atom_vir_, coord_cpy, atype_cpy,
             box, nall - nloc, inlist, 0);
  ASSERT_EQ(atom_ener_.size(), nall);
  for (int i = nloc; i < nall; ++i) {
    EXPECT_EQ(atom_ener_[i], 0);
  }
  ASSERT_EQ(force_.size(), nall * 3);
  ASSERT_EQ(atom_vir_.size(), nall * 9);
  _fold_back<VALUETYPE>(force, force_, mapping, nloc, nall, 3);
  _fold_back<VALUETYPE>(atom_ener, atom_ener_, mapping, nloc, nall, 1);
  _fold_back<VALUETYPE>(atom_vir, atom_vir_, mapping, nloc, nall, 9);

  EXPECT_EQ(force.size(), natoms * 3);
  EXPECT_EQ(virial.size(), 9);
  EXPECT_EQ(atom_ener.size(), natoms);
  EXPECT_EQ(atom_vir.size(), natoms * 9);

  EXPECT_LT(fabs(ener - expected_tot_e), EPSILON);
  for (int ii = 0; ii < natoms * 3; ++ii) {
    EXPECT_LT(fabs(force[ii] - expected_f[ii]), EPSILON);
  }
  for (int ii = 0; ii < 3 * 3; ++ii) {
    EXPECT_LT(fabs(virial[ii] - expected_tot_v[ii]), EPSILON);
  }
  for (int ii = 0; ii < natoms; ++ii) {
    EXPECT_LT(fabs(atom_ener[ii] - expected_e[ii]), EPSILON);
  }
  for (int ii = 0; ii < natoms * 9; ++ii) {
    EXPECT_LT(fabs(atom_vir[ii] - expected_v[ii]), EPSILON);
  }

  // Remove one owner and its images without changing the external list size.
  for (int i = 0; i < nall; ++i) {
    if (mapping[i] == 0) {
      atype_cpy[i] = -1;
    }
  }
  dp.compute(ener, force_, virial, atom_ener_, atom_vir_, coord_cpy, atype_cpy,
             box, nall - nloc, inlist, 0);
  ASSERT_EQ(force_.size(), nall * 3);
  ASSERT_EQ(atom_ener_.size(), nall);
  ASSERT_EQ(atom_vir_.size(), nall * 9);
  _fold_back(force, force_, mapping, nloc, nall, 3);
  _fold_back(atom_ener, atom_ener_, mapping, nloc, nall, 1);
  _fold_back(atom_vir, atom_vir_, mapping, nloc, nall, 9);
  dp.compute(ener, force_, virial, atom_ener_, atom_vir_,
             std::vector<VALUETYPE>(coord.begin() + 3, coord.end()),
             std::vector<int>(atype.begin() + 1, atype.end()), box);
  check_removed_atom(force, force_, 3);
  check_removed_atom(atom_ener, atom_ener_, 1);
  check_removed_atom(atom_vir, atom_vir_, 9);
}

TYPED_TEST(TestInferDeepPotAPtExpt, cpu_lmp_nlist_2rc) {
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
                          atype, box, rc * 2);
  int nall = coord_cpy.size() / 3;
  std::vector<int> ilist(nloc), numneigh(nloc);
  std::vector<int*> firstneigh(nloc);
  deepmd::InputNlist inlist(nloc, &ilist[0], &numneigh[0], &firstneigh[0]);
  convert_nlist(inlist, nlist_data);

  double ener;
  std::vector<VALUETYPE> force_(nall * 3, 0.0), virial(9, 0.0);
  dp.compute(ener, force_, virial, coord_cpy, atype_cpy, box, nall - nloc,
             inlist, 0);
  std::vector<VALUETYPE> force;
  _fold_back<VALUETYPE>(force, force_, mapping, nloc, nall, 3);

  EXPECT_EQ(force.size(), natoms * 3);
  EXPECT_EQ(virial.size(), 9);

  EXPECT_LT(fabs(ener - expected_tot_e), EPSILON);
  for (int ii = 0; ii < natoms * 3; ++ii) {
    EXPECT_LT(fabs(force[ii] - expected_f[ii]), EPSILON);
  }
  for (int ii = 0; ii < 3 * 3; ++ii) {
    EXPECT_LT(fabs(virial[ii] - expected_tot_v[ii]), EPSILON);
  }
}

TYPED_TEST(TestInferDeepPotAPtExpt, cpu_lmp_nlist_skin_below_model_width) {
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
  std::vector<std::vector<int> > nlist_wide;
  _build_nlist<VALUETYPE>(nlist_wide, coord_cpy, atype_cpy, mapping, coord,
                          atype, box, rc * 2);

  const double rc2 = static_cast<double>(rc) * static_cast<double>(rc);
  bool has_skin_neighbor = false;
  std::vector<std::vector<int> > nlist_skin(nlist_wide.size());
  for (size_t ii = 0; ii < nlist_wide.size(); ++ii) {
    bool added_skin_neighbor = false;
    for (const int jj : nlist_wide[ii]) {
      const double dx = static_cast<double>(coord_cpy[jj * 3]) -
                        static_cast<double>(coord_cpy[ii * 3]);
      const double dy = static_cast<double>(coord_cpy[jj * 3 + 1]) -
                        static_cast<double>(coord_cpy[ii * 3 + 1]);
      const double dz = static_cast<double>(coord_cpy[jj * 3 + 2]) -
                        static_cast<double>(coord_cpy[ii * 3 + 2]);
      const double rr = dx * dx + dy * dy + dz * dz;
      if (rr <= rc2) {
        nlist_skin[ii].push_back(jj);
      } else if (!added_skin_neighbor) {
        nlist_skin[ii].push_back(jj);
        added_skin_neighbor = true;
        has_skin_neighbor = true;
      }
    }
  }
  ASSERT_TRUE(has_skin_neighbor);

  int nall = coord_cpy.size() / 3;
  std::vector<int> ilist(nloc), numneigh(nloc);
  std::vector<int*> firstneigh(nloc);
  deepmd::InputNlist inlist(nloc, &ilist[0], &numneigh[0], &firstneigh[0]);
  convert_nlist(inlist, nlist_skin);

  double ener;
  std::vector<VALUETYPE> force_(nall * 3, 0.0), virial(9, 0.0);
  dp.compute(ener, force_, virial, coord_cpy, atype_cpy, box, nall - nloc,
             inlist, 0);
  std::vector<VALUETYPE> force;
  _fold_back<VALUETYPE>(force, force_, mapping, nloc, nall, 3);

  EXPECT_EQ(force.size(), natoms * 3);
  EXPECT_EQ(virial.size(), 9);

  EXPECT_LT(fabs(ener - expected_tot_e), EPSILON);
  for (int ii = 0; ii < natoms * 3; ++ii) {
    EXPECT_LT(fabs(force[ii] - expected_f[ii]), EPSILON);
  }
  for (int ii = 0; ii < 3 * 3; ++ii) {
    EXPECT_LT(fabs(virial[ii] - expected_tot_v[ii]), EPSILON);
  }
}

TYPED_TEST(TestInferDeepPotAPtExpt, cpu_lmp_nlist_oversized) {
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
  // Pad with extra -1 entries and shuffle to create oversized nlist
  std::vector<std::vector<int> > nlist_oversized;
  _pad_shuffle_nlist(nlist_oversized, nlist_data, 200);
  int nall = coord_cpy.size() / 3;
  std::vector<int> ilist(nloc), numneigh(nloc);
  std::vector<int*> firstneigh(nloc);
  deepmd::InputNlist inlist(nloc, &ilist[0], &numneigh[0], &firstneigh[0]);
  convert_nlist(inlist, nlist_oversized);

  double ener;
  std::vector<VALUETYPE> force_(nall * 3, 0.0), virial(9, 0.0);
  dp.compute(ener, force_, virial, coord_cpy, atype_cpy, box, nall - nloc,
             inlist, 0);
  std::vector<VALUETYPE> force;
  _fold_back<VALUETYPE>(force, force_, mapping, nloc, nall, 3);

  EXPECT_EQ(force.size(), natoms * 3);
  EXPECT_EQ(virial.size(), 9);

  EXPECT_LT(fabs(ener - expected_tot_e), EPSILON);
  for (int ii = 0; ii < natoms * 3; ++ii) {
    EXPECT_LT(fabs(force[ii] - expected_f[ii]), EPSILON);
  }
  for (int ii = 0; ii < 3 * 3; ++ii) {
    EXPECT_LT(fabs(virial[ii] - expected_tot_v[ii]), EPSILON);
  }
}

// Sanity check for the oversized-nlist test above: the Python counterpart
// asserts that naïvely truncating the shuffled nlist (without distance
// sorting) produces a DIFFERENT prediction, proving that the shuffle did
// move real neighbors past the sum(sel) boundary.  The C++ API always
// sorts on-device, so we verify the equivalent property by truncating the
// shuffled nlist to a single column: with the shuffle ratio (~5 real
// entries out of 205), almost every row ends up holding a -1, and the
// model's prediction must deviate from the reference on at least one of
// {energy, force, virial}.  If every prediction still matches the
// reference within EPSILON, the shuffle is not meaningful and the
// oversized test above is a tautology.
TYPED_TEST(TestInferDeepPotAPtExpt, cpu_lmp_nlist_oversized_shuffle_sanity) {
  using VALUETYPE = TypeParam;
  std::vector<VALUETYPE>& coord = this->coord;
  std::vector<int>& atype = this->atype;
  std::vector<VALUETYPE>& box = this->box;
  std::vector<VALUETYPE>& expected_f = this->expected_f;
  std::vector<VALUETYPE>& expected_tot_v = this->expected_tot_v;
  int& natoms = this->natoms;
  double& expected_tot_e = this->expected_tot_e;
  deepmd::DeepPot& dp = this->dp;
  float rc = dp.cutoff();
  int nloc = coord.size() / 3;
  std::vector<VALUETYPE> coord_cpy;
  std::vector<int> atype_cpy, mapping;
  std::vector<std::vector<int> > nlist_data;
  _build_nlist<VALUETYPE>(nlist_data, coord_cpy, atype_cpy, mapping, coord,
                          atype, box, rc);
  std::vector<std::vector<int> > nlist_oversized;
  _pad_shuffle_nlist(nlist_oversized, nlist_data, 200);
  for (auto& row : nlist_oversized) {
    row.resize(1);
  }
  int nall = coord_cpy.size() / 3;
  std::vector<int> ilist(nloc), numneigh(nloc);
  std::vector<int*> firstneigh(nloc);
  deepmd::InputNlist inlist(nloc, &ilist[0], &numneigh[0], &firstneigh[0]);
  convert_nlist(inlist, nlist_oversized);

  double ener;
  std::vector<VALUETYPE> force_(nall * 3, 0.0), virial(9, 0.0);
  dp.compute(ener, force_, virial, coord_cpy, atype_cpy, box, nall - nloc,
             inlist, 0);
  std::vector<VALUETYPE> force;
  _fold_back<VALUETYPE>(force, force_, mapping, nloc, nall, 3);

  // Threshold for the negative-direction check is intentionally separate
  // from EPSILON.  EPSILON is a numerical-precision tolerance for positive
  // assertions ("model matches reference"); here we want a physical-signal
  // tolerance ("broken model produces a meaningful deviation").  1e-3 is
  // 100x below the smallest expected force magnitude (~1e-1) and well
  // above the float precision noise floor (~1e-5), so it cleanly
  // distinguishes "actually broken" from "noise".
  static constexpr double SANITY_MIN_DEV = 1e-3;
  bool any_deviates = fabs(ener - expected_tot_e) > SANITY_MIN_DEV;
  for (int ii = 0; ii < natoms * 3 && !any_deviates; ++ii) {
    any_deviates = fabs(force[ii] - expected_f[ii]) > SANITY_MIN_DEV;
  }
  for (int ii = 0; ii < 9 && !any_deviates; ++ii) {
    any_deviates = fabs(virial[ii] - expected_tot_v[ii]) > SANITY_MIN_DEV;
  }
  EXPECT_TRUE(any_deviates)
      << "Every prediction (energy/force/virial) stayed within "
         "SANITY_MIN_DEV after single-column truncation of the shuffled "
         "oversized nlist — the shuffle appears to have kept real neighbors "
         "at the front.  The oversized test above may be a tautology; "
         "increase n_extra in _pad_shuffle_nlist.";
}

// Edge case: a subdomain whose every local atom has zero neighbors within
// cutoff (e.g. under aggressive spatial partitioning on a small/sparse
// subdomain, or at the start of a simulation before atoms settle in).
// The C++ side builds an InputNlist with empty rows, which feeds
// `createNlistTensor` with min_nnei=sum(sel); the compiled .pt2 graph must
// then run cleanly on an all-`-1` nlist and produce a sensible (finite,
// interaction-free) result.  Verifies both that the code path doesn't
// crash and that the forces/virial collapse to zero (no interactions).
TYPED_TEST(TestInferDeepPotAPtExpt, cpu_lmp_nlist_empty_subdomain) {
  using VALUETYPE = TypeParam;
  std::vector<VALUETYPE>& coord = this->coord;
  std::vector<int>& atype = this->atype;
  std::vector<VALUETYPE>& box = this->box;
  int& natoms = this->natoms;
  deepmd::DeepPot& dp = this->dp;

  // Pass coord/atype as-is; the model sees them, but `dp.compute` only
  // uses the provided InputNlist for neighbor information.
  int nall = natoms;
  std::vector<std::vector<int> > nlist_data(natoms);  // every row empty
  std::vector<int> ilist(natoms), numneigh(natoms);
  std::vector<int*> firstneigh(natoms);
  deepmd::InputNlist inlist(natoms, &ilist[0], &numneigh[0], &firstneigh[0]);
  convert_nlist(inlist, nlist_data);

  double ener;
  std::vector<VALUETYPE> force(nall * 3, 0.0), virial(9, 0.0);
  // Must not throw: zero-neighbor input is legal and expected under some
  // spatial-partitioning configurations.
  ASSERT_NO_THROW(
      dp.compute(ener, force, virial, coord, atype, box, 0, inlist, 0));
  EXPECT_EQ(force.size(), natoms * 3);
  EXPECT_EQ(virial.size(), 9);
  EXPECT_TRUE(std::isfinite(ener));
  // With no neighbors, interaction forces and virial must be exactly zero
  // (the descriptor sees only -1 entries, so pair contributions vanish).
  for (int ii = 0; ii < natoms * 3; ++ii) {
    EXPECT_TRUE(std::isfinite(force[ii]));
    EXPECT_LT(fabs(force[ii]), EPSILON);
  }
  for (int ii = 0; ii < 9; ++ii) {
    EXPECT_TRUE(std::isfinite(virial[ii]));
    EXPECT_LT(fabs(virial[ii]), EPSILON);
  }
}

TYPED_TEST(TestInferDeepPotAPtExpt, cpu_lmp_nlist_type_sel) {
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

  // add vir atoms
  int nvir = 2;
  std::vector<VALUETYPE> coord_vir(nvir * 3);
  std::vector<int> atype_vir(nvir, 2);
  for (int ii = 0; ii < nvir * 3; ++ii) {
    coord_vir[ii] = coord[ii];
  }
  coord.insert(coord.begin(), coord_vir.begin(), coord_vir.end());
  atype.insert(atype.begin(), atype_vir.begin(), atype_vir.end());
  natoms += nvir;
  std::vector<VALUETYPE> expected_f_vir(nvir * 3, 0.0);
  expected_f.insert(expected_f.begin(), expected_f_vir.begin(),
                    expected_f_vir.end());

  // build nlist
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

  // dp compute
  double ener;
  std::vector<VALUETYPE> force_(nall * 3, 0.0), virial(9, 0.0);
  dp.compute(ener, force_, virial, coord_cpy, atype_cpy, box, nall - nloc,
             inlist, 0);
  // fold back
  std::vector<VALUETYPE> force;
  _fold_back<VALUETYPE>(force, force_, mapping, nloc, nall, 3);

  EXPECT_EQ(force.size(), natoms * 3);
  EXPECT_EQ(virial.size(), 9);

  EXPECT_LT(fabs(ener - expected_tot_e), EPSILON);
  for (int ii = 0; ii < natoms * 3; ++ii) {
    EXPECT_LT(fabs(force[ii] - expected_f[ii]), EPSILON);
  }
  for (int ii = 0; ii < 3 * 3; ++ii) {
    EXPECT_LT(fabs(virial[ii] - expected_tot_v[ii]), EPSILON);
  }
}

TYPED_TEST(TestInferDeepPotAPtExpt, print_summary) {
  deepmd::DeepPot& dp = this->dp;
  dp.print_summary("");
}

// `deeppot_sea_no_atomic_virial.pt2` is a copy of deeppot_sea.pt2 with
// the do_atomic_virial=false flag patched into its metadata.json.
// Calling compute() with atomic=true on this model must throw before
// any tensors are allocated.
TYPED_TEST(TestInferDeepPotAPtExpt, cpu_atomic_throws_when_disabled) {
  using VALUETYPE = TypeParam;
  deepmd::DeepPot dp_no_av;
  ASSERT_NO_THROW(
      dp_no_av.init("../../tests/infer/deeppot_sea_no_atomic_virial.pt2"));

  std::vector<VALUETYPE>& coord = this->coord;
  std::vector<int>& atype = this->atype;
  std::vector<VALUETYPE>& box = this->box;
  int& natoms = this->natoms;

  // Build an LMP-style nlist so we exercise the nlist-overload of
  // compute(); the no-nlist overload has the same guard but is
  // covered by symmetry.
  float rc = dp_no_av.cutoff();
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

  double ener;
  std::vector<VALUETYPE> force(nall * 3, 0.0), virial(9, 0.0), atom_ener,
      atom_vir;
  // atomic=true => guard must trip and throw deepmd_exception.
  EXPECT_THROW(
      dp_no_av.compute(ener, force, virial, atom_ener, atom_vir, coord_cpy,
                       atype_cpy, box, nall - nloc, inlist, 0),
      deepmd::deepmd_exception);
  // atomic=false on the same model must work normally (sanity check
  // that the guard fires only when actually requested).
  EXPECT_NO_THROW(dp_no_av.compute(ener, force, virial, coord_cpy, atype_cpy,
                                   box, nall - nloc, inlist, 0));
}

template <class VALUETYPE>
class TestInferDeepPotAPtExptNoPbc : public ::testing::Test {
 protected:
  std::vector<VALUETYPE> coord = {12.83, 2.56, 2.18, 12.09, 2.87, 2.74,
                                  00.25, 3.32, 1.68, 3.36,  3.00, 1.81,
                                  3.51,  2.51, 2.60, 4.27,  3.22, 1.56};
  std::vector<VALUETYPE> coord_alt = {10.06, 5.71,  11.16, 9.07, 1.22, 12.68,
                                      9.89,  10.22, 1.67,  5.86, 4.82, 12.05,
                                      8.37,  10.70, 5.76,  2.95, 7.21, 0.83};
  std::vector<int> atype = {0, 1, 1, 0, 1, 1};
  std::vector<VALUETYPE> box = {};
  // Same NoPBC reference values as deeppot_universal_data.h.
  std::vector<VALUETYPE> expected_e = {-93.003304908874,  -185.915806542480,
                                       -185.928116717624, -93.017934934346,
                                       -185.924393412278, -185.923906740801};
  std::vector<VALUETYPE> expected_f = {
      0.000868182637,  -0.000363698132, -0.000657003077, -0.000868182637,
      0.000363698132,  0.000657003077,  0.007932614680,  -0.001003609844,
      0.000737731722,  -0.003883788858, 0.000686896282,  -0.000578400682,
      0.004064895086,  0.006115547962,  -0.008747097814, -0.008113720908,
      -0.005798834400, 0.008587766774};
  std::vector<VALUETYPE> expected_v = {
      0.007762485364,  -0.003251851977, -0.005874313248, -0.003251851977,
      0.001362262315,  0.002460860955,  -0.005874313248, 0.002460860955,
      0.004445426242,  -0.007120030212, 0.002982715359,  0.005388130971,
      0.002982715359,  -0.001249515894, -0.002257190002, 0.005388130971,
      -0.002257190002, -0.004077504519, -0.015805863589, 0.001952684835,
      -0.001522876482, 0.001796574704,  -0.000358803950, 0.000369710813,
      -0.001108943040, 0.000332585300,  -0.000395481309, 0.008873525623,
      0.001919112114,  -0.001486235522, 0.002002929532,  0.004222469272,
      -0.006517211126, -0.001656192522, -0.006501210045, 0.010118622295,
      -0.006548889778, -0.000465126991, 0.001002876603,  0.000240398734,
      -0.005794489784, 0.008940685179,  -0.000121727685, 0.008931999051,
      -0.013852797563, -0.017962955675, -0.004645050453, 0.006214692837,
      -0.005278283465, -0.002662692758, 0.003618275905,  0.007095320684,
      0.003648086464,  -0.005023397513};
  int natoms;
  double expected_tot_e;
  std::vector<VALUETYPE> expected_tot_v;

  static deepmd::DeepPot dp;

  static void SetUpTestSuite() {
#if defined(BUILD_PYTORCH) && BUILD_PT_EXPT
    dp.init("../../tests/infer/deeppot_sea.pt2");
#endif
  }

  void SetUp() override {
#if !defined(BUILD_PYTORCH) || !BUILD_PT_EXPT
    GTEST_SKIP() << "Skip because PyTorch support is not enabled.";
#endif

    natoms = expected_e.size();
    EXPECT_EQ(natoms * 3, expected_f.size());
    EXPECT_EQ(natoms * 9, expected_v.size());
    expected_tot_e = 0.;
    expected_tot_v.resize(9);
    std::fill(expected_tot_v.begin(), expected_tot_v.end(), 0.);
    for (int ii = 0; ii < natoms; ++ii) {
      expected_tot_e += expected_e[ii];
    }
    for (int ii = 0; ii < natoms; ++ii) {
      for (int dd = 0; dd < 9; ++dd) {
        expected_tot_v[dd] += expected_v[ii * 9 + dd];
      }
    }
  };

  void TearDown() override {};

  static void TearDownTestSuite() { dp = deepmd::DeepPot(); }
};

template <class VALUETYPE>
deepmd::DeepPot TestInferDeepPotAPtExptNoPbc<VALUETYPE>::dp;

TYPED_TEST_SUITE(TestInferDeepPotAPtExptNoPbc, ValueTypes);

TYPED_TEST(TestInferDeepPotAPtExptNoPbc, cpu_build_nlist) {
  using VALUETYPE = TypeParam;
  std::vector<VALUETYPE>& coord = this->coord;
  std::vector<int>& atype = this->atype;
  std::vector<VALUETYPE>& box = this->box;
  std::vector<VALUETYPE>& expected_f = this->expected_f;
  int& natoms = this->natoms;
  double& expected_tot_e = this->expected_tot_e;
  std::vector<VALUETYPE>& expected_tot_v = this->expected_tot_v;
  deepmd::DeepPot& dp = this->dp;
  double ener;
  std::vector<VALUETYPE> force, virial;
  dp.compute(ener, force, virial, coord, atype, box);

  EXPECT_EQ(force.size(), natoms * 3);
  EXPECT_EQ(virial.size(), 9);

  EXPECT_LT(fabs(ener - expected_tot_e), EPSILON);
  for (int ii = 0; ii < natoms * 3; ++ii) {
    EXPECT_LT(fabs(force[ii] - expected_f[ii]), EPSILON);
  }
  for (int ii = 0; ii < 3 * 3; ++ii) {
    EXPECT_LT(fabs(virial[ii] - expected_tot_v[ii]), EPSILON);
  }
}

// Multi-frame PBC test via compute_mixed_type
TYPED_TEST(TestInferDeepPotAPtExpt, cpu_build_nlist_nframes) {
  using VALUETYPE = TypeParam;
  std::vector<VALUETYPE>& coord = this->coord;
  std::vector<VALUETYPE>& coord_alt = this->coord_alt;
  std::vector<int>& atype = this->atype;
  std::vector<VALUETYPE>& box = this->box;
  std::vector<VALUETYPE>& expected_f = this->expected_f;
  int& natoms = this->natoms;
  double& expected_tot_e = this->expected_tot_e;
  std::vector<VALUETYPE>& expected_tot_v = this->expected_tot_v;
  deepmd::DeepPot& dp = this->dp;

  int nframes = 2;
  // Frame 0: original coords.  Frame 1: alternative coords (coord_alt).
  std::vector<VALUETYPE> coord_2f(coord);
  coord_2f.insert(coord_2f.end(), coord_alt.begin(), coord_alt.end());
  std::vector<int> atype_2f(atype);
  atype_2f.insert(atype_2f.end(), atype.begin(), atype.end());
  std::vector<VALUETYPE> box_2f(box);
  box_2f.insert(box_2f.end(), box.begin(), box.end());

  std::vector<double> ener;
  std::vector<VALUETYPE> force, virial;
  dp.compute_mixed_type(ener, force, virial, nframes, coord_2f, atype_2f,
                        box_2f);

  EXPECT_EQ(ener.size(), nframes);
  EXPECT_EQ(force.size(), nframes * natoms * 3);
  EXPECT_EQ(virial.size(), nframes * 9);

  // Frame 0 should match reference
  EXPECT_LT(fabs(ener[0] - expected_tot_e), EPSILON);
  for (int ii = 0; ii < natoms * 3; ++ii) {
    EXPECT_LT(fabs(force[ii] - expected_f[ii]), EPSILON);
  }
  // Frame 1 should be different (perturbed coords)
  EXPECT_GT(fabs(ener[1] - ener[0]), 1e-10);
}

// Multi-frame NoPBC test via compute_mixed_type
TYPED_TEST(TestInferDeepPotAPtExptNoPbc, cpu_build_nlist_nframes) {
  using VALUETYPE = TypeParam;
  std::vector<VALUETYPE>& coord = this->coord;
  std::vector<int>& atype = this->atype;
  std::vector<VALUETYPE>& coord_alt = this->coord_alt;
  std::vector<VALUETYPE>& box = this->box;  // empty
  std::vector<VALUETYPE>& expected_f = this->expected_f;
  int& natoms = this->natoms;
  double& expected_tot_e = this->expected_tot_e;
  std::vector<VALUETYPE>& expected_tot_v = this->expected_tot_v;
  deepmd::DeepPot& dp = this->dp;

  int nframes = 2;
  std::vector<VALUETYPE> coord_2f(coord);
  coord_2f.insert(coord_2f.end(), coord_alt.begin(), coord_alt.end());
  std::vector<int> atype_2f(atype);
  atype_2f.insert(atype_2f.end(), atype.begin(), atype.end());

  std::vector<double> ener;
  std::vector<VALUETYPE> force, virial;
  dp.compute_mixed_type(ener, force, virial, nframes, coord_2f, atype_2f, box);

  EXPECT_EQ(ener.size(), nframes);
  EXPECT_EQ(force.size(), nframes * natoms * 3);
  EXPECT_EQ(virial.size(), nframes * 9);

  // Frame 0 should match reference
  EXPECT_LT(fabs(ener[0] - expected_tot_e), EPSILON);
  for (int ii = 0; ii < natoms * 3; ++ii) {
    EXPECT_LT(fabs(force[ii] - expected_f[ii]), EPSILON);
  }
  // Frame 1 should be different (perturbed coords)
  EXPECT_GT(fabs(ener[1] - ener[0]), 1e-10);
}

// ========== Parser / metadata coverage tests ==========

TEST(TestDeepPotPTExptParser, load_nonexistent_file) {
#if !defined(BUILD_PYTORCH) || !BUILD_PT_EXPT
  GTEST_SKIP() << "Skip because PyTorch support is not enabled.";
#endif
  deepmd::DeepPot dp;
  EXPECT_THROW(dp.init("nonexistent_model.pt2"), deepmd::deepmd_exception);
}

TEST(TestDeepPotPTExptParser, load_invalid_zip) {
#if !defined(BUILD_PYTORCH) || !BUILD_PT_EXPT
  GTEST_SKIP() << "Skip because PyTorch support is not enabled.";
#endif
  std::string tmpfile = "test_invalid.pt2";
  {
    std::ofstream ofs(tmpfile, std::ios::binary);
    ASSERT_TRUE(ofs.is_open()) << "Failed to create temp file";
    ofs << "not a zip file at all";
  }
  deepmd::DeepPot dp;
  EXPECT_THROW(dp.init(tmpfile), deepmd::deepmd_exception);
  std::remove(tmpfile.c_str());
}

TEST(TestDeepPotPTExptParser, load_tiny_file) {
#if !defined(BUILD_PYTORCH) || !BUILD_PT_EXPT
  GTEST_SKIP() << "Skip because PyTorch support is not enabled.";
#endif
  std::string tmpfile = "test_tiny.pt2";
  {
    std::ofstream ofs(tmpfile, std::ios::binary);
    ASSERT_TRUE(ofs.is_open()) << "Failed to create temp file";
    ofs << "abc";
  }
  deepmd::DeepPot dp;
  EXPECT_THROW(dp.init(tmpfile), deepmd::deepmd_exception);
  std::remove(tmpfile.c_str());
}

// JSON parser type-coverage via fparam model
template <class VALUETYPE>
class TestDeepPotPTExptJsonTypes : public ::testing::Test {
 protected:
  static deepmd::DeepPot dp;
  static void SetUpTestSuite() {
#if defined(BUILD_PYTORCH) && BUILD_PT_EXPT
    dp.init("../../tests/infer/fparam_aparam.pt2");
#endif
  }
  void SetUp() override {
#if !defined(BUILD_PYTORCH) || !BUILD_PT_EXPT
    GTEST_SKIP() << "Skip because PyTorch support is not enabled.";
#endif
  };
  void TearDown() override {};

  static void TearDownTestSuite() { dp = deepmd::DeepPot(); }
};

template <class VALUETYPE>
deepmd::DeepPot TestDeepPotPTExptJsonTypes<VALUETYPE>::dp;

TYPED_TEST_SUITE(TestDeepPotPTExptJsonTypes, ValueTypes);

TYPED_TEST(TestDeepPotPTExptJsonTypes, integer_fields) {
  EXPECT_EQ(this->dp.dim_fparam(), 1);
  EXPECT_EQ(this->dp.dim_aparam(), 1);
}

TYPED_TEST(TestDeepPotPTExptJsonTypes, boolean_field) {
  EXPECT_FALSE(this->dp.has_default_fparam());
}

TYPED_TEST(TestDeepPotPTExptJsonTypes, string_array) {
  std::string type_map;
  this->dp.get_type_map(type_map);
  EXPECT_FALSE(type_map.empty());
}

TYPED_TEST(TestDeepPotPTExptJsonTypes, float_field) {
  EXPECT_GT(this->dp.cutoff(), 0.0);
  EXPECT_LT(this->dp.cutoff(), 100.0);
}

// Default fparam model — tests JSON parsing of boolean true + float array
template <class VALUETYPE>
class TestDeepPotPTExptJsonDefaults : public ::testing::Test {
 protected:
  static deepmd::DeepPot dp;
  static void SetUpTestSuite() {
#if defined(BUILD_PYTORCH) && BUILD_PT_EXPT
    dp.init("../../tests/infer/fparam_aparam_default.pt2");
#endif
  }
  void SetUp() override {
#if !defined(BUILD_PYTORCH) || !BUILD_PT_EXPT
    GTEST_SKIP() << "Skip because PyTorch support is not enabled.";
#endif
  };
  void TearDown() override {};

  static void TearDownTestSuite() { dp = deepmd::DeepPot(); }
};

template <class VALUETYPE>
deepmd::DeepPot TestDeepPotPTExptJsonDefaults<VALUETYPE>::dp;

TYPED_TEST_SUITE(TestDeepPotPTExptJsonDefaults, ValueTypes);

TYPED_TEST(TestDeepPotPTExptJsonDefaults, boolean_true) {
  EXPECT_TRUE(this->dp.has_default_fparam());
}

TYPED_TEST(TestDeepPotPTExptJsonDefaults, default_fparam_parsed) {
  EXPECT_EQ(this->dp.dim_fparam(), 1);
  EXPECT_TRUE(this->dp.has_default_fparam());
}
