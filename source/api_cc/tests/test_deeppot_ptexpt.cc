// SPDX-License-Identifier: LGPL-3.0-or-later
// Test C++ inference for pt_expt (.pt2) backend.
// The SE-A cases use the shared periodic and nonperiodic references.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <vector>

#include "../src/pt_expt/commonPTExpt.h"
#include "../src/pt_expt/hostPTExpt.h"
#include "../src/pt_expt/rankedPTExpt.h"
#include "DeepPot.h"
#include "DeepPotPTExpt.h"
#include "deeppot_multiframe_test_common.h"
#include "deeppot_universal_test_common.h"
#include "neighbor_list.h"
#include "pt2_metadata.h"
#include "ptexpt_test_utils.h"

template <class VALUETYPE>
class TestInferDeepPotAPtExpt : public ::testing::Test {
 protected:
  const deepmd_test::DeepPotRef& ref = deepmd_test::sea_deeppot_ref();
  std::vector<VALUETYPE> coord = deepmd_test::universal::cast_values<VALUETYPE>(
      deepmd_test::deeppot_coord());
  std::vector<int> atype = deepmd_test::deeppot_atype();
  std::vector<VALUETYPE> box = deepmd_test::universal::cast_values<VALUETYPE>(
      deepmd_test::deeppot_box());
  int natoms = static_cast<int>(atype.size());

  static deepmd::DeepPot dp;

  static void SetUpTestSuite() { dp.init("../../tests/infer/deeppot_sea.pt2"); }

  static void TearDownTestSuite() { dp = deepmd::DeepPot(); }
};

template <class VALUETYPE>
deepmd::DeepPot TestInferDeepPotAPtExpt<VALUETYPE>::dp;

TYPED_TEST_SUITE(TestInferDeepPotAPtExpt, ValueTypes);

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

namespace {
deepmd::ptexpt::JsonValue bounded_program_metadata() {
  return deepmd::ptexpt::JsonValue::parse(R"({
    "lower_input_kind": "graph", "bounded_neighbors": true, "is_spin": false,
    "ntypes": 2, "rcut": 6.0, "dim_chg_spin": 0, "do_atomic_virial": false,
    "has_message_passing": true, "has_comm_artifact": false,
    "graph_main_halo": false, "graph_source_csr": false,
    "graph_reads_owner": true, "graph_selection_limit": 4,
    "graph_edge_dtype": "float32", "graph_coord_dtype": "float64",
    "graph_reads_displacements": true, "graph_reads_sources": false,
    "graph_reads_coord": false
  })");
}
}  // namespace

TEST(TestPtExptNeighborList, RankedPeriodicImages) {
  // The cutoff reaches a second image layer but rounds below the period
  // in float32. Each center sees two self images and three of its neighbor.
  const double period = 1. + 1.e-8;
  const double cutoff = 1. + 3.e-8;
  const std::vector<double> coord{0., 0., 0., 1., 0., 0.};
  const std::vector<double> box{period, 0., 0., 0., 2., 0., 0., 0., 2.};
  deepmd::ptexpt::StandaloneFrame frame(coord, {0, 0}, box, 1, cutoff,
                                        /*ranked=*/true);
  auto metadata = bounded_program_metadata();
  metadata["ntypes"] = 1;
  metadata["rcut"] = cutoff;
  metadata["graph_selection_limit"] = 3;
  const deepmd::ptexpt::ProgramMetadata program(metadata);
  const deepmd::ptexpt::RankedGraph model{program, {}};
  const auto [index, images] = model.upload(frame.skin(), torch::kCPU);
  ASSERT_EQ(images.numel(), 10);
  const auto graph = model.assemble(
      index, images, deepmd::ptexpt::cartesian_tensor(frame.coord, torch::kCPU),
      deepmd::ptexpt::type_tensor(frame.types, frame.owned, torch::kCPU),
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

TEST(TestPtExptNeighborList, RankedCoordinates) {
  auto metadata = bounded_program_metadata();
  metadata["rcut"] = 1.;
  const deepmd::ptexpt::ProgramMetadata program(metadata);
  const deepmd::ptexpt::RankedGraph model{program, {}};
  const auto build = [&](deepmd::ptexpt::StandaloneFrame& frame) {
    return model.standalone(
        frame, deepmd::ptexpt::cartesian_tensor(frame.coord, torch::kCPU),
        torch::kCPU);
  };

  // Both self images lie exactly at the inclusive cutoff.
  const std::vector<double> origin{0, 0, 0};
  const std::vector<double> box{1, 0, 0, 0, 3, 0, 0, 0, 3};
  deepmd::ptexpt::StandaloneFrame periodic(origin, {0}, box, 2, program.rcut,
                                           program.bounded);
  const auto images = build(periodic).edge_vec.select(1, 0);
  ASSERT_EQ(images.numel(), 2);
  EXPECT_EQ(images.sum().item<float>(), 0.f);
  EXPECT_EQ(images.abs().sum().item<float>(), 2.f);

  // A nonperiodic search may translate the origin for binning. At model
  // precision this translation changes the rounded endpoint difference.
  const std::vector<double> coord{0.123456, 0, 0, 0.500001, 0, 0};
  deepmd::ptexpt::StandaloneFrame cluster(coord, {0, 1}, {}, 2, program.rcut,
                                          program.bounded);
  const auto graph = build(cluster);
  EXPECT_TRUE(
      graph.centers.equal(torch::tensor(coord, torch::kFloat64).view({2, 3})));
  const auto dx = static_cast<float>(coord[3]) - static_cast<float>(coord[0]);
  EXPECT_TRUE(graph.edge_vec.select(1, 0).equal(torch::tensor({dx, -dx})));
}

TEST(TestPtExptMetadata, global_count_preserves_the_replay_slot) {
  const auto archive = deepmd_test::canonical_metadata_archive();
  deepmd::ptexpt::ArchiveReader reader(archive.name);
  auto metadata = deepmd::ptexpt::read_metadata(reader);
  auto count = deepmd::ptexpt::read_global_atom_count(metadata, torch::kCPU);
  ASSERT_NE(count, nullptr);
  EXPECT_TRUE(count->required({0, 1}));

  metadata["graph_neutral_requires_n_global"] = false;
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

TEST(TestPtExptMetadata, program_inputs_require_explicit_fields) {
  using deepmd::ptexpt::ProgramMetadata;
  auto metadata = bounded_program_metadata();
  const ProgramMetadata program(metadata);
  EXPECT_EQ(program.kind, "graph");
  EXPECT_EQ(program.spin_scheme, deepmd::ptexpt::SpinScheme::None);
  EXPECT_TRUE(program.bounded);
  EXPECT_TRUE(program.reads_owner);
  EXPECT_TRUE(program.edge_fp32);
  EXPECT_FALSE(program.coord_fp32);
  EXPECT_EQ(program.selection_limit, 4);
  EXPECT_TRUE(program.reads_displacements);
  EXPECT_FALSE(program.reads_sources);
  for (const auto& field : metadata.items()) {
    SCOPED_TRACE(field.key());
    auto missing = metadata;
    missing.erase(field.key());
    EXPECT_THROW(ProgramMetadata{missing}, deepmd::deepmd_exception);
  }
  metadata["bounded_neighbors"] = false;
  EXPECT_THROW(ProgramMetadata{metadata}, deepmd::deepmd_exception);
  metadata["bounded_neighbors"] = true;
  metadata["rcut"] = -0.5;
  EXPECT_THROW(ProgramMetadata{metadata}, deepmd::deepmd_exception);
  metadata["rcut"] = 6.0;
  metadata["do_atomic_virial"] = 0;
  EXPECT_THROW(ProgramMetadata{metadata}, deepmd::deepmd_exception);
  metadata["do_atomic_virial"] = false;
  metadata["graph_source_csr"] = true;
  EXPECT_THROW(ProgramMetadata{metadata}, deepmd::deepmd_exception);
  metadata["graph_source_csr"] = false;
  metadata["full_neighbor_list"] = true;
  EXPECT_THROW(ProgramMetadata{metadata}, deepmd::deepmd_exception);
  metadata["full_neighbor_list"] = false;
  metadata["lower_input_kind"] = "unknown";
  EXPECT_THROW(ProgramMetadata{metadata}, deepmd::deepmd_exception);
  metadata["lower_input_kind"] = "nlist";
  EXPECT_THROW(ProgramMetadata{metadata}, deepmd::deepmd_exception);
}

TEST(TestPtExptMetadata, spin_sites_are_independent_of_input_layout) {
  using deepmd::ptexpt::ProgramMetadata;
  using deepmd::ptexpt::SpinScheme;
  auto metadata = bounded_program_metadata();
  metadata["is_spin"] = true;
  metadata["graph_reads_sources"] = true;
  EXPECT_THROW(ProgramMetadata{metadata}, deepmd::deepmd_exception);
  metadata["spin_scheme"] = "native";
  EXPECT_EQ(ProgramMetadata(metadata).spin_scheme, SpinScheme::Native);
  metadata["virtual_scale"] = {0.314, 0.0};
  EXPECT_THROW(ProgramMetadata{metadata}, deepmd::deepmd_exception);
  metadata.erase("spin_scheme");
  EXPECT_THROW(ProgramMetadata{metadata}, deepmd::deepmd_exception);
  metadata["spin_scheme"] = "deepspin";
  EXPECT_EQ(ProgramMetadata(metadata).spin_scheme, SpinScheme::Virtual);
  metadata["graph_reads_displacements"] = false;
  EXPECT_THROW(ProgramMetadata{metadata}, deepmd::deepmd_exception);
  metadata["graph_reads_displacements"] = true;
  metadata["virtual_scale"] = {0.314};
  EXPECT_THROW(ProgramMetadata{metadata}, deepmd::deepmd_exception);
  metadata.erase("virtual_scale");
  EXPECT_THROW(ProgramMetadata{metadata}, deepmd::deepmd_exception);
}

TEST(TestPtExptMetadata, canonical_metadata_gating_and_slab_budget) {
  using deepmd::ptexpt::ProgramMetadata;
  auto metadata = deepmd::ptexpt::JsonValue::parse(R"({
    "lower_input_kind": "graph", "graph_edge_dtype": "float32",
    "is_spin": false, "ntypes": 2, "rcut": 6.0, "bounded_neighbors": false,
    "has_message_passing": true, "has_comm_artifact": false,
    "do_atomic_virial": true, "dim_chg_spin": 0, "graph_reads_owner": false,
    "graph_main_halo": false, "graph_source_csr": false,
    "canonical_index_dtype": "auto", "canonical_index_storage": "byte_words",
    "canonical_requires_source_csr": true,
    "canonical_requires_reciprocal": false, "canonical_has_long_range": false,
    "graph_replicated_domain": true,
    "canonical_slab": {"hops": 3, "node_bytes": 14400, "fixed_bytes": 1179648}
  })");
  const ProgramMetadata graph(metadata);
  EXPECT_FALSE(graph.bounded);
  EXPECT_FALSE(graph.source_csr);
  EXPECT_FALSE(graph.reciprocal);
  EXPECT_FALSE(graph.replicated_domain);
  EXPECT_FALSE(graph.main_halo);
  EXPECT_TRUE(graph.has_message_passing);

  metadata["lower_input_kind"] = "dpa_canonical";
  metadata["graph_replicated_domain"] = false;
  metadata["graph_main_halo"] = true;
  const ProgramMetadata canonical(metadata);
  EXPECT_TRUE(canonical.main_halo);
  EXPECT_TRUE(canonical.source_csr);
  EXPECT_FALSE(canonical.reciprocal);
  EXPECT_FALSE(canonical.replicated_domain);

  metadata["has_comm_artifact"] = true;
  EXPECT_THROW(ProgramMetadata{metadata}, deepmd::deepmd_exception);
  metadata["has_comm_artifact"] = false;
  metadata["canonical_evaluator"] = "graph";
  metadata["graph_replicated_domain"] = true;
  EXPECT_THROW(ProgramMetadata{metadata}, deepmd::deepmd_exception);
  metadata["graph_reads_n_global"] = true;
  EXPECT_TRUE(ProgramMetadata(metadata).replicated_domain);
  metadata["canonical_has_long_range"] = true;
  EXPECT_THROW(ProgramMetadata{metadata}, deepmd::deepmd_exception);
  metadata["canonical_has_long_range"] = false;
  metadata["canonical_requires_source_csr"] = false;
  metadata["canonical_requires_reciprocal"] = true;
  EXPECT_THROW(ProgramMetadata{metadata}, deepmd::deepmd_exception);
  metadata["graph_replicated_domain"] = false;
  const ProgramMetadata reciprocal(metadata);
  EXPECT_FALSE(reciprocal.source_csr);
  EXPECT_TRUE(reciprocal.reciprocal);
  EXPECT_FALSE(reciprocal.replicated_domain);
  metadata.erase("graph_main_halo");
  EXPECT_THROW(ProgramMetadata{metadata}, deepmd::deepmd_exception);
}

TEST(TestPtExptMetadata, global_count_requires_explicit_neutral_policy) {
  auto metadata = deepmd::ptexpt::JsonValue::parse(R"({
    "canonical_evaluator": "dpa4c",
    "graph_reads_n_global": true,
    "graph_neutral_requires_n_global": false
  })");
  auto count = deepmd::ptexpt::read_global_atom_count(metadata, torch::kCPU);
  ASSERT_NE(count, nullptr);
  EXPECT_FALSE(count->required({0.0, 1.0}));
  EXPECT_TRUE(count->required({1.0, 1.0}));
  EXPECT_TRUE(count->required({0.0, 3.0}));

  metadata.erase("graph_neutral_requires_n_global");
  EXPECT_THROW(deepmd::ptexpt::read_global_atom_count(metadata, torch::kCPU),
               deepmd::deepmd_exception);
  metadata.erase("graph_reads_n_global");
  EXPECT_EQ(deepmd::ptexpt::read_global_atom_count(metadata, torch::kCPU),
            nullptr);
}

TEST(TestPtExptMetadata, default_chg_spin_is_optional_when_dim_is_zero) {
  auto metadata = deepmd::ptexpt::JsonValue::parse("{}");
  auto value = deepmd::ptexpt::read_default_chg_spin(metadata, 0);
  EXPECT_TRUE(value.empty());
}

TEST(TestPtExptMetadata, default_chg_spin_is_read_when_required) {
  auto metadata =
      deepmd::ptexpt::JsonValue::parse(R"({"default_chg_spin": [0.0, 1.0]})");
  auto value = deepmd::ptexpt::read_default_chg_spin(metadata, 2);
  ASSERT_EQ(value.size(), 2);
  EXPECT_DOUBLE_EQ(value[0], 0.0);
  EXPECT_DOUBLE_EQ(value[1], 1.0);
}

TEST(TestPtExptMetadata, default_chg_spin_missing_throws) {
  auto metadata = deepmd::ptexpt::JsonValue::parse("{}");
  EXPECT_THROW(deepmd::ptexpt::read_default_chg_spin(metadata, 2),
               deepmd::deepmd_exception);
}

TEST(TestPtExptMetadata, default_chg_spin_length_mismatch_throws) {
  auto metadata =
      deepmd::ptexpt::JsonValue::parse(R"({"default_chg_spin": [0.0]})");
  EXPECT_THROW(deepmd::ptexpt::read_default_chg_spin(metadata, 2),
               deepmd::deepmd_exception);
}

// A folded condition takes its width from the default state of its rebuild.
TEST(TestPtExptMetadata, chg_spin_table_ranges_await_a_known_width) {
  auto metadata = deepmd::ptexpt::JsonValue::parse(
      R"({"chg_spin_table_ranges": [[-100, 100], [0, 100]]})");
  EXPECT_TRUE(deepmd::ptexpt::read_chg_spin_table_ranges(metadata, 0).empty());
}

TEST(TestPtExptMetadata, chg_spin_table_ranges_are_read_per_value) {
  auto metadata = deepmd::ptexpt::JsonValue::parse(
      R"({"chg_spin_table_ranges": [[-100, 100], [0, 100]]})");
  auto ranges = deepmd::ptexpt::read_chg_spin_table_ranges(metadata, 2);
  ASSERT_EQ(ranges.size(), 2);
  EXPECT_DOUBLE_EQ(ranges[0].first, -100.0);
  EXPECT_DOUBLE_EQ(ranges[0].second, 100.0);
  EXPECT_DOUBLE_EQ(ranges[1].first, 0.0);
  EXPECT_DOUBLE_EQ(ranges[1].second, 100.0);
}

TEST(TestPtExptMetadata, chg_spin_table_ranges_are_optional) {
  auto metadata = deepmd::ptexpt::JsonValue::parse("{}");
  EXPECT_TRUE(deepmd::ptexpt::read_chg_spin_table_ranges(metadata, 2).empty());
}

// One range per value is the only count that lines the domain check up with
// the values it guards.
TEST(TestPtExptMetadata, chg_spin_table_ranges_count_mismatch_throws) {
  auto too_few = deepmd::ptexpt::JsonValue::parse(
      R"({"chg_spin_table_ranges": [[-100, 100]]})");
  EXPECT_THROW(deepmd::ptexpt::read_chg_spin_table_ranges(too_few, 2),
               deepmd::deepmd_exception);

  auto too_many = deepmd::ptexpt::JsonValue::parse(
      R"({"chg_spin_table_ranges": [[-100, 100], [0, 100], [0, 4]]})");
  EXPECT_THROW(deepmd::ptexpt::read_chg_spin_table_ranges(too_many, 2),
               deepmd::deepmd_exception);
}

TYPED_TEST(TestInferDeepPotAPtExpt, cpu_lmp_nlist_atomic) {
  using VALUETYPE = TypeParam;
  std::vector<VALUETYPE>& coord = this->coord;
  std::vector<int>& atype = this->atype;
  std::vector<VALUETYPE>& box = this->box;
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
  // The caller reduces periodic-image derivatives to their owners.
  const auto nonzero = [](VALUETYPE v) { return std::abs(v) > EPSILON; };
  EXPECT_TRUE(std::any_of(force_.begin() + nloc * 3, force_.end(), nonzero));
  EXPECT_TRUE(
      std::any_of(atom_vir_.begin() + nloc * 9, atom_vir_.end(), nonzero));
  _fold_back<VALUETYPE>(force, force_, mapping, nloc, nall, 3);
  _fold_back<VALUETYPE>(atom_ener, atom_ener_, mapping, nloc, nall, 1);
  _fold_back<VALUETYPE>(atom_vir, atom_vir_, mapping, nloc, nall, 9);

  deepmd_test::universal::expect_atomic_reference(
      ener, force, virial, atom_ener, atom_vir, this->ref, EPSILON);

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
  double live_energy;
  std::vector<VALUETYPE> live_virial;
  dp.compute(live_energy, force_, live_virial, atom_ener_, atom_vir_,
             std::vector<VALUETYPE>(coord.begin() + 3, coord.end()),
             std::vector<int>(atype.begin() + 1, atype.end()), box);
  check_filtered_totals(ener, virial, live_energy, live_virial);
  check_removed_atom(force, force_, 3);
  check_removed_atom(atom_ener, atom_ener_, 1);
  check_removed_atom(atom_vir, atom_vir_, 9);
}

TYPED_TEST(TestInferDeepPotAPtExpt, cpu_lmp_nlist_oversized) {
  using VALUETYPE = TypeParam;
  std::vector<VALUETYPE>& coord = this->coord;
  std::vector<int>& atype = this->atype;
  std::vector<VALUETYPE>& box = this->box;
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

  deepmd_test::universal::expect_reference(ener, force, virial, this->ref,
                                           EPSILON);

  // The shuffled rows must actually move interactions beyond the first slot.
  for (auto& row : nlist_oversized) {
    row.resize(1);
  }
  convert_nlist(inlist, nlist_oversized);
  dp.compute(ener, force_, virial, coord_cpy, atype_cpy, box, nall - nloc,
             inlist, 0);
  _fold_back(force, force_, mapping, nloc, nall, 3);
  const auto total_v = deepmd_test::total_virial(this->ref);
  bool differs = fabs(ener - deepmd_test::total_energy(this->ref)) > 1e-3;
  for (std::size_t i = 0; i < this->ref.force.size(); ++i) {
    differs |= fabs(force.at(i) - this->ref.force[i]) > 1e-3;
  }
  for (std::size_t i = 0; i < total_v.size(); ++i) {
    differs |= fabs(virial.at(i) - total_v[i]) > 1e-3;
  }
  EXPECT_TRUE(differs);
}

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
  // Isolated atoms have no interaction forces or virial.
  for (int ii = 0; ii < natoms * 3; ++ii) {
    EXPECT_TRUE(std::isfinite(force[ii]));
    EXPECT_LT(fabs(force[ii]), EPSILON);
  }
  for (int ii = 0; ii < 9; ++ii) {
    EXPECT_TRUE(std::isfinite(virial[ii]));
    EXPECT_LT(fabs(virial[ii]), EPSILON);
  }

  // Omitting every center has the same meaning as explicit empty rows.
  double isolated;
  std::vector<VALUETYPE> isolated_force, isolated_virial;
  dp.compute(isolated, isolated_force, isolated_virial, coord, atype, box, 0,
             deepmd::InputNlist{}, 0);
  EXPECT_NEAR(ener, isolated, EPSILON);
  EXPECT_EQ(force, isolated_force);
  EXPECT_EQ(virial, isolated_virial);

  // A partition containing only images contributes no isolated-atom bias.
  std::vector<VALUETYPE> atom_energy, atom_virial;
  for (int ago : {0, 1}) {
    dp.compute(ener, force, virial, atom_energy, atom_virial, coord, atype, box,
               nall, deepmd::InputNlist{}, ago);
    EXPECT_EQ(ener, 0);
    EXPECT_EQ(force, std::vector<VALUETYPE>(3 * nall, 0));
    EXPECT_EQ(virial, std::vector<VALUETYPE>(9, 0));
    EXPECT_EQ(atom_energy, std::vector<VALUETYPE>(nall, 0));
    EXPECT_EQ(atom_virial, std::vector<VALUETYPE>(9 * nall, 0));
  }
}

// A program exported without atomic virial must reject atomic requests.
TYPED_TEST(TestInferDeepPotAPtExpt, cpu_atomic_throws_when_disabled) {
  using VALUETYPE = TypeParam;
  deepmd::DeepPot dp_no_av;
  ASSERT_NO_THROW(
      dp_no_av.init("../../tests/infer/deeppot_sea_no_atomic_virial.pt2"));

  std::vector<VALUETYPE>& coord = this->coord;
  std::vector<int>& atype = this->atype;
  std::vector<VALUETYPE>& box = this->box;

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

TYPED_TEST(TestInferDeepPotAPtExpt, cpu_build_nlist_nframes) {
  using namespace deepmd_test::multiframe;
  const std::vector<double> second = {10.06, 5.71,  11.16, 9.07, 1.22, 12.68,
                                      9.89,  10.22, 1.67,  5.86, 4.82, 12.05,
                                      8.37,  10.70, 5.76,  2.95, 7.21, 0.83};
  auto other_types = this->atype;
  other_types.back() = 0;
  const auto coord =
      join(this->coord, deepmd_test::universal::cast_values<TypeParam>(second));
  const auto types = join(this->atype, other_types);
  auto cell = deepmd_test::deeppot_box();
  for (const auto* ref : {&this->ref, &deepmd_test::sea_deeppot_no_pbc_ref()}) {
    SCOPED_TRACE(cell.empty() ? "nonperiodic" : "periodic");
    deepmd_test::DeepPotRef other;
    double energy;
    std::vector<double> virial;
    this->dp.compute(energy, other.force, virial, other.atomic_energy,
                     other.atomic_virial, second, other_types, cell);
    EXPECT_GT(std::abs(energy - deepmd_test::total_energy(*ref)), 1e-10);

    const auto box = deepmd_test::universal::cast_values<TypeParam>(cell);
    Results<TypeParam> out;
    this->dp.compute_mixed_type(out.energy, out.force, out.virial, 2, coord,
                                types, join(box, box));
    out.check(*ref, other, false);
    cell.clear();
  }
}

TEST(TestDeepPotPTExptParser, load_nonexistent_file) {
  deepmd::DeepPot dp;
  EXPECT_THROW(dp.init("nonexistent_model.pt2"), deepmd::deepmd_exception);
}

TEST(TestDeepPotPTExptParser, load_invalid_zip) {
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
