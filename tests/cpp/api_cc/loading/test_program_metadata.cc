// SPDX-License-Identifier: LGPL-3.0-or-later
#include <c10/util/tempfile.h>
#include <caffe2/serialize/inline_container.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "program_metadata.h"
#include "session/conditioning.h"

TEST(TestMetadata, global_count_preserves_the_replay_slot) {
  using deepmd::runtime::GlobalAtomCount;
  using deepmd::runtime::ProgramMetadata;
  auto metadata = deepmd_test::bounded_program_metadata();
  EXPECT_FALSE(ProgramMetadata(metadata).neutral_requires_count.has_value());
  metadata["graph_reads_n_global"] = true;
  EXPECT_THROW(ProgramMetadata{metadata}, deepmd::deepmd_exception);
  metadata["graph_neutral_requires_n_global"] = true;
  const ProgramMetadata neutral(metadata);
  ASSERT_TRUE(neutral.neutral_requires_count.has_value());
  GlobalAtomCount required(torch::kCPU, *neutral.neutral_requires_count);
  EXPECT_TRUE(required.required({0, 1}));

  metadata["graph_neutral_requires_n_global"] = false;
  const ProgramMetadata charged(metadata);
  ASSERT_TRUE(charged.neutral_requires_count.has_value());
  GlobalAtomCount count(torch::kCPU, *charged.neutral_requires_count);
  EXPECT_FALSE(count.required({0, 1}));
  EXPECT_TRUE(count.required({1, 1}));
  EXPECT_TRUE(count.required({0, 3}));

  std::vector<torch::Tensor> inputs;
  count.append(inputs, torch::tensor({3}, torch::kInt64));
  const auto batch = torch::tensor({3, 5}, torch::kInt64);
  count.append(inputs, batch);
  count.set(8);
  EXPECT_EQ(inputs.at(0).item<std::int64_t>(), 8);
  EXPECT_TRUE(inputs.at(1).equal(batch));
  count.set(0);
  EXPECT_EQ(inputs.at(0).item<std::int64_t>(), 0);
}

TEST(TestMetadata, program_inputs_require_explicit_fields) {
  using deepmd::runtime::ProgramMetadata;
  auto metadata = deepmd_test::bounded_program_metadata();
  const ProgramMetadata program(metadata);
  EXPECT_FALSE(program.cuda);
  EXPECT_FALSE(program.canonical);
  EXPECT_EQ(program.type_map, "O H");
  EXPECT_EQ(program.spin_scheme, deepmd::runtime::SpinScheme::None);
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
  metadata["program_layout"]["device"] = "other";
  EXPECT_THROW(ProgramMetadata{metadata}, deepmd::deepmd_exception);
  metadata["program_layout"]["device"] = "cpu";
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

TEST(TestMetadata, spin_sites_are_independent_of_input_layout) {
  using deepmd::runtime::ProgramMetadata;
  using deepmd::runtime::SpinScheme;
  auto metadata = deepmd_test::bounded_program_metadata();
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

TEST(TestMetadata, canonical_metadata_gating_and_slab_budget) {
  using deepmd::runtime::ProgramMetadata;
  const std::string record = R"({
    "program_layout": {"device": "cuda"}, "type_map": ["O", "H"],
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
  })";
  const auto archive = c10::make_tempfile("deepmd-pt2-");
  {
    caffe2::serialize::PyTorchStreamWriter writer(archive.name);
    writer.writeRecord("extra/metadata.json", record.data(), record.size(),
                       true);
  }
  deepmd::runtime::ArchiveReader reader(archive.name);
  auto metadata = deepmd::runtime::read_metadata(reader);
  const ProgramMetadata graph(metadata);
  EXPECT_FALSE(graph.bounded);
  EXPECT_FALSE(graph.source_csr);
  EXPECT_FALSE(graph.reciprocal);
  EXPECT_FALSE(graph.replicated_domain);
  EXPECT_EQ(graph.slab.hops, 0);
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
  EXPECT_EQ(canonical.slab.hops, 0);

  metadata["has_comm_artifact"] = true;
  EXPECT_THROW(ProgramMetadata{metadata}, deepmd::deepmd_exception);
  metadata["has_comm_artifact"] = false;
  metadata["canonical_evaluator"] = "graph";
  metadata["graph_replicated_domain"] = true;
  EXPECT_THROW(ProgramMetadata{metadata}, deepmd::deepmd_exception);
  metadata["graph_reads_n_global"] = true;
  metadata["graph_neutral_requires_n_global"] = false;
  const ProgramMetadata replicated(metadata);
  EXPECT_TRUE(replicated.cuda);
  EXPECT_TRUE(replicated.replicated_domain);
  EXPECT_EQ(replicated.slab.hops, 3);
  EXPECT_EQ(replicated.slab.node_bytes, 14400);
  EXPECT_EQ(replicated.slab.fixed_bytes, 1179648);
  auto invalid = metadata;
  invalid["canonical_slab"]["node_bytes"] = 0u;
  EXPECT_EQ(ProgramMetadata(invalid).slab.hops, 0);
  invalid["canonical_slab"]["node_bytes"] = UINT64_MAX;
  EXPECT_EQ(ProgramMetadata(invalid).slab.hops, 0);
  invalid.erase("canonical_slab");
  EXPECT_EQ(ProgramMetadata(invalid).slab.hops, 0);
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

TEST(TestMetadata, default_chg_spin_is_optional_when_dim_is_zero) {
  auto metadata = deepmd::runtime::JsonValue::parse("{}");
  auto value = deepmd::runtime::read_default_chg_spin(metadata, 0);
  EXPECT_TRUE(value.empty());
}

TEST(TestMetadata, default_chg_spin_is_read_when_required) {
  auto metadata =
      deepmd::runtime::JsonValue::parse(R"({"default_chg_spin": [0.0, 1.0]})");
  auto value = deepmd::runtime::read_default_chg_spin(metadata, 2);
  ASSERT_EQ(value.size(), 2);
  EXPECT_DOUBLE_EQ(value[0], 0.0);
  EXPECT_DOUBLE_EQ(value[1], 1.0);
}

TEST(TestMetadata, default_chg_spin_missing_throws) {
  auto metadata = deepmd::runtime::JsonValue::parse("{}");
  EXPECT_THROW(deepmd::runtime::read_default_chg_spin(metadata, 2),
               deepmd::deepmd_exception);
}

TEST(TestMetadata, default_chg_spin_length_mismatch_throws) {
  auto metadata =
      deepmd::runtime::JsonValue::parse(R"({"default_chg_spin": [0.0]})");
  EXPECT_THROW(deepmd::runtime::read_default_chg_spin(metadata, 2),
               deepmd::deepmd_exception);
}

// A folded condition takes its width from the default state of its rebuild.
TEST(TestMetadata, chg_spin_table_ranges_await_a_known_width) {
  auto metadata = deepmd::runtime::JsonValue::parse(
      R"({"chg_spin_table_ranges": [[-100, 100], [0, 100]]})");
  EXPECT_TRUE(deepmd::runtime::read_chg_spin_table_ranges(metadata, 0).empty());
}

TEST(TestMetadata, chg_spin_table_ranges_are_read_per_value) {
  auto metadata = deepmd::runtime::JsonValue::parse(
      R"({"chg_spin_table_ranges": [[-100, 100], [0, 100]]})");
  auto ranges = deepmd::runtime::read_chg_spin_table_ranges(metadata, 2);
  ASSERT_EQ(ranges.size(), 2);
  EXPECT_DOUBLE_EQ(ranges[0].first, -100.0);
  EXPECT_DOUBLE_EQ(ranges[0].second, 100.0);
  EXPECT_DOUBLE_EQ(ranges[1].first, 0.0);
  EXPECT_DOUBLE_EQ(ranges[1].second, 100.0);
}

TEST(TestMetadata, chg_spin_table_ranges_are_optional) {
  auto metadata = deepmd::runtime::JsonValue::parse("{}");
  EXPECT_TRUE(deepmd::runtime::read_chg_spin_table_ranges(metadata, 2).empty());
}

// One range per value is the only count that lines the domain check up with
// the values it guards.
TEST(TestMetadata, chg_spin_table_ranges_count_mismatch_throws) {
  auto too_few = deepmd::runtime::JsonValue::parse(
      R"({"chg_spin_table_ranges": [[-100, 100]]})");
  EXPECT_THROW(deepmd::runtime::read_chg_spin_table_ranges(too_few, 2),
               deepmd::deepmd_exception);

  auto too_many = deepmd::runtime::JsonValue::parse(
      R"({"chg_spin_table_ranges": [[-100, 100], [0, 100], [0, 4]]})");
  EXPECT_THROW(deepmd::runtime::read_chg_spin_table_ranges(too_many, 2),
               deepmd::deepmd_exception);
}
