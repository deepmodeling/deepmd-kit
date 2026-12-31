// SPDX-License-Identifier: LGPL-3.0-or-later
#include <caffe2/serialize/inline_container.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "common.h"
#include "file_sample.h"
#include "program_metadata.h"
#include "session/archive.h"
#include "session/conditioning.h"

namespace {
using deepmd::runtime::ArchiveReader;
using deepmd::runtime::JsonValue;
using deepmd::runtime::PackageFile;
using deepmd::runtime::ProgramMetadata;
using deepmd_test::FileSample;

void expect_invalid(const JsonValue& valid, const JsonValue& changes) {
  SCOPED_TRACE(changes.dump());
  auto candidate = valid;
  candidate.merge_patch(changes);
  EXPECT_THROW(ProgramMetadata{candidate}, deepmd::deepmd_exception);
}
}  // namespace

TEST(TestMetadata, global_count_preserves_the_replay_slot) {
  using deepmd::runtime::GlobalAtomCount;
  auto metadata = deepmd_test::bounded_program_metadata();
  EXPECT_FALSE(ProgramMetadata(metadata).neutral_requires_count.has_value());
  expect_invalid(metadata, {{"graph_reads_n_global", true}});
  metadata["graph_reads_n_global"] = true;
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
  count.append(inputs);
  count.set(8);
  EXPECT_EQ(inputs.at(0).item<std::int64_t>(), 8);
  count.set(0);
  EXPECT_EQ(inputs.at(0).item<std::int64_t>(), 0);
}

TEST(TestMetadata, program_inputs_require_explicit_fields) {
  const auto metadata = deepmd_test::bounded_program_metadata();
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
  expect_invalid(metadata, {{"program_layout", {{"device", "other"}}}});
  expect_invalid(metadata, {{"bounded_neighbors", false}});
  expect_invalid(metadata, {{"rcut", -0.5}});
  expect_invalid(metadata, {{"do_atomic_virial", 0}});
  expect_invalid(metadata, {{"graph_source_csr", true}});
  expect_invalid(metadata, {{"full_neighbor_list", true}});
  expect_invalid(metadata, {{"lower_input_kind", "unknown"}});
  expect_invalid(metadata, {{"lower_input_kind", "nlist"}});
}

TEST(TestMetadata, program_slots_match_graph_inputs) {
  deepmd::runtime::PackageArchive package(DP_TEST_MODELS
                                          "/deeppot_dpa3_mpi.pt2");
  auto record = package.metadata;
  const ProgramMetadata model(record);
  model.check_layout(record, "program_layout");
  model.check_layout(record, "comm_layout");
  auto& main = record.at("program_layout").at("inputs");
  auto& comm = record.at("comm_layout").at("inputs");
  std::swap(main[6], main[8]);
  EXPECT_THROW(model.check_layout(record, "program_layout"),
               deepmd::deepmd_exception);
  std::swap(main[6], main[8]);
  ASSERT_EQ(main.back().at("name"), "owner_index");
  main.back()["tensor"] = nullptr;
  EXPECT_THROW(model.check_layout(record, "program_layout"),
               deepmd::deepmd_exception);
  std::swap(comm[comm.size() - 2], comm.back());
  EXPECT_THROW(model.check_layout(record, "comm_layout"),
               deepmd::deepmd_exception);

  deepmd::runtime::PackageArchive params(DP_TEST_MODELS "/fparam_aparam.pt2");
  auto wrong = params.metadata;
  wrong["dim_aparam"] = 4;
  EXPECT_THROW(ProgramMetadata(wrong).check_layout(wrong, "program_layout"),
               deepmd::deepmd_exception);
}

TEST(TestMetadata, spin_sites_are_independent_of_input_layout) {
  using deepmd::runtime::SpinScheme;
  auto spin = deepmd_test::bounded_program_metadata();
  spin["is_spin"] = true;
  spin["use_spin"] = {true, false};
  spin["ntypes_spin"] = 1;
  spin["graph_reads_sources"] = true;
  spin["spin_scheme"] = "native";
  const auto native = spin;
  EXPECT_EQ(ProgramMetadata(native).spin_scheme, SpinScheme::Native);
  expect_invalid(native, {{"spin_scheme", nullptr}});
  expect_invalid(native, {{"virtual_scale", {0.314, 0.0}}});

  spin["spin_scheme"] = "deepspin";
  spin["virtual_scale"] = {0.314, 0.0};
  const auto sites = spin;
  EXPECT_EQ(ProgramMetadata(sites).spin_scheme, SpinScheme::Virtual);
  expect_invalid(sites, {{"spin_scheme", nullptr}});
  expect_invalid(sites, {{"graph_reads_displacements", false}});
  expect_invalid(sites, {{"virtual_scale", {0.314}}});
  expect_invalid(sites, {{"virtual_scale", nullptr}});
  expect_invalid(sites, {{"ntypes_spin", 2}});
  expect_invalid(sites, {{"use_spin", {true, 0}}});
  expect_invalid(sites, {{"virtual_scale", {0.314, 0.314}}});
}

TEST_F(FileSample, package_retains_program_after_replacement) {
  const auto record = deepmd_test::bounded_program_metadata().dump();
  {
    caffe2::serialize::PyTorchStreamWriter writer(path);
    writer.writeRecord("extra/metadata.json", record.data(), record.size(),
                       true);
    writer.writeRecord(deepmd::runtime::kChargeProgram.entry, bytes.data(),
                       bytes.size());
  }
  deepmd::runtime::PackageArchive package(path);
  EXPECT_EQ(package.metadata, deepmd_test::bounded_program_metadata());
  // The compiled loader reopens the archive after reading the metadata.
  ASSERT_TRUE(std::filesystem::remove(path));
  ASSERT_NO_FATAL_FAILURE(write("another package"));
  ArchiveReader reopened(package.file.path());
  EXPECT_EQ(deepmd::runtime::read_metadata(reopened), package.metadata);
  const PackageFile nested(package.reader,
                           deepmd::runtime::kChargeProgram.entry);
  std::string contents;
  deepmd::read_file_to_string(nested.path(), contents);
  EXPECT_EQ(contents, bytes);
}

TEST(TestMetadata, canonical_metadata_gating_and_slab_budget) {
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
  auto metadata = JsonValue::parse(record);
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

  const auto local = metadata;
  expect_invalid(local, {{"has_comm_artifact", true}});
  expect_invalid(local, {{"graph_replicated_domain", true}});
  metadata["graph_replicated_domain"] = true;
  metadata["graph_reads_n_global"] = true;
  metadata["graph_neutral_requires_n_global"] = false;
  const ProgramMetadata replicated(metadata);
  EXPECT_TRUE(replicated.cuda);
  EXPECT_TRUE(replicated.replicated_domain);
  EXPECT_EQ(replicated.slab.hops, 3);
  EXPECT_EQ(replicated.slab.node_bytes, 14400);
  EXPECT_EQ(replicated.slab.fixed_bytes, 1179648);
  const auto slab = metadata;
  for (std::uint64_t size : {std::uint64_t{0}, UINT64_MAX}) {
    SCOPED_TRACE(size);
    auto invalid = slab;
    invalid["canonical_slab"]["node_bytes"] = size;
    EXPECT_EQ(ProgramMetadata(invalid).slab.hops, 0);
  }
  auto absent = slab;
  absent.erase("canonical_slab");
  EXPECT_EQ(ProgramMetadata(absent).slab.hops, 0);
  expect_invalid(slab, {{"canonical_has_long_range", true}});
  expect_invalid(slab, {{"canonical_requires_source_csr", false},
                        {"canonical_requires_reciprocal", true}});
  metadata["canonical_requires_source_csr"] = false;
  metadata["canonical_requires_reciprocal"] = true;
  metadata["graph_replicated_domain"] = false;
  const ProgramMetadata reciprocal(metadata);
  EXPECT_FALSE(reciprocal.source_csr);
  EXPECT_TRUE(reciprocal.reciprocal);
  EXPECT_FALSE(reciprocal.replicated_domain);
  expect_invalid(metadata, {{"graph_main_halo", nullptr}});
}

TEST(TestMetadata, condition_slot_and_default_are_independent) {
  using deepmd::runtime::read_default_chg_spin;
  auto metadata = JsonValue::object();
  EXPECT_TRUE(read_default_chg_spin(metadata, 0).empty());
  EXPECT_THROW(read_default_chg_spin(metadata, 2), deepmd::deepmd_exception);
  metadata["default_chg_spin"] = nullptr;
  EXPECT_TRUE(read_default_chg_spin(metadata, 2).empty());
  metadata["default_chg_spin"] = {0.0};
  EXPECT_THROW(read_default_chg_spin(metadata, 2), deepmd::deepmd_exception);
  metadata["default_chg_spin"] = {0.0, 1.0};
  EXPECT_EQ(read_default_chg_spin(metadata, 2), (std::vector<double>{0., 1.}));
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
