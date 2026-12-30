// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include "graph/assembly.h"

TEST(GraphAssembly, each_pack_owns_its_cpu_offsets) {
  deepmd::load_op_library();
  deepmd::SkinTopology topology;
  topology.node_count = 2;
  topology.row_ptr = {0, 1, 2};
  topology.source_ext = {1, 0};
  topology.source_node = {1, 0};
  const double coords[] = {0., 0., 0., 1., 0., 0.};
  const auto both = torch::tensor({0, 1, 2}, torch::kInt64);
  const auto empty = torch::zeros_like(both);
  for (bool with_source : {false, true}) {
    auto build = [&](double cutoff) {
      return deepmd::assembleGraph(topology, coords, nullptr, nullptr, 1,
                                   cutoff, true, with_source, torch::kCPU);
    };
    auto first = build(2.);
    ASSERT_TRUE(torch::equal(first.destination_row_ptr, both));
    auto second = build(0.5);
    EXPECT_TRUE(torch::equal(second.destination_row_ptr, empty));
    EXPECT_TRUE(torch::equal(first.destination_row_ptr, both));
    EXPECT_TRUE(torch::equal(first.source_row_ptr, both));
    EXPECT_TRUE(torch::equal(second.source_row_ptr, empty));
  }
}

TEST(GraphAssembly, compact_host_payload_on_model_device) {
  if (!torch::cuda::is_available()) {
    GTEST_SKIP();
  }
  deepmd::load_op_library();
  deepmd::SkinTopology topology{{0, 1, 2}, {1, 0}, {1, 0}, 2};
  const double coords[] = {0., 0., 0., 1., 0., 0.};
  const std::int64_t types[] = {0, 1};
  const auto [index, source_ext] =
      deepmd::uploadSkinTopology(topology, torch::kCUDA);
  const auto coord =
      torch::tensor({{0., 0., 0.}, {1., 0., 0.}}, torch::kFloat64)
          .to(torch::kCUDA);
  const auto nodes = torch::tensor({2}, torch::kInt64).to(torch::kCUDA);
  for (int count : {0, 1, 2}) {
    int keep[9] = {0, count >= 1, 0, count == 2};
    auto build = [&](torch::Device device) {
      auto graph = deepmd::assembleGraph(topology, coords, types, keep, 2, 2.0,
                                         true, true, device);
      graph.atype = torch::tensor({0, 1}, torch::kInt64).to(torch::kCUDA);
      return deepmd::compactCanonicalGraph(graph);
    };
    const auto host = build(torch::kCPU);
    const auto table =
        torch::from_blob(keep, {9}, torch::kInt32).to(torch::kCUDA);
    const auto compact =
        deepmd::assembleCanonicalGraph(index, source_ext, coord, host.atype,
                                       nodes, nodes, table, 2, 1.0, true);
    if (count == 1) {
      EXPECT_TRUE(torch::equal(host.destination_row_ptr.cpu(),
                               torch::tensor({0, 1, 1}, torch::kInt64)));
      EXPECT_TRUE(torch::equal(host.source_row_ptr.cpu(),
                               torch::tensor({0, 0, 1}, torch::kInt64)));
      EXPECT_TRUE(torch::equal(host.source.cpu(),
                               torch::tensor({1, 0}, torch::kInt32)));
      EXPECT_TRUE(torch::equal(host.source_order.cpu(),
                               torch::tensor({0, 1}, torch::kInt64)));
      EXPECT_TRUE(torch::equal(
          host.edge_vec.cpu(),
          torch::tensor({{1.f, 0.f, 0.f}, {0.f, 0.f, 0.f}}, torch::kFloat32)));
    }
    for (const auto& gpu : {build(torch::kCUDA), compact}) {
      EXPECT_TRUE(torch::equal(host.source, gpu.source));
      EXPECT_TRUE(torch::equal(host.edge_vec, gpu.edge_vec));
      EXPECT_TRUE(
          torch::equal(host.destination_row_ptr, gpu.destination_row_ptr));
      EXPECT_TRUE(torch::equal(host.source_row_ptr, gpu.source_row_ptr));
      EXPECT_TRUE(torch::equal(host.source_order, gpu.source_order));
    }
  }
}

namespace deepmd {

TEST(TestNeighborListData, CompactCanonicalGraphDropsMaskedGuards) {
  GraphTensorPack graph;
  graph.atype = torch::tensor({0}, torch::kInt64);
  graph.n_node = torch::tensor({1}, torch::kInt64);
  graph.n_local = torch::tensor({1}, torch::kInt64);
  graph.edge_index = torch::tensor({{0, 0, 0}, {0, 0, 0}}, torch::kInt64);
  graph.edge_vec = torch::tensor(
      {{1.5, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}}, torch::kFloat64);
  graph.edge_mask = torch::tensor({true, false, false}, torch::kBool);
  graph.destination_order = torch::tensor({0, 1, 2}, torch::kInt64);
  graph.destination_row_ptr = torch::tensor({0, 1}, torch::kInt64);
  graph.source_order = torch::tensor({0, 1, 2}, torch::kInt64);
  graph.source_row_ptr = torch::tensor({0, 1}, torch::kInt64);

  const auto compact = compactCanonicalGraph(graph);
  EXPECT_EQ(compact.source.scalar_type(), torch::kInt32);
  EXPECT_EQ(compact.source.numel(), 2);
  EXPECT_EQ(compact.edge_vec.scalar_type(), torch::kFloat32);
  EXPECT_EQ(compact.edge_vec.size(0), 2);
  EXPECT_TRUE(
      torch::equal(compact.source_order, torch::tensor({0, 1}, torch::kInt64)));
  EXPECT_EQ(compact.destination_row_ptr.select(0, 1).item<std::int64_t>(), 1);
  EXPECT_EQ(compact.source_row_ptr.select(0, 1).item<std::int64_t>(), 1);
}

TEST(GraphAssembly, compact_rows_and_skin_reuse) {
  load_op_library();
  // Rows arrive out of order and omit center 1. Atom 3 is an image of
  // atom 0 whose position crosses the cutoff between neighbor rebuilds.
  const std::vector<int> centers{2, 0};
  const auto skin =
      buildSkinTopology({{3}, {1}}, {0, 1, 2, 0}, 3, 4, 3, &centers, true);
  EXPECT_EQ(skin.source_ext, (std::vector<std::int32_t>{1, 3}));
  EXPECT_EQ(skin.source_node, (std::vector<std::int32_t>{1, 0}));
  double coords[] = {0, 0, 0, 0.5, 0, 0, 2, 0, 0, 0.25, 0, 0};
  const auto assemble = [&] {
    return assembleGraph(skin, coords, nullptr, nullptr, 1, 1.0, false, true,
                         torch::kCPU);
  };
  const auto first = assemble();
  EXPECT_TRUE(first.edge_mask.equal(torch::tensor({true, false, false})));
  EXPECT_TRUE(first.destination_row_ptr.equal(torch::tensor({0, 1, 1, 1})));

  coords[9] = 1.25;
  const auto second = assemble();
  EXPECT_TRUE(
      second.edge_mask.equal(torch::tensor({true, true, false, false})));
  EXPECT_TRUE(second.edge_index.equal(
      torch::tensor({{1, 0, 0, 0}, {0, 2, 0, 0}}, torch::kInt64)));
  EXPECT_TRUE(second.edge_vec.select(1, 0).equal(
      torch::tensor({0.5, -0.75, 0., 0.}, torch::kFloat64)));
  EXPECT_TRUE(second.destination_row_ptr.equal(torch::tensor({0, 1, 1, 2})));
  EXPECT_TRUE(second.source_order.equal(torch::tensor({1, 0, 2, 3})));
  EXPECT_TRUE(second.source_row_ptr.equal(torch::tensor({0, 1, 2, 2})));
}

TEST(TestEdgeTensorPack, CanonicalizeGraphPayloadIsStableWithinDestination) {
  GraphTensorPack graph;
  graph.edge_index = torch::tensor({{2, 1, 0, 0}, {1, 0, 0, 0}},
                                   torch::TensorOptions().dtype(torch::kInt64));
  graph.edge_vec =
      torch::arange(12, torch::TensorOptions().dtype(torch::kFloat64))
          .reshape({4, 3});
  graph.edge_mask = torch::tensor({true, true, true, false});

  canonicalizeGraphPayload(graph, 3);

  EXPECT_TRUE(torch::equal(graph.edge_index.select(0, 0),
                           torch::tensor({1, 0, 2, 0}, torch::kInt64)));
  EXPECT_TRUE(torch::equal(graph.destination_order,
                           torch::tensor({0, 1, 2, 3}, torch::kInt64)));
}

TEST(TestEdgeTensorPack, CanonicalizeGraphPayloadPreservesCudaDevice) {
  if (!torch::cuda::is_available()) {
    GTEST_SKIP() << "CUDA is unavailable";
  }
  const auto options = torch::TensorOptions().device(torch::kCUDA);
  GraphTensorPack graph;
  graph.edge_index =
      torch::tensor({{2, 1, 0, 0}, {1, 0, 0, 0}}, options.dtype(torch::kInt64));
  graph.edge_vec =
      torch::arange(12, options.dtype(torch::kFloat64)).reshape({4, 3});
  graph.edge_mask =
      torch::tensor({true, true, true, false}, options.dtype(torch::kBool));

  canonicalizeGraphPayload(graph, 3);

  EXPECT_TRUE(graph.destination_order.device().is_cuda());
  EXPECT_TRUE(graph.destination_row_ptr.device().is_cuda());
  EXPECT_TRUE(graph.source_order.device().is_cuda());
  EXPECT_TRUE(graph.source_row_ptr.device().is_cuda());
  EXPECT_TRUE(
      torch::equal(graph.edge_index.select(0, 0).cpu(),
                   torch::tensor({1, 0, 2, 0},
                                 torch::TensorOptions().dtype(torch::kInt64))));
}

}  // namespace deepmd
