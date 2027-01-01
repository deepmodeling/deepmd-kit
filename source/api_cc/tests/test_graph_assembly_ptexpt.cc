// SPDX-License-Identifier: LGPL-3.0-or-later
#ifdef BUILD_PYTORCH
#include <gtest/gtest.h>

#include "graph_assembly.h"

TEST(GraphAssembly, each_pack_owns_its_cpu_offsets) {
  deepmd::load_op_library(deepmd::DPBackend::PyTorchExportable);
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
  deepmd::load_op_library(deepmd::DPBackend::PyTorchExportable);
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
#endif
