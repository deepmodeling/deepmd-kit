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
    ASSERT_TRUE(first.destination_sorted());
    ASSERT_TRUE(torch::equal(first.destination_row_ptr(), both));
    auto second = build(0.5);
    EXPECT_TRUE(torch::equal(second.destination_row_ptr(), empty));
    EXPECT_TRUE(torch::equal(first.destination_row_ptr(), both));
    EXPECT_TRUE(torch::equal(first.source_row_ptr(), both));
    EXPECT_TRUE(torch::equal(second.source_row_ptr(), empty));
  }
}
#endif
