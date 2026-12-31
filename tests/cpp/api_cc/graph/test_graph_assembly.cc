// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <limits>
#include <vector>

#include "graph/assembly.h"
#include "host/frame.h"
#include "test_utils.h"

TEST(GraphAssembly, each_pack_owns_its_cpu_offsets) {
  deepmd::load_op_library();
  deepmd::runtime::SkinTopology topology;
  topology.node_count = 2;
  topology.row_ptr = {0, 2, 4};
  topology.source_ext = {0, 1, 0, 1};
  topology.source_node = topology.source_ext;
  // Only the same row is excluded when two atoms are nearly coincident.
  const double coords[] = {0., 0., 0., 5.e-6, 0., 0.};
  const auto both = torch::tensor({0, 1, 2}, torch::kInt64);
  const auto empty = torch::zeros_like(both);
  for (bool with_source : {false, true}) {
    auto build = [&](double cutoff) {
      return deepmd::runtime::assemble_graph(topology, coords, nullptr, nullptr,
                                             1, cutoff, true, with_source,
                                             torch::kCPU);
    };
    auto first = build(2.);
    ASSERT_TRUE(torch::equal(first.destination_row_ptr, both));
    auto second = build(4.e-6);
    EXPECT_TRUE(torch::equal(second.destination_row_ptr, empty));
    EXPECT_TRUE(torch::equal(first.destination_row_ptr, both));
    if (with_source) {
      EXPECT_TRUE(torch::equal(first.source_row_ptr, both));
      EXPECT_TRUE(torch::equal(second.source_row_ptr, empty));
    }
  }
}

namespace deepmd::runtime {

TEST(GraphAssembly, original_frame_rows_fit_host_indices) {
  constexpr std::size_t limit = std::numeric_limits<int>::max();
  EXPECT_EQ(checked_atom_slots(limit), limit);
  EXPECT_THROW(checked_atom_slots(limit + 1), deepmd_exception);
}

class TestEdgeTensorPack : public ::testing::TestWithParam<torch::DeviceType> {
 public:
  static std::vector<torch::DeviceType> devices() {
    // Both CUDA and ROCm use kCUDA. Keep the device tests registered on
    // accelerator builds even when the driver cannot initialize. A host-only
    // build can also exercise the ATen implementation with GPU PyTorch.
#if !defined(DEEPMD_TORCH_HAS_CUDA) && !defined(DEEPMD_TORCH_HAS_ROCM)
    if (!torch::cuda::is_available()) {
      return {torch::kCPU};
    }
#endif
    return {torch::kCPU, torch::kCUDA};
  }
};

TEST_P(TestEdgeTensorPack, compact_host_payload_on_model_device) {
  const auto device = GetParam();
  load_op_library();
  SkinTopology topology{{0, 1, 2}, {1, 0}, {1, 0}, 2};
  const auto [index, source_ext] = upload_skin_topology(topology, device);
  const std::int64_t types[] = {0, 1};
  const auto atype = torch::tensor({0, 1}, torch::kInt64).to(device);
  const auto nodes = torch::tensor({2}, torch::kInt64).to(device);
  // At this radius separately rounded squares sum to 1. A fused multiply
  // and add may instead round the squared distance above the cutoff.
  constexpr double y = 0.9886252272727012;
  for (double dy : {std::nextafter(y, 0.), y, std::nextafter(y, 1.)}) {
    const double xyz[] = {0., 0., 0., 0.1504, dy, 0.};
    const auto coord =
        torch::tensor({{0., 0., 0.}, {0.1504, dy, 0.}}, torch::kFloat64)
            .to(device);
    for (int count : {0, 1, 2}) {
      int keep[9] = {0, count >= 1, 0, count == 2};
      const auto host = assemble_graph<CanonicalGraphTensorPack>(
          topology, xyz, types, keep, 2, 1., true, true, device);
      const auto table = torch::from_blob(keep, {9}, torch::kInt32).to(device);
      const auto compact = assemble_canonical_graph(
          index, source_ext, coord, atype, nodes, nodes, table, 2, 1., true);
      EXPECT_EQ(host.source.scalar_type(), torch::kInt32);
      EXPECT_EQ(host.source.numel(), 2);
      EXPECT_EQ(host.destination_row_ptr[-1].item<int>(), dy > y ? 0 : count);
      if (count == 1 && dy == y) {
        EXPECT_TRUE(
            host.destination_row_ptr.cpu().equal(torch::tensor({0, 1, 1})));
        EXPECT_TRUE(host.source_row_ptr.cpu().equal(torch::tensor({0, 0, 1})));
        EXPECT_TRUE(
            host.source.cpu().equal(torch::tensor({1, 0}, torch::kInt32)));
        EXPECT_TRUE(host.source_order.cpu().equal(torch::tensor({0, 1})));
        EXPECT_TRUE(host.edge_vec[1].cpu().equal(torch::zeros({3})));
      }
      EXPECT_TRUE(host.source.equal(compact.source));
      EXPECT_TRUE(host.edge_vec.equal(compact.edge_vec));
      EXPECT_TRUE(host.destination_row_ptr.equal(compact.destination_row_ptr));
      EXPECT_TRUE(host.source_row_ptr.equal(compact.source_row_ptr));
      EXPECT_TRUE(host.source_order.equal(compact.source_order));
    }
  }
}

TEST_P(TestEdgeTensorPack, periodic_cutoff_on_cached_images) {
  const auto device = GetParam();
  load_op_library();
  const auto types = torch::tensor({0, 1}, torch::kInt64).to(device);
  const auto nodes = torch::tensor({2}, torch::kInt64).to(device);
  const std::vector<double> cell{10., 0., 0., 0., 4., 0., 0., 0., 4.};
  deepmd_test::NeighborRows rows({{2}, {3}});
  int owners[] = {0, 1, 1, 0};
  const auto list = rows.view(owners);
  ExternalFrame<double> frame(
      {.1, 0., 0., 9.099, 0., 0., 9.099 - 10., 0., 0., 10.1, 0., 0.},
      {0, 1, 1, 0}, {}, 2, 2, 0);
  auto skin = frame.skin(list, 2, SourceRows::Folded, true);
  const auto [index, source] = upload_skin_topology(skin, device);
  const auto centers = torch::tensor(skin.center_ext, torch::kInt32).to(device);
  // Reuse the same image rows while crossing the cutoff in both directions.
  // At 9.1 the two independently rounded image distances straddle 1.
  for (double x : {9.099, 9.1, 9.101, 9.099}) {
    frame.coord[3] = x;
    frame.coord[6] = x - 10.;
    // Reverse the atom order in the independent cell search.
    const runtime::StandaloneFrame standalone(
        std::vector<double>{x, 0., 0., .1, 0., 0.}, {1, 0}, cell, 2, 1., false);
    const auto host = assemble_graph<CanonicalGraphTensorPack>(
        standalone.skin(true), standalone.coord.data(), nullptr, nullptr, 2, 1.,
        true, true, device);
    const auto compact = assemble_canonical_graph(
        index, source, runtime::cartesian_tensor(frame.coord, device), types,
        nodes, nodes, {}, 2, 1., true, centers);
    const int count = x >= 9.1;
    EXPECT_TRUE(host.destination_row_ptr.cpu().equal(
        torch::tensor({0, count, 2 * count})));
    EXPECT_TRUE(host.edge_vec[0].equal(-host.edge_vec[1]));
    EXPECT_TRUE(host.destination_row_ptr.equal(compact.destination_row_ptr));
    EXPECT_TRUE(host.edge_vec.flip({0}).equal(compact.edge_vec));
  }
}

TEST(GraphAssembly, compact_rows_and_skin_reuse) {
  load_op_library();
  // Rows arrive out of order and omit center 1. Atom 3 is an image of
  // atom 0 whose position crosses the cutoff between neighbor rebuilds.
  deepmd_test::NeighborRows rows({{3}, {1}});
  int mapping[] = {0, 1, 2, 0};
  auto list = rows.view(mapping);
  list.ilist[0] = 2;
  list.ilist[1] = 0;
  ExternalFrame<double> frame({0, 0, 0, 0.5, 0, 0, 2, 0, 0, 0.25, 0, 0},
                              {0, 0, 0, 0}, {}, 1, 1, 0);
  const auto skin = frame.skin(list, 1, SourceRows::Folded);
  EXPECT_EQ(skin.source_ext, (std::vector<std::int32_t>{1, 3}));
  EXPECT_EQ(skin.source_node, (std::vector<std::int32_t>{1, 0}));
  const auto assemble = [&] {
    return assemble_graph(skin, frame.coord.data(), nullptr, nullptr, 1, 1.0,
                          false, true, torch::kCPU);
  };
  const auto first = assemble();
  EXPECT_TRUE(first.edge_mask.equal(torch::tensor({true, false, false})));
  EXPECT_TRUE(first.destination_row_ptr.equal(torch::tensor({0, 1, 1, 1})));

  frame.coord[9] = 1.25;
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

TEST_P(TestEdgeTensorPack, sorting_preserves_order_within_each_destination) {
  const auto options = torch::TensorOptions().device(GetParam());
  GraphTensorPack graph;
  graph.edge_index =
      torch::tensor({{2, 0, 1, 0}, {1, 0, 0, 0}}, options.dtype(torch::kInt64));
  graph.edge_vec =
      torch::arange(12, options.dtype(torch::kFloat64)).reshape({4, 3});
  graph.edge_mask =
      torch::tensor({true, false, true, true}, options.dtype(torch::kBool));

  sort_edges_and_build_csr(graph, 3);

  for (const auto& index : {graph.destination_order, graph.destination_row_ptr,
                            graph.source_order, graph.source_row_ptr}) {
    EXPECT_EQ(index.device(), graph.edge_index.device());
    EXPECT_EQ(index.device().type(), GetParam());
  }
  EXPECT_TRUE(graph.edge_index.cpu().equal(
      torch::tensor({{1, 0, 2, 0}, {0, 0, 1, 0}}, torch::kInt64)));
  EXPECT_TRUE(graph.source_order.cpu().equal(
      torch::tensor({1, 0, 2, 3}, torch::kInt64)));
  EXPECT_TRUE(graph.edge_mask.cpu().equal(
      torch::tensor({true, true, true, false}, torch::kBool)));
  EXPECT_TRUE(graph.edge_vec.cpu().equal(
      torch::tensor({{6., 7., 8.}, {9., 10., 11.}, {0., 1., 2.}, {3., 4., 5.}},
                    torch::kFloat64)));
  EXPECT_TRUE(graph.destination_row_ptr.cpu().equal(
      torch::tensor({0, 2, 3, 3}, torch::kInt64)));
  EXPECT_TRUE(graph.source_row_ptr.cpu().equal(
      torch::tensor({0, 1, 2, 3}, torch::kInt64)));
  EXPECT_TRUE(torch::equal(graph.destination_order.cpu(),
                           torch::tensor({0, 1, 2, 3}, torch::kInt64)));
}

INSTANTIATE_TEST_SUITE_P(Devices,
                         TestEdgeTensorPack,
                         ::testing::ValuesIn(TestEdgeTensorPack::devices()));

}  // namespace deepmd::runtime
