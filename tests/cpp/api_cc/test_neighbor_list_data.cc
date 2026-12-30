// SPDX-License-Identifier: LGPL-3.0-or-later
// Backend-agnostic unit tests for deepmd::NeighborListData and the
// deepmd::convert_nlist helper.  Exercises edge cases (empty rows, empty
// nlist) that surfaced as latent libstdc++-debug-mode UB assertions in
// production code paths.
#include <gtest/gtest.h>

#include <vector>

#include "common.h"
#ifdef BUILD_PYTORCH
#include "graph/assembly.h"
#endif
#include "neighbor_list.h"

namespace deepmd {

// Build a NeighborListData with @p nloc local atoms and zero neighbors per
// atom.  Realistic under aggressive spatial partitioning where a subdomain's
// every local atom has no neighbors within cutoff.
TEST(TestNeighborListData, MakeInlistEmptyRows) {
  NeighborListData data;
  const int nloc = 4;
  data.ilist.resize(nloc);
  for (int ii = 0; ii < nloc; ++ii) {
    data.ilist[ii] = ii;
  }
  data.jlist.resize(nloc);  // every row default-constructed to empty

  // Must not trigger UB ('&vec[0]' on empty vector) under libstdc++ debug.
  InputNlist inlist;
  ASSERT_NO_THROW(data.make_inlist(inlist));

  EXPECT_EQ(inlist.inum, nloc);
  ASSERT_NE(inlist.numneigh, nullptr);
  ASSERT_NE(inlist.firstneigh, nullptr);
  for (int ii = 0; ii < nloc; ++ii) {
    EXPECT_EQ(inlist.numneigh[ii], 0);
  }
}

TEST(TestNeighborListData, MakeInlistMixedEmptyAndNonemptyRows) {
  NeighborListData data;
  data.ilist = {0, 1, 2};
  data.jlist.resize(3);
  // row 0: empty (legitimate edge case)
  data.jlist[1] = {7, 8};
  // row 2: empty
  InputNlist inlist;
  ASSERT_NO_THROW(data.make_inlist(inlist));
  EXPECT_EQ(inlist.numneigh[0], 0);
  EXPECT_EQ(inlist.numneigh[1], 2);
  EXPECT_EQ(inlist.numneigh[2], 0);
  // Only the populated row's firstneigh should be dereferenced.
  EXPECT_EQ(inlist.firstneigh[1][0], 7);
  EXPECT_EQ(inlist.firstneigh[1][1], 8);
}

// convert_nlist(jagged) must not dereference an empty row when populating
// firstneigh.
TEST(TestNeighborListData, ConvertNlistEmptyRows) {
  std::vector<std::vector<int>> input = {{}, {}, {}};  // all rows empty
  std::vector<int> ilist(input.size()), numneigh(input.size());
  std::vector<int*> firstneigh(input.size());
  InputNlist out(static_cast<int>(input.size()), ilist.data(), numneigh.data(),
                 firstneigh.data());
  ASSERT_NO_THROW(convert_nlist(out, input));
  EXPECT_EQ(out.inum, 3);
  for (int ii = 0; ii < 3; ++ii) {
    EXPECT_EQ(out.numneigh[ii], 0);
    // firstneigh[ii] may be vector::data()'s sentinel or nullptr — must not
    // be dereferenced when numneigh[ii] == 0.
  }
}

// copy_from_nlist must not dereference an empty source row even when
// memcpy size is 0.  Regression test for the same UB pattern.
TEST(TestNeighborListData, CopyFromNlistEmptyRows) {
  // Build an InputNlist with all empty rows.
  const int nloc = 4;
  std::vector<int> src_ilist(nloc), src_numneigh(nloc, 0);
  std::vector<int*> src_firstneigh(nloc, nullptr);
  for (int ii = 0; ii < nloc; ++ii) {
    src_ilist[ii] = ii;
  }
  InputNlist src(nloc, src_ilist.data(), src_numneigh.data(),
                 src_firstneigh.data());
  src.mask = ~0;  // identity mask, must not be applied to absent neighbors

  NeighborListData data;
  ASSERT_NO_THROW(data.copy_from_nlist(src));
  EXPECT_EQ(static_cast<int>(data.ilist.size()), nloc);
  EXPECT_EQ(static_cast<int>(data.jlist.size()), nloc);
  for (int ii = 0; ii < nloc; ++ii) {
    EXPECT_TRUE(data.jlist[ii].empty());
  }
}

// copy_from_nlist with an empty source list (inum == 0) must not
// dereference '&ilist[0]' on the empty target ilist.
TEST(TestNeighborListData, CopyFromNlistInumZero) {
  InputNlist src;
  src.inum = 0;
  src.ilist = nullptr;
  src.numneigh = nullptr;
  src.firstneigh = nullptr;
  src.mask = ~0;

  NeighborListData data;
  ASSERT_NO_THROW(data.copy_from_nlist(src));
  EXPECT_TRUE(data.ilist.empty());
  EXPECT_TRUE(data.jlist.empty());
}

// Round-trip: convert_nlist(jagged) → copy_from_nlist → make_inlist
// must preserve both empty and non-empty rows without UB.
TEST(TestNeighborListData, RoundTripWithEmptyRows) {
  std::vector<std::vector<int>> input = {{}, {3, 4}, {}, {5}};
  std::vector<int> ilist(input.size()), numneigh(input.size());
  std::vector<int*> firstneigh(input.size());
  InputNlist src(static_cast<int>(input.size()), ilist.data(), numneigh.data(),
                 firstneigh.data());
  ASSERT_NO_THROW(convert_nlist(src, input));

  NeighborListData data;
  ASSERT_NO_THROW(data.copy_from_nlist(src));
  EXPECT_EQ(static_cast<int>(data.jlist.size()), 4);
  EXPECT_TRUE(data.jlist[0].empty());
  EXPECT_EQ(data.jlist[1], (std::vector<int>{3, 4}));
  EXPECT_TRUE(data.jlist[2].empty());
  EXPECT_EQ(data.jlist[3], (std::vector<int>{5}));

  InputNlist out;
  ASSERT_NO_THROW(data.make_inlist(out));
  EXPECT_EQ(out.numneigh[0], 0);
  EXPECT_EQ(out.numneigh[1], 2);
  EXPECT_EQ(out.numneigh[2], 0);
  EXPECT_EQ(out.numneigh[3], 1);
}

#ifdef BUILD_PYTORCH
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

#endif

}  // namespace deepmd
