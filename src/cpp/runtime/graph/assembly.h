// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/Parallel.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "../../ops/torch/graph/cpu/group.h"
#include "common.h"
#include "errors.h"
#include "graph/tensors.h"

namespace deepmd {

/**
 * @brief Cache destination-grouped topology until the next list rebuild.
 *
 * A molecular-dynamics host rebuilds its neighbor list every few tens of
 * steps and reuses it in between, so the topology is cached while the geometry
 * is not. The cached form is compressed-sparse-row over the graph's node axis
 * rather than a flat edge list, because the host list already groups its
 * neighbours by center: keeping that grouping means the per-step assembly
 * needs a prefix sum instead of a sort.
 *
 * Source and center rows refer to extended coordinates for geometry.
 * The source node identifies the feature row of a local owner on folded
 * graphs. Host lists use int atom indices and 64-bit offsets because
 * the total edge count may exceed the atom index range.
 */
struct SkinTopology {
  /// Offsets into the edge arrays, one per node plus the total.
  std::vector<std::int64_t> row_ptr;
  /// Extended index of each edge's source atom.
  std::vector<std::int32_t> source_ext;
  /// Node index of each edge's source atom.
  std::vector<std::int32_t> source_node;
  /// Number of nodes the row pointers span.
  std::int64_t node_count = 0;
  /// A reverse edge may use the translated center of its forward pair.
  std::vector<std::int32_t> center_ext;

  /// Return true if no topology has been built.
  bool empty() const { return row_ptr.empty(); }
};

// ExternalFrame and StandaloneFrame supply compact rows in center order.
// Sources always index extended coordinates. A folded graph reads their
// features from the local owner instead of an independent ghost node.
inline SkinTopology buildSkinTopology(
    const std::vector<std::vector<int>>& nlist,
    const std::vector<std::int64_t>& mapping,
    int nloc,
    int nall,
    bool fold_to_local) {
  SkinTopology topology;
  topology.node_count = fold_to_local ? nloc : nall;
  topology.row_ptr.resize(topology.node_count + 1);
  const auto rows = std::min<std::size_t>(nlist.size(), nloc);
  for (std::size_t i = 0; i < rows; ++i) {
    topology.row_ptr[i + 1] = topology.row_ptr[i] + nlist[i].size();
  }
  const auto edges = topology.row_ptr[rows];
  std::fill(topology.row_ptr.begin() + rows + 1, topology.row_ptr.end(), edges);
  topology.source_ext.resize(edges);
  topology.source_node.resize(edges);
  at::parallel_for(0, rows, 1, [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t i = begin; i < end; ++i) {
      auto cursor = topology.row_ptr[i];
      for (int neighbor : nlist[i]) {
        topology.source_ext[cursor] = neighbor;
        topology.source_node[cursor] =
            fold_to_local ? static_cast<int>(mapping[neighbor]) : neighbor;
        ++cursor;
      }
    }
  });
  return topology;
}

/// Upload only the cached topology. The destination of each skin edge is
/// implicit in the host rows and expands once on the model device.
/// On CPU the extended source indices borrow topology.source_ext. Keep
/// the topology alive until those indices are copied or consumed.
inline std::pair<torch::Tensor, torch::Tensor> uploadSkinTopology(
    SkinTopology& topology, const torch::Device& device) {
  const auto edges = static_cast<std::int64_t>(topology.source_ext.size());
  const auto offsets =
      torch::from_blob(topology.row_ptr.data(), {topology.node_count + 1},
                       torch::kInt64)
          .to(device);
  const auto dst =
      at::repeat_interleave(offsets.diff(), std::optional<std::int64_t>(edges))
          .to(torch::kInt32);
  const auto src =
      torch::from_blob(topology.source_node.data(), {edges}, torch::kInt32)
          .to(device);
  const auto ext =
      torch::from_blob(topology.source_ext.data(), {edges}, torch::kInt32)
          .to(device);
  return {torch::stack({src, dst}), ext};
}

// A destination-major edge list supplied without offsets needs both CSR views.
inline auto graphCSR(const at::Tensor& index,
                     std::int64_t nodes,
                     std::int64_t edges) {
  using Build = std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>(
      at::Tensor, c10::SymInt, c10::SymInt);
  static const auto op = c10::Dispatcher::singleton()
                             .findSchemaOrThrow("deepmd::build_graph_csr", "")
                             .typed<Build>();
  return op.call(index, c10::SymInt(nodes), c10::SymInt(edges));
}

// An excluded edge has key node_count. It sorts behind every valid row,
// so searchsorted(node_count) gives the live extent without a host read.
inline void canonicalizeGraphPayload(GraphTensorPack& pack,
                                     std::int64_t node_count) {
  const auto nodes = at::arange(node_count + 1, pack.edge_index.options());
  const auto keys = [&](int axis) {
    return at::where(pack.edge_mask, pack.edge_index.select(0, axis),
                     node_count);
  };
  const auto [dst, order] = at::sort(keys(1), /*stable=*/true, 0, false);
  pack.edge_index = pack.edge_index.index_select(1, order);
  pack.edge_vec = pack.edge_vec.index_select(0, order);
  pack.edge_mask = pack.edge_mask.index_select(0, order);
  pack.destination_order = at::arange(order.numel(), order.options());
  pack.destination_row_ptr = at::searchsorted(dst, nodes);
  const auto [src, source_order] = at::sort(keys(0), /*stable=*/true, 0, false);
  pack.source_order = source_order;
  pack.source_row_ptr = at::searchsorted(src, nodes);
}

/// Compact a destination-grouped skin on the model device. The surviving
/// edges retain their original order within each row. A stable source sort
/// preserves that order for the second CSR view as well.
inline CanonicalGraphTensorPack assembleCanonicalGraph(
    const torch::Tensor& index,
    const torch::Tensor& source_ext,
    const torch::Tensor& coord,
    const torch::Tensor& atype,
    const torch::Tensor& n_node,
    const torch::Tensor& n_local,
    const torch::Tensor& keep_table,
    const int ntypes,
    const double rcut,
    const bool with_source_csr,
    const torch::Tensor& center_ext = {}) {
  const auto centers = center_ext.defined() ? center_ext : index.select(0, 1);
  const auto [vec, mask] = skinDisplacements(source_ext, centers, coord, rcut);
  const auto valid = applyPairExclusion(index, mask, atype, keep_table, ntypes);
  // The dynamic edge extent requires one synchronization. Both CSR views
  // use this same extent without reading device row pointers on the host.
  const auto edges = torch::nonzero(valid).reshape({-1});
  CanonicalGraphTensorPack graph;
  graph.atype = atype;
  graph.n_node = n_node;
  graph.n_local = n_local;
  graph.source = index.select(0, 0).index_select(0, edges);
  graph.edge_vec = vec.index_select(0, edges).to(torch::kFloat32);
  // Host neighbor lists address at most INT_MAX atoms. Only the node keys
  // are narrow; searchsorted returns int64 offsets along the edge axis.
  const auto nodes = torch::arange(atype.size(0) + 1, index.options());
  graph.destination_row_ptr =
      at::searchsorted(index.select(0, 1).index_select(0, edges), nodes);
  if (with_source_csr) {
    const auto [source, order] =
        torch::sort(graph.source, /*stable=*/true, 0, false);
    graph.source_row_ptr = at::searchsorted(source, nodes);
    graph.source_order = order;
  }
  return padCanonicalGraph(std::move(graph));
}

namespace detail {

/// Test the geometric bounds in double precision, including the cutoff.
template <typename VALUETYPE>
inline bool edge_survives(const VALUETYPE* coord,
                          const std::int64_t source_ext,
                          const std::int64_t center_ext,
                          const double rcut_squared,
                          double& dx,
                          double& dy,
                          double& dz) {
  dx = static_cast<double>(coord[source_ext * 3]) -
       static_cast<double>(coord[center_ext * 3]);
  dy = static_cast<double>(coord[source_ext * 3 + 1]) -
       static_cast<double>(coord[center_ext * 3 + 1]);
  dz = static_cast<double>(coord[source_ext * 3 + 2]) -
       static_cast<double>(coord[center_ext * 3 + 2]);
  // Match the independent FP64 square rounding in skinDisplacements.
  const auto square = [](double value) {
#if defined(FP_FAST_FMA) || defined(__FMA__) || defined(__ARM_FEATURE_FMA)
    return std::fma(value, value, 0.);
#else
    return value * value;
#endif
  };
  const double rr = (square(dx) + square(dy)) + square(dz);
  return source_ext != center_ext && rr <= rcut_squared;
}

/// Return whether a type pair is kept, given a flat keep table or none.
inline bool pair_kept(const int* keep_table,
                      const std::int64_t* atype,
                      const std::int64_t source_node,
                      const std::int64_t center,
                      const int ntypes) {
  if (keep_table == nullptr) {
    return true;
  }
  const std::int64_t source_type =
      std::max<std::int64_t>(atype[source_node], 0);
  const std::int64_t center_type = std::max<std::int64_t>(atype[center], 0);
  return keep_table[center_type * (ntypes + 1) + source_type] != 0;
}

}  // namespace detail

/**
 * @brief Assemble the destination-major neighbor graph for one geometry.
 *
 * The first pass counts surviving edges per node. A prefix sum then
 * assigns each node its own contiguous output range. The second pass
 * recomputes the same predicate and writes directly into the final arrays.
 * Both passes use double precision for the cutoff and the same pair table.
 *
 * Ordinary programs read both endpoints and two masked trailing edges.
 * Compact programs infer destinations from the offsets and need only the
 * source index. Both layouts provide at least two edge slots.
 *
 * @param topology Cached skin topology, destination-grouped.
 * @param coord Extended coordinates, length ``3 * nall``, in the index space
 *   of ``topology.source_ext``.
 * @param atype Node types, length ``topology.node_count``; read only when a
 *   keep table is supplied.
 * @param keep_table Flat ``(ntypes + 1)^2`` type-pair keep table, or null.
 * @param ntypes Number of real atom types.
 * @param rcut Model cutoff.
 * @param edge_vec_fp32 Whether the payload carries float32 displacements.
 * @param with_source_csr Whether the source-major permutation is needed.
 * @param device Target device for the returned tensors.
 *
 * @return An empty destination_order denotes identity because the edges
 *   are grouped by destination. Without source CSR, the source fields
 *   are placeholders and cannot be used for source reductions.
 */
template <typename Graph = GraphTensorPack, typename VALUETYPE>
inline Graph assembleGraph(const SkinTopology& topology,
                           const VALUETYPE* coord,
                           const std::int64_t* atype,
                           const int* keep_table,
                           const int ntypes,
                           const double rcut,
                           const bool edge_vec_fp32,
                           const bool with_source_csr,
                           const torch::Device& device) {
  const std::int64_t node_count = topology.node_count;
  const double rcut_squared = rcut * rcut;
  const std::int32_t* source_ext = topology.source_ext.data();
  const std::int32_t* source_node = topology.source_node.data();
  const auto* centers =
      topology.center_ext.empty() ? nullptr : topology.center_ext.data();
  const std::int64_t* skin_row_ptr = topology.row_ptr.data();

  const auto keep_edge = [&](std::int64_t edge, std::int64_t node, double& dx,
                             double& dy, double& dz) {
    const auto center = centers ? centers[edge] : node;
    return detail::edge_survives(coord, source_ext[edge], center, rcut_squared,
                                 dx, dy, dz) &&
           detail::pair_kept(keep_table, atype, source_node[edge], node,
                             ntypes);
  };

  // === Step 1. Count the survivors of each node ===
  const auto index_options = torch::TensorOptions().dtype(torch::kInt64);
  auto offsets = torch::empty({node_count + 1}, index_options);
  auto* row_ptr = offsets.data_ptr<std::int64_t>();
  at::parallel_for(0, node_count, 1, [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t node = begin; node < end; ++node) {
      std::int64_t kept = 0;
      double dx = 0;
      double dy = 0;
      double dz = 0;
      for (std::int64_t edge = skin_row_ptr[node];
           edge < skin_row_ptr[node + 1]; ++edge) {
        if (keep_edge(edge, node, dx, dy, dz)) {
          ++kept;
        }
      }
      row_ptr[node + 1] = kept;
    }
  });
  row_ptr[0] = 0;
  for (std::int64_t node = 0; node < node_count; ++node) {
    row_ptr[node + 1] += row_ptr[node];
  }
  const std::int64_t real_edges = row_ptr[node_count];
  constexpr bool compact = std::is_same_v<Graph, CanonicalGraphTensorPack>;
  using Index = std::conditional_t<compact, std::int32_t, std::int64_t>;
  const auto edge_count =
      compact ? std::max(real_edges, kMinCanonicalEdges) : real_edges + 2;

  // === Step 2. Allocate the payload and write it in place ===
  const auto vec_options = torch::TensorOptions().dtype(
      edge_vec_fp32 ? torch::kFloat32 : torch::kFloat64);
  const auto index = compact ? torch::empty({edge_count}, torch::kInt32)
                             : torch::empty({2, edge_count}, index_options);
  const auto edge_vec = torch::empty({edge_count, 3}, vec_options);
  const auto mask =
      compact ? at::Tensor() : torch::empty({edge_count}, torch::kBool);
  auto* source_out = index.data_ptr<Index>();
  auto* mask_out = compact ? nullptr : mask.data_ptr<bool>();
  float* vec_f32 = edge_vec_fp32 ? edge_vec.data_ptr<float>() : nullptr;
  double* vec_f64 = edge_vec_fp32 ? nullptr : edge_vec.data_ptr<double>();

  at::parallel_for(0, node_count, 1, [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t node = begin; node < end; ++node) {
      std::int64_t cursor = row_ptr[node];
      double dx = 0;
      double dy = 0;
      double dz = 0;
      for (std::int64_t edge = skin_row_ptr[node];
           edge < skin_row_ptr[node + 1]; ++edge) {
        if (!keep_edge(edge, node, dx, dy, dz)) {
          continue;
        }
        source_out[cursor] = source_node[edge];
        if constexpr (!compact) {
          source_out[edge_count + cursor] = node;
          mask_out[cursor] = true;
        }
        if (vec_f32 != nullptr) {
          vec_f32[cursor * 3] = static_cast<float>(dx);
          vec_f32[cursor * 3 + 1] = static_cast<float>(dy);
          vec_f32[cursor * 3 + 2] = static_cast<float>(dz);
        } else {
          vec_f64[cursor * 3] = dx;
          vec_f64[cursor * 3 + 1] = dy;
          vec_f64[cursor * 3 + 2] = dz;
        }
        ++cursor;
      }
    }
  });
  for (std::int64_t slot = real_edges; slot < edge_count; ++slot) {
    source_out[slot] = 0;
    if constexpr (!compact) {
      source_out[edge_count + slot] = 0;
      mask_out[slot] = false;
    }
    if (vec_f32 != nullptr) {
      vec_f32[slot * 3] = vec_f32[slot * 3 + 1] = vec_f32[slot * 3 + 2] = 0.0F;
    } else {
      vec_f64[slot * 3] = vec_f64[slot * 3 + 1] = vec_f64[slot * 3 + 2] = 0.0;
    }
  }

  // === Step 3. Publish the row pointers and the two permutations ===
  Graph pack;
  pack.edge_vec = edge_vec.to(device);
  pack.destination_row_ptr = offsets.to(device);
  if (with_source_csr) {
    auto [order, rows] = build_source_csr<Index>(index, node_count, real_edges);
    pack.source_row_ptr = rows.to(device);
    pack.source_order = order.to(device);
  }
  if constexpr (compact) {
    pack.source = index.to(device);
    return padCanonicalGraph(std::move(pack));
  } else {
    pack.edge_index = index.to(device);
    pack.edge_mask = mask.to(device);
    pack.destination_order = torch::empty({0}, index_options.device(device));
    if (!with_source_csr) {
      pack.source_row_ptr = pack.destination_row_ptr;
      pack.source_order = pack.destination_order;
    }
    return pack;
  }
}

}  // namespace deepmd
