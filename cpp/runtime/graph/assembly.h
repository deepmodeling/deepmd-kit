// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/Parallel.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <torch/torch.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include "common.h"
#include "errors.h"
#include "graph/tensors.h"

namespace deepmd {

/**
 * @brief Destination-grouped skin topology, cached across neighbor rebuilds.
 *
 * A molecular-dynamics host rebuilds its neighbor list every few tens of
 * steps and reuses it in between, so the topology is cached while the geometry
 * is not. The cached form is compressed-sparse-row over the graph's node axis
 * rather than a flat edge list, because the host list already groups its
 * neighbours by center: keeping that grouping means the per-step assembly
 * needs a prefix sum instead of a sort.
 *
 * ``source_ext`` indexes the extended atoms and drives the geometry;
 * ``source_node`` indexes the graph nodes, which for a single-rank folded
 * graph is the local owner of the same atom. Both are 32-bit because a
 * neighbor list that a host can hold has fewer than two billion atoms, and
 * halving the index traffic matters for a pass whose arithmetic is three
 * subtractions per edge.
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

  /// Return whether a topology has been built.
  bool empty() const { return row_ptr.empty(); }
};

/**
 * @brief Build the cached skin topology from a host neighbor list.
 *
 * The optional ``row_centers`` maps compacted rows to their original centers.
 * Neighbors outside the extended set are discarded. ``fold_to_local`` selects
 * between folding ghost sources onto their owners (single rank) and
 * indexing the extended atoms directly (multi-rank, where ghost features are
 * exchanged instead).
 *
 * @param nlist Neighbor-list rows holding extended indices.
 * @param mapping Extended-to-local owner map, length ``nall``.
 * @param nloc Number of local atoms.
 * @param nall Number of extended atoms.
 * @param node_count Size of the graph's node axis.
 * @param row_centers Center atom of each row, or null when row i centers on i.
 * @param fold_to_local Whether ghost sources fold onto their local owners.
 *
 * @return The destination-grouped skin topology.
 */
inline SkinTopology buildSkinTopology(
    const std::vector<std::vector<int>>& nlist,
    const std::vector<std::int64_t>& mapping,
    const int nloc,
    const int nall,
    const std::int64_t node_count,
    const std::vector<int>* row_centers,
    const bool fold_to_local) {
  if (fold_to_local && mapping.size() < static_cast<size_t>(nall)) {
    throw deepmd::deepmd_exception(
        "folding ghost neighbours onto their local owners needs an owner for "
        "each of the " +
        std::to_string(nall) + " extended atoms, but the mapping holds " +
        std::to_string(mapping.size()) +
        "; under LAMMPS this is what 'atom_modify map yes' supplies");
  }
  const std::int64_t row_count = static_cast<std::int64_t>(nlist.size());

  // === Step 1. Count the neighbours each node contributes ===
  // A row centers on one node, and no node owns two rows, so counting by
  // center and filling by center are both race-free over rows.
  SkinTopology topology;
  topology.node_count = node_count;
  topology.row_ptr.assign(node_count + 1, 0);
  std::vector<std::int64_t> center_of_row(row_count, -1);
  for (std::int64_t row = 0; row < row_count; ++row) {
    if (row_centers != nullptr &&
        static_cast<size_t>(row) >= row_centers->size()) {
      continue;
    }
    const std::int64_t center =
        row_centers == nullptr ? row : (*row_centers)[static_cast<size_t>(row)];
    if (center < 0 || center >= nloc || center >= nall ||
        center >= node_count) {
      continue;
    }
    center_of_row[row] = center;
    std::int64_t kept = 0;
    for (const int neighbor : nlist[static_cast<size_t>(row)]) {
      if (neighbor >= 0 && neighbor < nall) {
        ++kept;
      }
    }
    topology.row_ptr[center + 1] = kept;
  }
  for (std::int64_t node = 0; node < node_count; ++node) {
    topology.row_ptr[node + 1] += topology.row_ptr[node];
  }

  // === Step 2. Fill the source arrays into each node's range ===
  const std::int64_t edge_count = topology.row_ptr[node_count];
  topology.source_ext.resize(edge_count);
  topology.source_node.resize(edge_count);
  at::parallel_for(0, row_count, 1, [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t row = begin; row < end; ++row) {
      const std::int64_t center = center_of_row[row];
      if (center < 0) {
        continue;
      }
      std::int64_t cursor = topology.row_ptr[center];
      for (const int neighbor : nlist[static_cast<size_t>(row)]) {
        if (neighbor < 0 || neighbor >= nall) {
          continue;
        }
        std::int64_t source = neighbor;
        if (fold_to_local) {
          source = mapping[static_cast<size_t>(neighbor)];
          // Folding is single-domain, where every extended atom has an owner
          // among the local ones. An owner outside that range marks a mapping
          // that was never filled, not a neighbour to skip: skipping would
          // discard the whole halo and leave a quietly incomplete graph.
          if (source < 0 || source >= nloc) {
            throw deepmd::deepmd_exception(
                "extended atom " + std::to_string(neighbor) + " of " +
                std::to_string(nall) + " maps to owner " +
                std::to_string(source) + ", which is not one of the " +
                std::to_string(nloc) +
                " local atoms; under LAMMPS an owner for every extended atom "
                "is what 'atom_modify map yes' supplies");
          }
        }
        topology.source_ext[cursor] = static_cast<std::int32_t>(neighbor);
        topology.source_node[cursor] = static_cast<std::int32_t>(source);
        ++cursor;
      }
    }
  });
  return topology;
}

/// Upload only the cached topology. The destination of each skin edge is
/// implicit in the host rows and expands once on the model device.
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

// Both the host assembler and a device producer can supply a sorted,
// destination-major prefix. The registered implementation groups sources.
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
    const bool with_source_csr) {
  const auto [vec, mask] =
      skinDisplacements(source_ext, index.select(0, 1), coord, rcut);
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

/// Return whether an edge survives the cutoff and the type exclusion.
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
  const double rr = dx * dx + dy * dy + dz * dz;
  return rr > 1e-10 && rr <= rcut_squared;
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
 * Two masked edges terminate the payload so that the exported graph never
 * observes an empty edge axis.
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
 * @return The graph pack, with an identity destination permutation.
 */
template <typename VALUETYPE>
inline GraphTensorPack assembleGraph(const SkinTopology& topology,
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
  const std::int64_t* skin_row_ptr = topology.row_ptr.data();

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
        if (detail::edge_survives(coord, source_ext[edge], node, rcut_squared,
                                  dx, dy, dz) &&
            detail::pair_kept(keep_table, atype, source_node[edge], node,
                              ntypes)) {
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
  const std::int64_t edge_count = real_edges + 2;

  // === Step 2. Allocate the payload and write it in place ===
  const auto vec_options = torch::TensorOptions().dtype(
      edge_vec_fp32 ? torch::kFloat32 : torch::kFloat64);
  at::Tensor edge_index = torch::empty({2, edge_count}, index_options);
  at::Tensor edge_vec = torch::empty({edge_count, 3}, vec_options);
  at::Tensor edge_mask =
      torch::empty({edge_count}, torch::TensorOptions().dtype(torch::kBool));
  std::int64_t* source_out = edge_index.data_ptr<std::int64_t>();
  std::int64_t* destination_out = source_out + edge_count;
  bool* mask_out = edge_mask.data_ptr<bool>();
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
        if (!detail::edge_survives(coord, source_ext[edge], node, rcut_squared,
                                   dx, dy, dz) ||
            !detail::pair_kept(keep_table, atype, source_node[edge], node,
                               ntypes)) {
          continue;
        }
        source_out[cursor] = source_node[edge];
        destination_out[cursor] = node;
        mask_out[cursor] = true;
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
    destination_out[slot] = 0;
    mask_out[slot] = false;
    if (vec_f32 != nullptr) {
      vec_f32[slot * 3] = vec_f32[slot * 3 + 1] = vec_f32[slot * 3 + 2] = 0.0F;
    } else {
      vec_f64[slot * 3] = vec_f64[slot * 3 + 1] = vec_f64[slot * 3 + 2] = 0.0;
    }
  }

  // === Step 3. Publish the row pointers and the two permutations ===
  GraphTensorPack pack;
  pack.edge_index = edge_index.to(device);
  pack.edge_vec = edge_vec.to(device);
  pack.edge_mask = edge_mask.to(device);
  // Destination grouping is structural here, so the permutation is the
  // identity and is left empty: the consumers read the rows directly, and
  // materializing it would cost eight bytes per edge -- 157 MB on a
  // 125,000-atom system -- of pure redundancy, allocated and filled every step.
  pack.destination_order = torch::empty({0}, index_options.device(device));
  pack.destination_row_ptr = offsets.to(device);
  if (with_source_csr) {
    // The operator library owns the source view: its grouping is the same
    // threaded counting sort the Python graph builders use, and the payload
    // already satisfies its destination-major precondition.
    std::tie(std::ignore, std::ignore, pack.source_order, pack.source_row_ptr) =
        graphCSR(edge_index, node_count, real_edges);
    pack.source_order = pack.source_order.to(device);
    pack.source_row_ptr = pack.source_row_ptr.to(device);
  } else {
    // The consumer never reads the source views; the axes still have to exist.
    pack.source_row_ptr = pack.destination_row_ptr;
    pack.source_order = pack.destination_order;
  }
  return pack;
}

}  // namespace deepmd
