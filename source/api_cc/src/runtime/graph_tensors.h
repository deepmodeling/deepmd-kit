// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <torch/torch.h>
#include <torch/version.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#ifdef USE_MPI
#include <mpi.h>
#endif
#include <limits>
#include <set>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "canonical_graph.h"
#include "common.h"
#include "neighbor_list.h"

namespace deepmd {

// Border operators receive the MPI handle by value in an aligned int64
// slot. Compact canonical halos instead carry the address of the handle.
inline at::Tensor border_communicator(const void* world) {
  std::int64_t slot = 0;
#ifdef USE_MPI
  static_assert(sizeof(MPI_Comm) <= sizeof(slot));
  if (world) {
    std::memcpy(&slot, world, sizeof(MPI_Comm));
  }
#endif
  return torch::full(
      {1}, slot,
      torch::TensorOptions().device(torch::kCPU).dtype(torch::kInt64));
}

struct EdgeTensorPack {
  torch::Tensor edge_index;
  torch::Tensor edge_vec;
  torch::Tensor edge_index_ext;
  torch::Tensor edge_mask;
};

/**
 * @brief Build compact edge tensors from a neighbor list.
 *
 * The returned tensors are aligned by edge:
 * - edge_index uses flattened local-atom indices and drives descriptor message
 *   passing.
 * - edge_index_ext uses flattened extended-atom indices and drives force and
 *   virial scatter.
 * - edge_mask marks physical edges. When geometry is requested, two masked
 *   dummy edges are appended so the exported graph never observes a singular
 *   edge dimension.
 *
 * @param nlist Neighbor-list rows.  By default row i is center atom i; callers
 *   that compact LAMMPS rows must pass row_centers.
 * @param coord Extended coordinates shaped as nall x 3.
 * @param mapping Extended-to-local atom map with length nall.
 * @param nloc Number of local atoms.
 * @param nall Number of extended atoms.
 * @param device Target device for the returned tensors.
 * @param with_geometry Whether to also materialize edge_vec, edge_mask and
 *   model-input dummy edges. The cached LAMMPS path keeps only the real skin
 *   topology and compacts it on-device every step, so it passes ``false``.
 *   The returned edge_vec and edge_mask are left undefined in that case.
 * @param row_centers Optional center atom index for each neighbor-list row.
 * @param fold_to_local Whether edge_index folds ghost neighbours onto their
 *   local owners via ``mapping`` (single-domain message passing). When false,
 *   edge_index indexes the extended atoms directly and coincides with
 *   edge_index_ext; this is the multi-rank with-comm convention where ghost
 *   node features are exchanged across ranks rather than gathered locally.
 */
template <typename VALUETYPE>
inline EdgeTensorPack createEdgeTensors(
    const std::vector<std::vector<int>>& nlist,
    const std::vector<VALUETYPE>& coord,
    const std::vector<std::int64_t>& mapping,
    const int nloc,
    const int nall,
    const torch::Device& device,
    const bool with_geometry = true,
    const std::vector<int>* row_centers = nullptr,
    const bool fold_to_local = true) {
  // Folding reads an owner for every extended atom, so a mapping shorter than
  // that is a caller error rather than a degraded input: indexing it would be
  // out of bounds, and the out-of-range owners it appears to yield would drop
  // the corresponding edges one by one, leaving a quietly incomplete graph.
  if (fold_to_local && mapping.size() < static_cast<size_t>(nall)) {
    throw deepmd::deepmd_exception(
        "folding ghost neighbours onto their local owners needs an owner for "
        "each of the " +
        std::to_string(nall) + " extended atoms, but the mapping holds " +
        std::to_string(mapping.size()) +
        "; under LAMMPS this is what 'atom_modify map yes' supplies");
  }
  std::vector<std::int64_t> src;
  std::vector<std::int64_t> dst;
  std::vector<std::int64_t> src_ext;
  std::vector<std::int64_t> dst_ext;
  std::vector<VALUETYPE> edge_vec;
  size_t reserve_size = with_geometry ? 2 : 0;
  for (const auto& row : nlist) {
    reserve_size += row.size();
  }
  src.reserve(reserve_size);
  dst.reserve(reserve_size);
  src_ext.reserve(reserve_size);
  dst_ext.reserve(reserve_size);
  if (with_geometry) {
    edge_vec.reserve(reserve_size * 3);
  }

  // Real edges: use row_centers when LAMMPS has compacted away empty rows.
  for (int ii = 0; ii < static_cast<int>(nlist.size()); ++ii) {
    if (row_centers != nullptr &&
        static_cast<size_t>(ii) >= row_centers->size()) {
      continue;
    }
    const int center =
        row_centers == nullptr ? ii : (*row_centers)[static_cast<size_t>(ii)];
    if (center < 0 || center >= nloc || center >= nall) {
      continue;
    }
    const size_t center_offset = static_cast<size_t>(center) * 3;
    for (const int jj : nlist[ii]) {
      if (jj < 0 || jj >= nall) {
        continue;
      }
      // edge_index source: the local owner (folded) for single-domain message
      // passing, or the extended atom itself for the multi-rank with-comm
      // convention where ghost features are exchanged across ranks.
      std::int64_t src_node;
      if (fold_to_local) {
        const std::int64_t src_local = mapping[static_cast<size_t>(jj)];
        // Folding is single-domain, where every extended atom has an owner
        // among the local ones. An owner outside that range therefore marks a
        // mapping that was never filled, not a neighbour to skip: skipping
        // would discard every ghost edge and leave a graph that is quietly
        // missing the whole halo.
        if (src_local < 0 || src_local >= nloc) {
          throw deepmd::deepmd_exception(
              "extended atom " + std::to_string(jj) + " of " +
              std::to_string(nall) + " maps to owner " +
              std::to_string(src_local) + ", which is not one of the " +
              std::to_string(nloc) +
              " local atoms; under LAMMPS an owner for every extended atom is "
              "what 'atom_modify map yes' supplies");
        }
        src_node = src_local;
      } else {
        src_node = jj;
      }
      const size_t neighbor_offset = static_cast<size_t>(jj) * 3;
      const VALUETYPE dx = coord[neighbor_offset] - coord[center_offset];
      const VALUETYPE dy =
          coord[neighbor_offset + 1] - coord[center_offset + 1];
      const VALUETYPE dz =
          coord[neighbor_offset + 2] - coord[center_offset + 2];
      const VALUETYPE rr = dx * dx + dy * dy + dz * dz;
      if (rr <= static_cast<VALUETYPE>(1e-10)) {
        continue;
      }
      src.push_back(src_node);
      dst.push_back(center);
      src_ext.push_back(jj);
      dst_ext.push_back(center);
      if (with_geometry) {
        edge_vec.push_back(dx);
        edge_vec.push_back(dy);
        edge_vec.push_back(dz);
      }
    }
  }

  const size_t real_edges = src.size();
  if (with_geometry) {
    // Dummy edges keep exported edge tensors non-empty without affecting
    // output.
    for (int ii = 0; ii < 2; ++ii) {
      src.push_back(0);
      dst.push_back(0);
      src_ext.push_back(0);
      dst_ext.push_back(0);
      edge_vec.push_back(0);
      edge_vec.push_back(0);
      edge_vec.push_back(0);
    }
  }
  const size_t nedge = src.size();
  std::vector<std::int64_t> edge_index(2 * nedge);
  std::vector<std::int64_t> edge_index_ext(2 * nedge);
  // Materialize local-owner and extended scatter index spaces side by side.
  for (size_t ii = 0; ii < nedge; ++ii) {
    edge_index[ii] = src[ii];
    edge_index[nedge + ii] = dst[ii];
    edge_index_ext[ii] = src_ext[ii];
    edge_index_ext[nedge + ii] = dst_ext[ii];
  }

  auto int_options = torch::TensorOptions().dtype(torch::kInt64);
  EdgeTensorPack pack;
  if (nedge == 0) {
    pack.edge_index = torch::empty({2, 0}, int_options).to(device);
    pack.edge_index_ext = torch::empty({2, 0}, int_options).to(device);
  } else {
    pack.edge_index =
        torch::from_blob(edge_index.data(),
                         {2, static_cast<std::int64_t>(nedge)}, int_options)
            .clone()
            .to(device);
    pack.edge_index_ext =
        torch::from_blob(edge_index_ext.data(),
                         {2, static_cast<std::int64_t>(nedge)}, int_options)
            .clone()
            .to(device);
  }
  if (with_geometry) {
    pack.edge_vec =
        torch::from_blob(
            edge_vec.data(), {static_cast<std::int64_t>(nedge), 3},
            torch::TensorOptions().dtype(std::is_same<VALUETYPE, float>::value
                                             ? torch::kFloat32
                                             : torch::kFloat64))
            .clone()
            .to(device);
    std::vector<std::uint8_t> edge_mask(nedge, 0);
    std::fill(edge_mask.begin(), edge_mask.begin() + real_edges,
              static_cast<std::uint8_t>(1));
    pack.edge_mask =
        torch::from_blob(edge_mask.data(), {static_cast<std::int64_t>(nedge)},
                         torch::TensorOptions().dtype(torch::kUInt8))
            .clone()
            .to(torch::kBool)
            .to(device);
  }
  return pack;
}

/// Compute displacements and the model-cutoff mask in extended atom space.
inline std::pair<torch::Tensor, torch::Tensor> skinDisplacements(
    const torch::Tensor& src_ext,
    const torch::Tensor& dst_ext,
    const torch::Tensor& coord,
    const double rcut) {
  const auto flat = coord.reshape({-1, 3});
  const auto vec =
      flat.index_select(0, src_ext).sub_(flat.index_select(0, dst_ext));
  // A fixed accumulation order keeps the FP64 cutoff test independent of
  // the parallel reduction layout.
  const auto dx = vec.select(1, 0);
  const auto dy = vec.select(1, 1);
  const auto dz = vec.select(1, 2);
  const auto rr = (dy * dy).addcmul_(dx, dx).addcmul_(dz, dz);
  return {vec, (rr > 1e-10) & (rr <= rcut * rcut)};
}

/**
 * @brief Compact a cached LAMMPS skin topology to the current cutoff edge set.
 *
 * LAMMPS rebuilds neighbor topology only when its skin list is refreshed.  The
 * SeZM lower graph, however, should see only the current model-cutoff edges.
 * This helper keeps the cached skin topology immutable, recomputes edge
 * vectors from the current coordinates on the target device, filters by
 * ``rr <= rcut**2``, then appends the two masked dummy edges required by the
 * exported graph contract.
 */
inline EdgeTensorPack compactEdgeTensors(const torch::Tensor& edge_index,
                                         const torch::Tensor& edge_index_ext,
                                         const torch::Tensor& coord,
                                         const double rcut) {
  const auto [edge_vec_all, keep] = skinDisplacements(
      edge_index_ext.select(0, 0), edge_index_ext.select(0, 1), coord, rcut);
  const auto real_idx = torch::nonzero(keep).reshape({-1});

  EdgeTensorPack pack;
  const auto real_edge_index = edge_index.index_select(1, real_idx);
  const auto real_edge_index_ext = edge_index_ext.index_select(1, real_idx);
  const auto real_edge_vec = edge_vec_all.index_select(0, real_idx);

  const auto dummy_index = torch::zeros({2, 2}, edge_index.options());
  const auto dummy_vec = torch::zeros({2, 3}, edge_vec_all.options());
  pack.edge_index = torch::cat({real_edge_index, dummy_index}, 1);
  pack.edge_index_ext = torch::cat({real_edge_index_ext, dummy_index}, 1);
  pack.edge_vec = torch::cat({real_edge_vec, dummy_vec}, 0);

  const auto real_mask = torch::ones(
      {real_idx.size(0)},
      torch::TensorOptions().dtype(torch::kBool).device(coord.device()));
  const auto dummy_mask = torch::zeros({2}, real_mask.options());
  pack.edge_mask = torch::cat({real_mask, dummy_mask}, 0);
  return pack;
}

struct GraphTensorPack {
  torch::Tensor atype;
  torch::Tensor n_node;
  torch::Tensor n_local;
  torch::Tensor edge_index;
  torch::Tensor edge_vec;
  torch::Tensor edge_mask;
  torch::Tensor destination_order;
  torch::Tensor destination_row_ptr;
  torch::Tensor source_order;
  torch::Tensor source_row_ptr;
};

struct CanonicalGraphTensorPack {
  torch::Tensor atype;
  torch::Tensor n_node;
  torch::Tensor n_local;
  torch::Tensor source;
  torch::Tensor edge_vec;
  torch::Tensor destination_row_ptr;
  torch::Tensor source_row_ptr;
  torch::Tensor source_order;
};

/** Expose typed canonical indices as a zero-copy byte carrier for AOTInductor.
 */
inline torch::Tensor canonicalIndexBytes(const torch::Tensor& index) {
  auto shape = index.sizes().vec();
  shape.push_back(index.element_size());
  return index.view(torch::kUInt8).view(shape);
}

/// The compact ABI reserves at least two edge slots. Padding belongs to
/// neither CSR view, and its source permutation is the identity.
inline CanonicalGraphTensorPack padCanonicalGraph(
    CanonicalGraphTensorPack graph) {
  const auto count = graph.source.size(0);
  if (count < 2) {
    const auto padding = 2 - count;
    graph.source = torch::cat(
        {graph.source, torch::zeros({padding}, graph.source.options())});
    graph.edge_vec = torch::cat(
        {graph.edge_vec, torch::zeros({padding, 3}, graph.edge_vec.options())});
    if (graph.source_order.defined()) {
      graph.source_order =
          torch::cat({graph.source_order,
                      torch::arange(count, 2, graph.source_order.options())});
    }
  }
  if (!graph.source_order.defined()) {
    // The lower accepts two zero entries for each unused source view.
    graph.source_row_ptr =
        torch::zeros({2}, graph.destination_row_ptr.options());
    graph.source_order = graph.source_row_ptr;
  }
  return graph;
}

inline CanonicalGraphTensorPack compactCanonicalGraph(
    const GraphTensorPack& graph) {
  const auto count =
      graph.destination_row_ptr.select(0, -1).item<std::int64_t>();
  const auto index_type =
      canonical_index_width(graph.atype.size(0)) == DP_CANONICAL_INDEX32
          ? torch::kInt32
          : torch::kInt64;
  // Only the compact payload crosses devices when the host assembled the graph.
  const auto device = graph.atype.device();
  return padCanonicalGraph(
      {graph.atype, graph.n_node, graph.n_local,
       graph.edge_index.select(0, 0)
           .slice(0, 0, count)
           .to(index_type)
           .to(device),
       graph.edge_vec.slice(0, 0, count).to(torch::kFloat32).to(device),
       graph.destination_row_ptr.to(device), graph.source_row_ptr.to(device),
       graph.source_order.slice(0, 0, count).to(device)});
}

/**
 * @brief Group an edge axis by a node-valued key.
 *
 * The key of a masked edge is taken to be ``node_count``, so masked entries
 * land in one bucket past the last node and therefore form the suffix of the
 * permutation, outside every CSR row. The grouping is a stable counting sort:
 * the keys are bounded node indices, so sorting them comparison-wise costs a
 * factor of log(E) that a histogram and a prefix sum do not. On a
 * production-sized neighbor list that factor is the dominant cost of a
 * molecular-dynamics step -- two comparison sorts over a few million edges are
 * single-threaded and outweigh the model itself.
 *
 * @param key Node index of each edge, length ``edge_count``.
 * @param mask Real-edge mask, length ``edge_count``, or null when every edge
 *   is real.
 * @param edge_count Number of edge slots.
 * @param node_count Number of nodes.
 * @param row_ptr Receives the CSR offsets, length ``node_count + 1``.
 * @param order Receives the grouped permutation, length ``edge_count``.
 */
inline void groupEdgesByNode(const std::int64_t* key,
                             const bool* mask,
                             const std::int64_t edge_count,
                             const std::int64_t node_count,
                             torch::Tensor& row_ptr,
                             torch::Tensor& order) {
  const auto options = torch::TensorOptions().dtype(torch::kInt64);
  row_ptr = torch::empty({node_count + 1}, options);
  order = torch::empty({edge_count}, options);
  std::vector<std::int64_t> cursor(node_count + 2, 0);
  for (std::int64_t edge = 0; edge < edge_count; ++edge) {
    const std::int64_t bucket =
        (mask == nullptr || mask[edge]) ? key[edge] : node_count;
    ++cursor[bucket + 1];
  }
  for (std::int64_t bucket = 0; bucket < node_count + 1; ++bucket) {
    cursor[bucket + 1] += cursor[bucket];
  }
  std::int64_t* row_data = row_ptr.data_ptr<std::int64_t>();
  std::copy(cursor.begin(), cursor.begin() + node_count + 1, row_data);
  std::int64_t* order_data = order.data_ptr<std::int64_t>();
  for (std::int64_t edge = 0; edge < edge_count; ++edge) {
    const std::int64_t bucket =
        (mask == nullptr || mask[edge]) ? key[edge] : node_count;
    order_data[cursor[bucket]++] = edge;
  }
}

/**
 * @brief Build CSR views with device-native tensor operations.
 *
 * This path preserves the payload device. It is used when host pointers cannot
 * access the edge tensors, while CPU payloads use the linear counting sort in
 * @ref groupEdgesByNode.
 */
inline void buildGraphCSRWithTensorOps(GraphTensorPack& pack,
                                       const std::int64_t node_count,
                                       const bool destination_sorted) {
  const auto index = pack.edge_index.to(torch::kInt64).contiguous();
  const auto mask = pack.edge_mask.to(torch::kBool).contiguous();
  const auto real_index = torch::nonzero(mask).reshape({-1});
  const auto padding_index =
      torch::nonzero(torch::logical_not(mask)).reshape({-1});
  const auto real_destination = index.select(0, 1).index_select(0, real_index);
  const auto real_source = index.select(0, 0).index_select(0, real_index);
  const auto destination_counts =
      torch::bincount(real_destination, {}, node_count);
  const auto source_counts = torch::bincount(real_source, {}, node_count);
  const auto zero = torch::zeros({1}, destination_counts.options());
  pack.destination_row_ptr =
      torch::cat({zero, torch::cumsum(destination_counts, 0)})
          .to(torch::kInt64)
          .contiguous();
  pack.source_row_ptr = torch::cat({zero, torch::cumsum(source_counts, 0)})
                            .to(torch::kInt64)
                            .contiguous();
  if (destination_sorted) {
    pack.destination_order = torch::arange(index.size(1), real_index.options());
  } else {
    const auto real_destination_order =
        torch::argsort(real_destination, 0, false);
    pack.destination_order =
        torch::cat(
            {real_index.index_select(0, real_destination_order), padding_index})
            .contiguous();
  }
  const auto real_source_order = torch::argsort(real_source, 0, false);
  pack.source_order =
      torch::cat({real_index.index_select(0, real_source_order), padding_index})
          .contiguous();
}

/**
 * @brief Build destination/source CSR views of an edge pack.
 *
 * Both views store permutations into the original edge payload. Masked
 * padding entries form the suffix of each permutation.
 *
 * ``destination_sorted`` requires a destination-grouped real-edge prefix and
 * a masked suffix. The destination permutation is the identity in this layout.
 */
inline void buildGraphCSR(GraphTensorPack& pack,
                          const std::int64_t node_count,
                          const bool destination_sorted = false) {
  if (!pack.edge_index.device().is_cpu()) {
    buildGraphCSRWithTensorOps(pack, node_count, destination_sorted);
    return;
  }
  const auto index = pack.edge_index.to(torch::kInt64).contiguous();
  const auto mask = pack.edge_mask.to(torch::kBool).contiguous();
  const std::int64_t edge_count = index.size(1);
  const bool* mask_data = mask.const_data_ptr<bool>();
  torch::Tensor destination_order;
  groupEdgesByNode(index.const_data_ptr<std::int64_t>() + edge_count, mask_data,
                   edge_count, node_count, pack.destination_row_ptr,
                   destination_order);
  groupEdgesByNode(index.const_data_ptr<std::int64_t>(), mask_data, edge_count,
                   node_count, pack.source_row_ptr, pack.source_order);
  pack.destination_order =
      destination_sorted
          ? torch::arange(edge_count,
                          torch::TensorOptions().dtype(torch::kInt64))
          : destination_order;
}

inline void buildGraphCSR(GraphTensorPack& pack) {
  buildGraphCSR(pack, pack.atype.size(0));
}

/**
 * @brief Reorder an edge payload into destination-major form and build CSR.
 *
 * The same permutation is applied to every edge field. Masked entries move to
 * the suffix, and the resulting destination permutation is the identity.
 */
inline void canonicalizeGraphPayload(GraphTensorPack& pack,
                                     const std::int64_t node_count) {
  if (!pack.edge_index.device().is_cpu()) {
    const auto destination = pack.edge_index.select(0, 1);
    const auto padding_node = torch::full_like(destination, node_count);
    const auto destination_key =
        torch::where(pack.edge_mask, destination, padding_node);
    const auto order =
        torch::argsort(destination_key, /*stable=*/true, 0, false);
    pack.edge_index = pack.edge_index.index_select(1, order).contiguous();
    pack.edge_vec = pack.edge_vec.index_select(0, order).contiguous();
    pack.edge_mask = pack.edge_mask.index_select(0, order).contiguous();
    buildGraphCSR(pack, node_count, /*destination_sorted=*/true);
    return;
  }
  const auto index = pack.edge_index.to(torch::kInt64).contiguous();
  const auto mask = pack.edge_mask.to(torch::kBool).contiguous();
  const std::int64_t edge_count = index.size(1);
  torch::Tensor row_ptr;
  torch::Tensor order;
  groupEdgesByNode(index.const_data_ptr<std::int64_t>() + edge_count,
                   mask.const_data_ptr<bool>(), edge_count, node_count, row_ptr,
                   order);
  pack.edge_index = pack.edge_index.index_select(1, order).contiguous();
  pack.edge_vec = pack.edge_vec.index_select(0, order).contiguous();
  pack.edge_mask = pack.edge_mask.index_select(0, order).contiguous();
  buildGraphCSR(pack, node_count, /*destination_sorted=*/true);
}

/**
 * @brief Build NeighborGraph input tensors from a host neighbor list
 *        (single-rank, dynamic edge axis).
 *
 * The graph carries one node per owned atom in a folded domain and one
 * per extended atom in a distributed domain. Geometry always uses the
 * extended coordinates, including periodic images.
 *
 * @param nlist Neighbor-list rows (local idx into the extended set).
 * @param coord Extended coordinates shaped as nall x 3.
 * @param atype_ext Extended atom types, length nall.  Node types are taken from
 *   the extended types (NOT ``atype[mapping]``); for single-rank ghost-free
 *   this is just ``atype_ext[0:nloc]``; an extended graph also carries the halo
 *   types directly.
 * @param mapping Extended-to-local atom map, length nall.
 * @param nloc Number of local atoms.
 * @param nall Number of extended atoms.
 * @param rcut Model cutoff (edges with ``rr > rcut**2`` are dropped).
 * @param device Target device for the returned tensors.
 * @param row_centers Optional center atom index for each neighbor-list row
 *   (LAMMPS compacts away empty rows); ``nullptr`` means row i is center i.
 * @param fold_to_local Whether ghost neighbours are folded onto their local
 *   owners (single-rank, ``N == nloc``, ``n_node = [nloc]``, node types from
 *   ``atype_ext[0:nloc]``) or kept as distinct extended nodes (multi-rank,
 *   ``N == nall``, ``n_node = [nall]``, node types from the full ``atype_ext``
 *   including the real halo types). In the multi-rank
 *   case ``edge_index`` indexes the extended atoms directly, so ghost reaction
 *   forces land on the ghost rows and are folded to their owners by LAMMPS
 *   reverse-comm; a message-passing model refreshes the ghost-node features
 *   inside the program it runs on these tensors.
 */
template <typename VALUETYPE>
inline GraphTensorPack buildGraphTensors(
    const std::vector<std::vector<int>>& nlist,
    const std::vector<VALUETYPE>& coord,
    const std::vector<int>& atype_ext,
    const std::vector<std::int64_t>& mapping,
    const int nloc,
    const int nall,
    const double rcut,
    const torch::Device& device,
    const std::vector<int>* row_centers = nullptr,
    const bool fold_to_local = true) {
  auto int_options = torch::TensorOptions().dtype(torch::kInt64);

  // 1. Cached-style topology only (no geometry): when fold_to_local=true,
  //    edge_index folds ghost neighbours onto their local owners (single-rank);
  //    when false, edge_index indexes the extended atoms directly (multi-rank).
  //    edge_index_ext always keeps extended indices for the on-device geometry
  //    recompute.
  const EdgeTensorPack topology =
      createEdgeTensors(nlist, coord, mapping, nloc, nall, device,
                        /*with_geometry=*/false, row_centers, fold_to_local);

  // 2. Recompute geometry from the current coords on-device, filter by rcut and
  //    append the two masked dummy edges.  The model is compiled for float64
  //    inputs, so compute displacements in double precision.
  std::vector<double> coord_d(coord.begin(), coord.end());
  at::Tensor coord_tensor =
      torch::from_blob(coord_d.data(), {static_cast<std::int64_t>(nall), 3},
                       torch::TensorOptions().dtype(torch::kFloat64))
          .clone()
          .to(device);
  const EdgeTensorPack edges = compactEdgeTensors(
      topology.edge_index, topology.edge_index_ext, coord_tensor, rcut);

  GraphTensorPack pack;
  pack.edge_index = edges.edge_index;  // (2, E): local-folded or extended
  pack.edge_vec = edges.edge_vec;      // (E, 3) neighbour - center
  pack.edge_mask = edges.edge_mask;    // (E,) bool
  // Single-rank: N == nloc (ghosts folded onto owners).  Multi-rank: N == nall
  // (ghosts are distinct nodes whose features come from their real halo types).
  const std::int64_t n_node_count = fold_to_local ? nloc : nall;
  pack.n_node = torch::full({1}, n_node_count, int_options).to(device);
  pack.n_local = torch::full({1}, nloc, int_options).to(device);
  // Node types from the extended types (NOT atype[mapping]): the local slice
  // for single-rank, the full extended set (incl. real halo types) for
  // multi-rank.
  std::vector<std::int64_t> atype_nodes(atype_ext.begin(),
                                        atype_ext.begin() + n_node_count);
  pack.atype = torch::from_blob(atype_nodes.data(), {n_node_count}, int_options)
                   .clone()
                   .to(device);
  return pack;
}

/**
 * @brief Extend owned parameters to the physical graph node axis.
 *
 * External inputs contain only local parameters. The program receives
 * shape (N, daparam), including zero rows for ghosts, even on partitions
 * with no local atoms. The owned-node mask excludes ghost energies.
 * In a virtual-spin graph each physical atom supplies one parameter row.
 */
inline at::Tensor extend_graph_aparam(const at::Tensor& aparam_tensor,
                                      std::int64_t n_node_count,
                                      std::int64_t nlocal,
                                      std::int64_t daparam) {
  if (daparam <= 0) {
    return aparam_tensor;  // model has no aparam input; passed through empty
  }
  if (aparam_tensor.numel() == 0) {
    if (nlocal > 0) {
      throw deepmd::deepmd_exception(
          "aparam is required (dim_aparam=" + std::to_string(daparam) +
          ") but no values were provided on a rank owning " +
          std::to_string(nlocal) + " atoms.");
    }
    // ghost-only rank: there are no owned rows to supply; zeros are inert
    // under the owned-node mask but the artifact needs the full node axis.
    return torch::zeros({n_node_count, daparam}, aparam_tensor.options());
  }
  if (aparam_tensor.numel() != nlocal * daparam) {
    throw deepmd::deepmd_exception(
        "aparam holds " + std::to_string(aparam_tensor.numel()) +
        " values but the graph route expects nlocal * dim_aparam = " +
        std::to_string(nlocal) + " * " + std::to_string(daparam) + ".");
  }
  at::Tensor owned = aparam_tensor.reshape({nlocal, daparam});
  if (nlocal == n_node_count) {
    return owned;  // single-rank / folded graph: nothing to pad
  }
  at::Tensor padded =
      torch::zeros({n_node_count, daparam}, aparam_tensor.options());
  padded.slice(0, 0, nlocal).copy_(owned);
  return padded;
}

/// Graph programs consume one row of atomic parameters per physical node.
inline void check_graph_aparam_flat(const at::Tensor& aparam,
                                    std::int64_t daparam,
                                    const char* where) {
  if (daparam <= 0) {
    return;
  }
  if (aparam.dim() != 2 || aparam.size(1) != daparam) {
    std::ostringstream oss;
    oss << where
        << ": graph-route aparam must be flat (N, daparam) on the node axis "
           "(produce it with extend_graph_aparam); got a rank-"
        << aparam.dim() << " tensor of shape " << aparam.sizes()
        << " for daparam = " << daparam << ".";
    throw deepmd::deepmd_exception(oss.str());
  }
}

/**
 * @brief Clear edges excluded by the model's pair-type table.
 *
 * An undefined table keeps the input mask unchanged. Otherwise the flattened
 * table uses center_type * (ntypes + 1) + neighbor_type as its index.
 */
inline torch::Tensor applyPairExclusion(const torch::Tensor& edge_index,
                                        const torch::Tensor& edge_mask,
                                        const torch::Tensor& atype,
                                        const torch::Tensor& type_mask_table,
                                        const int ntypes) {
  if (!type_mask_table.defined()) {
    return edge_mask;
  }
  const auto src = edge_index.index({0});  // (E,) neighbour
  const auto dst = edge_index.index({1});  // (E,) center
  const auto src_t = atype.index_select(0, src);
  const auto dst_t = atype.index_select(0, dst);
  // type_ij = atype[dst] * (ntypes + 1) + atype[src]  (matches Python)
  const auto type_ij = dst_t * (ntypes + 1) + src_t;
  const auto keep = type_mask_table.index_select(0, type_ij).to(torch::kBool);
  return torch::logical_and(edge_mask, keep);
}

}  // namespace deepmd
