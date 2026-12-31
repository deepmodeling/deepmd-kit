// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <initializer_list>
#include <utility>
#include <vector>

#include "canonical_graph.h"
#include "errors.h"

namespace deepmd::runtime {

inline constexpr std::int64_t kMinCanonicalEdges = 2;

/// Compute displacements and the model-cutoff mask in extended atom space.
inline std::pair<torch::Tensor, torch::Tensor> skin_displacements(
    const torch::Tensor& src_ext,
    const torch::Tensor& dst_ext,
    const torch::Tensor& coord,
    const double rcut) {
  const auto flat = coord.reshape({-1, 3});
  const auto vec =
      flat.index_select(0, src_ext).sub_(flat.index_select(0, dst_ext));
  // Match the host cutoff with separately rounded squares and a fixed
  // accumulation order independent of the parallel reduction layout.
  const auto rr = vec.select(1, 0).square();
  rr.add_(vec.select(1, 1).square());
  rr.add_(vec.select(1, 2).square());
  // A periodic image has its own extended row even when it has the
  // same owner as the center. Coincident distinct rows remain neighbors.
  return {vec, (src_ext != dst_ext) & (rr <= rcut * rcut)};
}

struct GraphFields {
  torch::Tensor atype;
  torch::Tensor n_node;
  torch::Tensor n_local;
  torch::Tensor edge_index;
  torch::Tensor edge_vec;
  torch::Tensor edge_mask;
};

struct GraphTensorPack : GraphFields {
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
inline torch::Tensor canonical_index_bytes(const torch::Tensor& index) {
  auto shape = index.sizes().vec();
  shape.push_back(index.element_size());
  return index.view(torch::kUInt8).view(shape);
}

/// The compact ABI reserves at least two edge slots. Padding belongs to
/// neither CSR view, and its source permutation is the identity.
inline CanonicalGraphTensorPack pad_canonical_graph(
    CanonicalGraphTensorPack graph) {
  const auto count = graph.source.size(0);
  if (count < kMinCanonicalEdges) {
    const auto padding = kMinCanonicalEdges - count;
    graph.source = torch::cat(
        {graph.source, torch::zeros({padding}, graph.source.options())});
    graph.edge_vec = torch::cat(
        {graph.edge_vec, torch::zeros({padding, 3}, graph.edge_vec.options())});
    if (graph.source_order.defined()) {
      graph.source_order = torch::cat(
          {graph.source_order, torch::arange(count, kMinCanonicalEdges,
                                             graph.source_order.options())});
    }
  }
  if (!graph.source_order.defined()) {
    // The lower accepts two zero entries for each unused source view.
    graph.source_row_ptr =
        torch::zeros({kMinCanonicalEdges}, graph.destination_row_ptr.options());
    graph.source_order = graph.source_row_ptr;
  }
  return graph;
}

/**
 * @brief Clear edges excluded by the model's pair-type table.
 *
 * An undefined table keeps the input mask unchanged. Otherwise the flattened
 * table uses center_type * (ntypes + 1) + neighbor_type as its index.
 */
inline torch::Tensor apply_pair_mask(const torch::Tensor& edge_index,
                                     const torch::Tensor& edge_mask,
                                     const torch::Tensor& atype,
                                     const torch::Tensor& keep_table,
                                     const int ntypes) {
  if (!keep_table.defined()) {
    return edge_mask;
  }
  const auto src = edge_index.index({0});  // (E,) neighbour
  const auto dst = edge_index.index({1});  // (E,) center
  // Padding selects the table's last row or column. It is independent of
  // the edge mask, including for masked slots that still index a node.
  const auto types = at::where(atype < 0, ntypes, atype);
  const auto src_t = types.index_select(0, src);
  const auto dst_t = types.index_select(0, dst);
  const auto type_ij = dst_t * (ntypes + 1) + src_t;
  const auto keep = keep_table.index_select(0, type_ij).to(torch::kBool);
  return torch::logical_and(edge_mask, keep);
}

// The program reads the position of each center, and image geometry only
// when a descriptor or a strain derivative needs it in a second precision.
// An owner index exchanges features locally without merging image forces.
struct RankedGraphTensorPack : GraphFields {
  at::Tensor centers, displacements, sources, coord, token_mask, owner_index;
};

// AOTInductor consumes only the defined tensor fields in signature order.
inline void append_defined(std::vector<at::Tensor>& inputs,
                           std::initializer_list<const at::Tensor*> fields) {
  for (const auto* field : fields) {
    if (field->defined()) {
      inputs.push_back(*field);
    }
  }
}

struct GraphConditions {
  at::Tensor spin, fparam, aparam, charge_spin;

  void append(std::vector<at::Tensor>& inputs) const {
    append_defined(inputs, {&spin, &fparam, &aparam, &charge_spin});
  }
};

inline std::vector<at::Tensor> graph_prefix(const GraphFields& graph) {
  std::vector<at::Tensor> inputs;
  inputs.reserve(16);
  inputs.push_back(graph.atype);
  inputs.push_back(graph.n_node);
  inputs.push_back(graph.n_local);
  inputs.push_back(graph.edge_index);
  inputs.push_back(graph.edge_vec);
  inputs.push_back(graph.edge_mask);
  return inputs;
}

inline std::vector<at::Tensor> graph_inputs(
    const GraphTensorPack& graph, const GraphConditions& conditions = {}) {
  auto inputs = graph_prefix(graph);
  inputs.push_back(graph.destination_order);
  inputs.push_back(graph.destination_row_ptr);
  inputs.push_back(graph.source_order);
  inputs.push_back(graph.source_row_ptr);
  conditions.append(inputs);
  return inputs;
}

inline std::vector<at::Tensor> graph_inputs(
    const RankedGraphTensorPack& graph,
    const GraphConditions& conditions = {}) {
  auto inputs = graph_prefix(graph);
  conditions.append(inputs);
  append_defined(inputs, {&graph.centers, &graph.displacements, &graph.sources,
                          &graph.coord, &graph.token_mask, &graph.owner_index});
  return inputs;
}

struct EnergyOutputs {
  at::Tensor energy, atom_energy, force, virial, atom_virial, force_mag;
};

}  // namespace deepmd::runtime
