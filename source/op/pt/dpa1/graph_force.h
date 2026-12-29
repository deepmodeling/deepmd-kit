// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <optional>
#include <tuple>
#include <vector>

#include "fitting/graph_fitting.h"
#include "graph/edge_force_virial.h"
#include "local_node_extent.h"

namespace deepmd_dpa1 {

using Derivatives = std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>;

// The descriptor supplies the edge pullback. The fitting cotangent, the
// request bound to the count tensor and the force scatter are common to the
// tabulated and embedding-network descriptors.
template <class Pullback>
Derivatives derivatives(const torch::Tensor& seed,
                        torch::Tensor saved,
                        const std::vector<torch::Tensor>& weights,
                        const std::vector<torch::Tensor>& biases,
                        const std::vector<int64_t>& residuals,
                        const torch::Tensor& head,
                        int64_t activation,
                        const torch::Tensor& edge_vec,
                        const torch::Tensor& edge_index,
                        const std::optional<torch::Tensor>& edge_mask,
                        const std::optional<torch::Tensor>& destination_order,
                        const torch::Tensor& destination_row_ptr,
                        const torch::Tensor& source_order,
                        const torch::Tensor& source_row_ptr,
                        const torch::Tensor& n_node,
                        c10::SymInt node_capacity,
                        bool do_atomic_virial,
                        Pullback pullback) {
  using Extent = deepmd::LocalNodeExtent;
  const auto options = edge_vec.options();
  if (!Extent::forces(Extent::tally(n_node.data_ptr()))) {
    // The frozen graph retains its derivative shapes even when only the
    // energy outputs are consumed. Unbound calls always evaluate derivatives.
    const auto nodes = node_capacity.expect_int();
    return {torch::zeros({nodes, 3}, options),
            torch::zeros({n_node.size(0), 3, 3}, options),
            torch::zeros({do_atomic_virial ? nodes : 0, 3, 3}, options)};
  }
  auto gradient = graph_fitting_backward(seed, saved, weights, biases,
                                         residuals, head, activation);
  saved.reset();
  auto edge_gradient = pullback(gradient);
  const auto spin = torch::empty({0}, options);
  auto [force, atomic, virial, magnetic] =
      edge_mask
          ? edge_force_virial(edge_gradient, edge_vec, edge_index, *edge_mask,
                              *destination_order, destination_row_ptr,
                              source_order, source_row_ptr, n_node, spin,
                              node_capacity, do_atomic_virial)
          : canonical_edge_force_virial(
                edge_gradient, edge_vec, destination_row_ptr, source_row_ptr,
                source_order, n_node, spin, node_capacity, do_atomic_virial);
  return {force, virial, atomic};
}
}  // namespace deepmd_dpa1
