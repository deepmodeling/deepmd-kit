// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/ATen.h>

#include <cstdint>
#include <optional>
#include <tuple>

#include "canonical_index.h"

namespace deepmd::graph {

inline void check_tensor(const char* op,
                         const char* name,
                         const at::Tensor& tensor,
                         at::Device device,
                         at::ScalarType dtype,
                         at::IntArrayRef shape) {
  TORCH_CHECK(tensor.device() == device && tensor.is_contiguous() &&
                  tensor.scalar_type() == dtype && tensor.sizes() == shape,
              op, ": expected contiguous ", name, " of type ", dtype,
              " with shape ", shape, " on ", device, ", got ",
              tensor.scalar_type(), " ", tensor.sizes(), " on ",
              tensor.device(), " with strides ", tensor.strides());
}

inline void check_frame_counts(const char* op,
                               const at::Tensor& counts,
                               at::Device device) {
  TORCH_CHECK(counts.device() == device && counts.dim() == 1 &&
                  (counts.scalar_type() == at::kInt ||
                   counts.scalar_type() == at::kLong),
              op, ": n_node_per_frame must be an int32 or int64 vector on ",
              device);
}

// An absent spin gradient has shape (0,). A magnetic graph with no edges
// still has shape (0, 3) and returns magnetic forces for its isolated sites.
inline bool check_spin_gradient(const char* op,
                                const at::Tensor& gradient,
                                const at::Tensor& spin) {
  if (spin.dim() == 2) {
    check_tensor(op, "edge_spin_gradient", spin, gradient.device(),
                 gradient.scalar_type(), {gradient.size(0), 3});
    return true;
  }
  TORCH_CHECK(spin.device() == gradient.device() && spin.dim() == 1 &&
                  spin.numel() == 0,
              op, ": absent edge_spin_gradient must have shape (0,) on ",
              gradient.device());
  return false;
}

inline bool edge_index_type(at::ScalarType type) {
  return type == at::kInt || type == at::kUInt32 || type == at::kLong;
}

// The producer owns the CSR contents. Checking only the tensor metadata
// keeps the reduction independent of host reads of the device buffers.
inline void check_source_inputs(const char* op,
                                std::int64_t node_count,
                                const at::Tensor& edge_gradient,
                                const at::Tensor& edge_vec,
                                const at::Tensor& source_order,
                                const at::Tensor& source_row_ptr) {
  const auto device = edge_gradient.device();
  const auto dtype = edge_gradient.scalar_type();
  TORCH_CHECK(edge_gradient.is_contiguous() &&
                  (dtype == at::kFloat || dtype == at::kDouble) &&
                  edge_gradient.dim() == 2 && edge_gradient.size(1) == 3,
              op,
              ": edge_gradient must be contiguous fp32 or fp64 "
              "with shape (E, 3)");
  check_tensor(op, "edge_vec", edge_vec, device, dtype, edge_gradient.sizes());
  TORCH_CHECK(edge_index_type(source_order.scalar_type()), op,
              ": source_order must be int32, uint32, or int64");
  check_tensor(op, "source_order", source_order, device,
               source_order.scalar_type(), {edge_gradient.size(0)});
  TORCH_CHECK(node_count >= 0 && source_row_ptr.numel() - 1 == node_count, op,
              ": expected N + 1 source row pointers for N = ", node_count,
              ", got ", source_row_ptr.numel());
  check_tensor(op, "source_row_ptr", source_row_ptr, device, at::kLong,
               {node_count + 1});
}

// Periodic self images vary under strain and spin changes but not under
// displacement of their common owner. Exclude them from both force sums.
struct ForceEdges {
  const void* data;
  const std::int64_t* destination;
  std::int64_t offset;
  int width;

  // Only the opposite endpoint is needed. In destination-major storage
  // the position itself determines membership in a destination row.
  C10_HOST_DEVICE bool incoming(std::int64_t node, std::int64_t edge) const {
    if (width == 1) {
      return static_cast<const bool*>(data)[edge];
    }
    if (width == 4) {
      return static_cast<const std::uint32_t*>(data)[edge] != node;
    }
    return static_cast<const std::int64_t*>(data)[edge] != node;
  }

  C10_HOST_DEVICE bool outgoing(std::int64_t node, std::int64_t edge) const {
    if (offset) {
      return incoming(node, edge + offset);
    }
    return edge < destination[node] || edge >= destination[node + 1];
  }
};

inline ForceEdges force_edges(const at::Tensor& indices,
                              const at::Tensor& rows,
                              const at::Tensor& order) {
  return {indices.const_data_ptr(), rows.const_data_ptr<std::int64_t>(),
          order.defined() ? order.numel() : 0,
          static_cast<int>(indices.element_size())};
}

inline at::Tensor compact_source(const std::optional<at::Tensor>& source,
                                 const at::Tensor& gradient) {
  if (!source) {
    return {};
  }
  constexpr auto op = "canonical_edge_force_virial";
  auto words = canonical_source_view(*source, gradient.size(0), op);
  TORCH_CHECK(edge_index_type(words.scalar_type()), op,
              ": source must contain int32, uint32, or int64 indices");
  check_tensor(op, "source", words, gradient.device(), words.scalar_type(),
               {gradient.size(0)});
  return words;
}

struct ForceOutputs {
  bool has_spin;
  at::Tensor force;
  at::Tensor atomic;
  at::Tensor virial;
  at::Tensor magnetic;
  at::Tensor node_virial;

  auto result() const {
    return std::make_tuple(force, atomic, virial, magnetic);
  }
};

inline ForceOutputs prepare_assembly(const char* op,
                                     std::int64_t nodes,
                                     const at::Tensor& gradient,
                                     const at::Tensor& vectors,
                                     const at::Tensor& edge_index,
                                     const at::Tensor& mask,
                                     const at::Tensor& destination_order,
                                     const at::Tensor& destination_rows,
                                     const at::Tensor& source_order,
                                     const at::Tensor& source_rows,
                                     const at::Tensor& counts,
                                     const at::Tensor& spin,
                                     bool want_atomic) {
  check_source_inputs(op, nodes, gradient, vectors, source_order, source_rows);
  const auto device = gradient.device();
  const auto edges = gradient.size(0);
  check_tensor(op, "destination_row_ptr", destination_rows, device, at::kLong,
               {nodes + 1});
  if (mask.defined()) {
    TORCH_CHECK(edge_index_type(edge_index.scalar_type()), op,
                ": edge_index must be int32, uint32, or int64");
    check_tensor(op, "edge_index", edge_index, device, edge_index.scalar_type(),
                 {2, edges});
    check_tensor(op, "edge_mask", mask, device, at::kBool, {edges});
    // The empty permutation is the identity and need not share the word
    // width of the explicit source permutation.
    if (destination_order.numel()) {
      check_tensor(op, "destination_order", destination_order, device,
                   source_order.scalar_type(), {edges});
    } else {
      TORCH_CHECK(destination_order.dim() == 1 &&
                      destination_order.device() == device &&
                      edge_index_type(destination_order.scalar_type()),
                  op, ": expected an empty destination permutation on ",
                  device);
    }
  }
  check_frame_counts(op, counts, device);
  const bool has_spin = check_spin_gradient(op, gradient, spin);
  const auto options = gradient.options();
  auto force = at::empty({nodes, 3}, options);
  auto atomic = at::empty({want_atomic ? nodes : 0, 3, 3}, options);
  auto magnetic =
      has_spin ? at::empty({nodes, 3}, options) : at::empty({0}, options);
  auto virial = at::empty({counts.numel(), 3, 3}, options);
  if (!nodes) {
    virial.zero_();
  }
  if (!counts.numel()) {
    force.zero_();
    atomic.zero_();
    magnetic.zero_();
  }
  auto node_virial = want_atomic || !counts.numel()
                         ? atomic
                         : at::empty({nodes, 3, 3}, options);
  return {has_spin, force, atomic, virial, magnetic, node_virial};
}

// Permutation words are independent of the precision of the physical values.
template <class Launch>
void dispatch_edge_index(at::ScalarType type, const Launch& launch) {
  if (type == at::kInt) {
    launch(std::int32_t{});
  } else if (type == at::kUInt32) {
    launch(std::uint32_t{});
  } else {
    launch(std::int64_t{});
  }
}

}  // namespace deepmd::graph
