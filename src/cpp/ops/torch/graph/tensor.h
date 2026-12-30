// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/ATen.h>

#include <cstdint>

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
