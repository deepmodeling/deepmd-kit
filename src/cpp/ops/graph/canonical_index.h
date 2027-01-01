// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <torch/types.h>

#include <cstdint>

#include "canonical_frame.h"

namespace deepmd {

/**
 * Restore integer words from an exported canonical index buffer without a copy.
 *
 * AOTInductor fixes input dtypes, so the deployment boundary carries integer
 * words as bytes with a final axis of length four or eight. Its symbolic extent
 * selects the integer width at runtime; the descriptor kernels receive ordinary
 * typed tensors. Eager calls may supply those typed tensors directly.
 */
inline torch::Tensor canonical_source_view(const torch::Tensor& buffer,
                                           std::int64_t edge_count,
                                           const char* op) {
  auto source = buffer;
  if (buffer.scalar_type() == torch::kUInt8) {
    TORCH_CHECK(
        buffer.dim() >= 2 && buffer.is_contiguous(), op,
        ": canonical index bytes must be contiguous with a final word axis");
    const auto bytes = buffer.size(-1);
    TORCH_CHECK(bytes == 4 || bytes == 8, op,
                ": canonical index word width must be 4 or 8 bytes, got ",
                bytes);
    TORCH_CHECK(
        reinterpret_cast<std::uintptr_t>(buffer.data_ptr()) % bytes == 0, op,
        ": canonical index bytes must be aligned to their word width");
    const auto dtype = bytes == 8 ? torch::kInt64 : torch::kUInt32;
    source = buffer.view(dtype).squeeze(-1);
  }
  TORCH_CHECK(source.dim() == 1 && source.numel() == edge_count, op,
              ": source and edge_vec must share the edge axis");
  return source;
}

/// Validate canonical frame and CSR extents against a typed source view.
/// The result indicates whether the producer supplied both source arrays.
/// A model may require them for every reverse pass or only for atomic virials.
inline bool check_canonical_inputs(const char* op,
                                   const torch::Tensor& edge_vec,
                                   const torch::Tensor& source,
                                   const torch::Tensor& destination_row_ptr,
                                   const torch::Tensor& source_row_ptr,
                                   const torch::Tensor& source_order,
                                   const torch::Tensor& n_node,
                                   const torch::Tensor& n_local,
                                   const torch::Tensor& atype) {
  TORCH_CHECK(edge_vec.is_cuda(), op, ": edge_vec must be a CUDA tensor");
  const long node_count = atype.size(0);
  const long edge_count = edge_vec.size(0);
  TORCH_CHECK(destination_row_ptr.numel() == node_count + 1, op,
              ": atype and destination_row_ptr describe different node "
              "counts");
  const torch::Device device = edge_vec.device();
  const auto on_device = [&](const torch::Tensor& tensor) {
    return tensor.is_cuda() && tensor.device() == device &&
           tensor.is_contiguous();
  };
  TORCH_CHECK(on_device(n_node) && n_node.dim() == 1 &&
                  n_node.scalar_type() == torch::kInt64 && on_device(n_local) &&
                  n_local.dim() == 1 &&
                  n_local.scalar_type() == torch::kInt64 &&
                  n_local.numel() == n_node.numel() && n_node.numel() > 0,
              op,
              ": n_node and n_local must be contiguous int64 tensors on the "
              "device of edge_vec with one shared shape (nf,), nf >= 1");
  TORCH_CHECK(on_device(atype) && atype.dim() == 1 &&
                  atype.scalar_type() == torch::kInt64,
              op,
              ": atype must be a contiguous int64 tensor of shape (N,) on the "
              "device of edge_vec");
  const bool complete = source_row_ptr.numel() == node_count + 1 &&
                        source_order.numel() == edge_count;
  TORCH_CHECK(
      complete || (source_row_ptr.numel() == 2 && source_order.numel() == 2),
      op, ": the source CSR must hold ", node_count + 1, " row pointers and ",
      edge_count, " positions, or two entries each for an omitted CSR. Got ",
      source_row_ptr.numel(), " and ", source_order.numel());
  if (complete) {
    TORCH_CHECK((source.scalar_type() == torch::kUInt32 ||
                 source.scalar_type() == torch::kInt64) &&
                    on_device(source_row_ptr) &&
                    source_row_ptr.scalar_type() == torch::kInt64 &&
                    on_device(source_order) &&
                    source_order.scalar_type() == torch::kInt64,
                op,
                ": the source reduction needs uint32 or int64 sources and a "
                "source CSR of contiguous int64 row pointers and positions on "
                "the device of edge_vec");
  }
  return complete;
}

}  // namespace deepmd
