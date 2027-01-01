// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "device/nv/dpa4c/attention/blocks.h"
#include "dpa4c/payload.h"

namespace deepmd_dpa4c {

Dimensions profile_dimensions(
    const char* op, int channels, int lmax, bool has_spin, long output_width);

BlockWidths block_widths(const char* op, int channels, int lmax, int stride);

Arguments build_arguments(const char* op,
                          const Payload& payload,
                          const torch::Tensor& edge_vec,
                          int channels,
                          const Dimensions& widths);

void check_pair_table(const char* op,
                      const torch::Tensor& table,
                      const torch::Device& device,
                      long types);

struct TensorCheck {
  const char* op;
  torch::Device device;

  void operator()(const char* name,
                  const torch::Tensor& tensor,
                  torch::ScalarType dtype,
                  int alignment = 1) const {
    TORCH_CHECK(tensor.is_cuda() && tensor.device() == device &&
                    tensor.is_contiguous() && tensor.scalar_type() == dtype,
                op, ": ", name, " must be contiguous ", dtype, " on ", device,
                ", got ", tensor.scalar_type(), " on ", tensor.device(),
                " with strides ", tensor.strides());
    TORCH_CHECK(
        !tensor.numel() ||
            reinterpret_cast<std::uintptr_t>(tensor.data_ptr()) % alignment ==
                0,
        op, ": ", name, " must be ", alignment, "-byte aligned");
  }
};

/// Words that one scan of the node types of a canonical system writes,
/// allocated cleared, for the edge kernels that follow it: whether any node
/// carries a type other than that of node zero, which selects the folded scans
/// (`Arguments::type_mismatch`), and the bitmap of the node types, which
/// numbers the types of a system for the slotted scans
/// (`Arguments::type_present`).
struct NodeTypeWords {
  int type_mismatch;
  unsigned type_present[kTypeWords];
};

/// Fold the node types that the threads of a block have scanned into `words`.
/// Every thread of the block takes part: `same` tells whether all of the
/// thread's nodes carry the type of node zero, and `present` the bitmap of
/// their types.
__device__ __forceinline__ void publish_node_types(
    bool same, const unsigned (&present)[kTypeWords], NodeTypeWords* words) {
  constexpr int kLanes = 32;
#pragma unroll
  for (int word = 0; word < kTypeWords; ++word) {
    unsigned bits = present[word];
#pragma unroll
    for (int offset = kLanes / 2; offset > 0; offset >>= 1) {
      bits |= __shfl_xor_sync(0xffffffffu, bits, offset);
    }
    if (threadIdx.x % kLanes == 0 && bits != 0) {
      atomicOr(&words->type_present[word], bits);
    }
  }
  if (!__syncthreads_and(same) && threadIdx.x == 0) {
    atomicOr(&words->type_mismatch, 1);
  }
}

const unsigned* present_types(const Arguments& arguments,
                              const NodeTypeWords* words);

}  // namespace deepmd_dpa4c
