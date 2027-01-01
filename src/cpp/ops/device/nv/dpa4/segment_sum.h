// SPDX-License-Identifier: LGPL-3.0-or-later

#pragma once

#include <ATen/core/Tensor.h>

namespace dpa4 {

inline void check_csr(const at::Tensor& order,
                      const at::Tensor& row_ptr,
                      int64_t n_edge,
                      int64_t n_node,
                      c10::Device device,
                      const char* who) {
  TORCH_CHECK(order.device() == device && order.scalar_type() == at::kLong &&
                  order.dim() == 1 && order.size(0) == n_edge,
              who, ": CSR permutation must be cuda int64 (E,)");
  TORCH_CHECK(row_ptr.device() == device &&
                  row_ptr.scalar_type() == at::kLong && row_ptr.dim() == 1 &&
                  row_ptr.size(0) == n_node + 1,
              who, ": CSR row pointer must be cuda int64 (N + 1,)");
}

// Sum rows in the order supplied by the CSR permutation. Empty segments
// contribute zero and all trailing dimensions are preserved.
at::Tensor segment_sum_csr(const at::Tensor& rows,
                           const at::Tensor& order,
                           const at::Tensor& row_ptr);

}  // namespace dpa4
