// SPDX-License-Identifier: LGPL-3.0-or-later

#pragma once

#include <ATen/core/Tensor.h>

namespace dpa4 {

// Sum rows in the order supplied by the CSR permutation. Empty segments
// contribute zero and all trailing dimensions are preserved.
at::Tensor segment_sum_csr(const at::Tensor& rows,
                           const at::Tensor& order,
                           const at::Tensor& row_ptr);

}  // namespace dpa4
