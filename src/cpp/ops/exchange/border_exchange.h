// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cstdint>

namespace at {
class Tensor;
}

namespace deepmd {

/// One or two contiguous fields in owned-then-image order.
template <typename T>
struct BorderMatrix {
  T* data;
  std::int64_t width;
};

constexpr int kBorderFieldCount = 2;

template <typename T>
struct BorderRows {
  BorderMatrix<T> fields[kBorderFieldCount];
};

/// Validate the local image mapping and return the number of owned rows.
/// A swap may read owned rows and images produced by earlier swaps.
/// The single int64 CPU communicator slot must be zero.
std::int64_t check_border_plan(const at::Tensor& send_nodes,
                               const at::Tensor& swaps,
                               const at::Tensor& communicator,
                               std::int64_t node_count,
                               const char* op);

/// Refresh the images of a validated contiguous matrix in place.
/// Isolated reference rows are outside the physical matrix.
void border_exchange(const at::Tensor& rows,
                     const at::Tensor& send_nodes,
                     const at::Tensor& swaps);

}  // namespace deepmd
