// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/core/Tensor.h>

#include <algorithm>
#include <cstdint>
#include <optional>

namespace deepmd::long_range {

// Inference chooses one boundary condition for the batch. An undefined
// tensor denotes open boundaries, including a batch of all-zero cells.
inline at::Tensor periodic_cells(const std::optional<at::Tensor>& box,
                                 std::int64_t frames) {
  if (!box) {
    return {};
  }
  TORCH_CHECK(
      box->device().is_cpu() && box->scalar_type() == at::kDouble &&
          box->dim() == 2 && box->size(0) == frames && box->size(1) == 9,
      "Expected a CPU float64 box with shape (", frames, ", 9), got ",
      box->sizes(), " on ", box->device(), " with type ", box->scalar_type());
  auto cells = box->contiguous();
  const auto* data = cells.data_ptr<double>();
  std::int64_t periodic = 0;
  for (std::int64_t f = 0; f < frames; ++f) {
    periodic += std::any_of(data + 9 * f, data + 9 * (f + 1),
                            [](double entry) { return entry != 0.0; });
  }
  TORCH_CHECK(periodic == 0 || periodic == frames,
              "A batch cannot mix periodic and nonperiodic frames.");
  return periodic ? cells : at::Tensor();
}

}  // namespace deepmd::long_range
