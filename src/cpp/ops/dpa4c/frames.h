// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/core/Tensor.h>

#include <algorithm>
#include <optional>
#include <string_view>
#include <vector>

#include "graph/tally.h"

namespace deepmd_dpa4c {

inline deepmd::Tally requested_tally(const std::vector<std::string>& names) {
  using deepmd::Tally;
  const auto requested = [&](std::string_view name) {
    return std::find(names.begin(), names.end(), name) != names.end();
  };
  return requested("atom_virial")                       ? Tally::Atomic
         : requested("virial")                          ? Tally::Global
         : requested("force") || requested("force_mag") ? Tally::Forces
                                                        : Tally::EnergyOnly;
}

// The first sixteen tensors describe the compressed descriptor. The next
// two carry geometry scalars and the fitting layout on the host.
inline void check_frame_constants(const std::vector<at::Tensor>& state) {
  TORCH_CHECK(state.size() >= 23 && state[16].device().is_cpu() &&
                  state[17].device().is_cpu() && state[16].dim() == 1 &&
                  state[16].numel() >= 6 && state[17].dim() == 1 &&
                  state[16].is_contiguous() && state[17].is_contiguous() &&
                  state[5].size(0) > 1,
              "Invalid DPA4C constants");
}

inline int64_t fitting_depth(const std::vector<at::Tensor>& state) {
  check_frame_constants(state);
  TORCH_CHECK(state[17].numel() >= 4, "Invalid CPU DPA4C fitting layout");
  return state[17].numel() - 3;
}

// The installed charge projection has a single scalar output channel.
struct ChargeMesh {
  double spacing;
  int64_t order;
};

std::optional<ChargeMesh> charge_mesh(const std::vector<at::Tensor>& state);

}  // namespace deepmd_dpa4c
