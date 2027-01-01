// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/core/Tensor.h>

#include <algorithm>
#include <functional>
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
inline int64_t fitting_depth(const std::vector<at::Tensor>& state) {
  TORCH_CHECK(state.size() >= 23 && state[16].device().is_cpu() &&
                  state[17].device().is_cpu() && state[16].dim() == 1 &&
                  state[16].numel() >= 6 && state[17].dim() == 1 &&
                  state[17].numel() >= 4 && state[16].is_contiguous() &&
                  state[17].is_contiguous() && state[5].size(0) > 1,
              "Invalid DPA4C constants");
  return state[17].numel() - 3;
}

// An empty function means that all launches depend only on input extents.
// PME additionally requires the mesh dimensions of each physical cell.
std::function<bool(const at::Tensor&)> prepare_cell(
    const std::vector<at::Tensor>& state);

}  // namespace deepmd_dpa4c
