// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "graph/assembly.h"

namespace deepmd_test {

// Use the same extended coordinates in both layouts. Only source ownership
// changes when a complete domain folds periodic images onto their owners.
inline deepmd::CanonicalGraphTensorPack canonical_graph(
    const std::vector<std::vector<int>>& neighbors,
    const std::vector<double>& coord,
    const std::vector<int>& types,
    const std::vector<int>& owners,
    int owned,
    double cutoff,
    bool fold,
    const torch::Device& device) {
  const int total = static_cast<int>(types.size());
  const int count = fold ? owned : total;
  auto skin = deepmd::buildSkinTopology(
      neighbors, std::vector<std::int64_t>(owners.begin(), owners.end()), owned,
      total, count, nullptr, fold);
  const auto [index, images] = deepmd::uploadSkinTopology(skin, device);
  const auto integer = torch::dtype(torch::kInt64).device(device);
  const auto xyz = torch::tensor(coord, torch::kFloat64).view({total, 3});
  return deepmd::assembleCanonicalGraph(
      index, images, xyz.to(device),
      torch::tensor(types, integer).narrow(0, 0, count),
      torch::full({1}, count, integer), torch::full({1}, owned, integer), {}, 0,
      cutoff, true);
}

}  // namespace deepmd_test
