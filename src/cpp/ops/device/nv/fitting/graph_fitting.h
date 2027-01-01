// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <c10/util/SmallVector.h>

#include <optional>
#include <utility>

#include "fitting/fitting_plan.h"
#include "fused_fitting.h"

namespace deepmd {

// The canonical weight list supplies one forward matrix per hidden layer.
// An immutable fitting appends the packed, padded backward weight sheets.
inline std::optional<torch::Tensor> take_transposed_weights(
    std::vector<torch::Tensor>& weights, size_t layers) {
  if (weights.size() == layers) {
    return std::nullopt;
  }
  TORCH_CHECK(weights.size() == layers + 1 && weights.back().dim() == 1,
              "expected one fitting matrix per layer and an optional flat "
              "transpose, got ",
              weights.size(), " tensors for ", layers, " layers");
  auto transposed = std::move(weights.back());
  weights.pop_back();
  return transposed;
}

/// Borrowed network arguments for standalone fitting and whole-model
/// energy or charge readout.
struct FittingNetwork {
  const FittingLayerPlan& plan;
  const std::vector<torch::Tensor>& ws;
  const std::optional<torch::Tensor>& wt;
  const std::vector<torch::Tensor>& bs;
  const std::vector<int64_t>& resnets;
  const torch::Tensor& w_head;
  const torch::Tensor& b_head;
  const torch::Tensor& bias_atom_e;
  int64_t act;
};

/// Per-layer launch arguments. The inline capacity covers every fused
/// network, while the per-layer path accepts arbitrary layer counts.
struct FittingParameters {
  struct Layer {
    const float* weight;
    const float* bias;
    int din;
    int dout;
    bool residual;
  };

  const FittingLayerPlan& plan;
  int64_t act;
  const float* w_head;
  const float* b_head = nullptr;
  FittingBias bias_atom_e{};
  c10::SmallVector<Layer, kFusedLayers> layers;
  // A contiguous slice of a parameter bucket can start between float4s.
  std::vector<torch::Tensor> aligned_copies;
};

}  // namespace deepmd
