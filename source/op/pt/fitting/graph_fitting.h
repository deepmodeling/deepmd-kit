// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cuda_runtime_api.h>
#include <torch/types.h>

#include <cstdint>
#include <optional>
#include <tuple>
#include <vector>

#include "fitting_plan.h"
#include "fused_fitting.h"

// Energy fitting MLP on the flat node axis. Returns (atom_energy (N, 1) fp64,
// saved layer pre-activations) for graph_fitting_backward.
std::tuple<torch::Tensor, torch::Tensor> graph_fitting(
    torch::Tensor x,
    torch::Tensor atype,
    std::vector<torch::Tensor> ws,
    std::vector<torch::Tensor> bs,
    std::vector<int64_t> resnets,
    torch::Tensor w_head,
    torch::Tensor b_head,
    torch::Tensor bias_atom_e,
    int64_t act);

// The second dimension tags the weight layout. Native MMA uses four or
// eight columns. The wider GEMMs store scalar planes in row-major order.
struct FittingSplit {
  static constexpr int kRowMajor = 1, kGatedRowMajor = 2;
  torch::Tensor weights, retry, workspace;
  int products = 0;
  const float* first_bias = nullptr;  // Optional folded (ntypes, width) bias.

  bool row_major() const {
    return weights.defined() && weights.size(1) <= kGatedRowMajor;
  }
  bool tiled() const { return weights.defined() || workspace.defined(); }
  long storage_rows(long rows) const {
    return workspace.defined() ? std::min<long>(rows, workspace.size(0)) : rows;
  }
};

FittingSplit fitting_split(const FittingLayerPlan& plan,
                           const std::vector<torch::Tensor>& ws,
                           int64_t products,
                           const std::optional<torch::Tensor>& packed_weights,
                           long run,
                           bool gated = false);

// dE/d(x) from dE/d(atom_energy); consumes the saved pre-activations.
torch::Tensor graph_fitting_backward(torch::Tensor d_e,
                                     torch::Tensor saved,
                                     std::vector<torch::Tensor> ws,
                                     std::vector<torch::Tensor> bs,
                                     std::vector<int64_t> resnets,
                                     torch::Tensor w_head,
                                     int64_t act);
