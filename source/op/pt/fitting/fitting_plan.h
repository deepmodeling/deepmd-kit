// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Layer geometry of one energy fitting network.
//
// The layout of the saved pre-activations is part of the operator contract
// rather than of either device's kernel, so it lives in a header both can
// include: a CUDA translation unit cannot be reached from the CPU half, and
// the reverse would drag the CUDA runtime into a CPU-only build.

#pragma once

#include <torch/types.h>

#include <algorithm>
#include <type_traits>
#include <vector>

#include "activation.h"

// The dense FP32 fused kernel only instantiates tanh and SiLU. Select
// GELU and gated kernels only where their layer layouts are implemented.
template <bool Gelu = false, bool Gated = false, class Fn>
void dispatch_fitting_activation(int64_t act, Fn&& run) {
  if (act == kFittingTanh) {
    return run(std::integral_constant<int, kFittingTanh>{});
  }
  if constexpr (Gelu) {
    if (act == kFittingGelu) {
      return run(std::integral_constant<int, kFittingGelu>{});
    }
  }
  if constexpr (Gated) {
    if (act == kFittingSwiGLU) {
      return run(std::integral_constant<int, kFittingSwiGLU>{});
    }
  }
  run(std::integral_constant<int, kFittingSilu>{});
}

inline void check_fitting_products(int64_t products) {
  TORCH_CHECK(products == 0 || products == 3 || products == 6,
              "graph_fitting expects 0, 3 or 6 products");
}

// An optional second bias row carries the channel timesteps.
inline bool has_timestep(const torch::Tensor& b) {
  return b.dim() == 2 && b.size(0) == 2 && b.numel();
}

inline void check_fitting_layout(const std::vector<torch::Tensor>& ws,
                                 const std::vector<torch::Tensor>& bs,
                                 const std::vector<int64_t>& resnets,
                                 const torch::Tensor& w_head,
                                 int columns) {
  TORCH_CHECK(
      !ws.empty() && bs.size() == ws.size() && resnets.size() == ws.size(),
      "graph_fitting: expected one bias and residual flag per layer");
  for (size_t l = 0; l < ws.size(); ++l) {
    const auto& b = bs[l];
    TORCH_CHECK(
        !b.numel() || (b.is_contiguous() &&
                       b.numel() == ws[l].size(1) * (1 + has_timestep(b))),
        "graph_fitting: invalid bias or timestep at layer ", l);
    TORCH_CHECK(columns == 1 || (!resnets[l] && !has_timestep(b)),
                "graph_fitting: SwiGLU has no residual or timestep");
  }
  TORCH_CHECK(
      w_head.is_contiguous() && w_head.numel() * columns == ws.back().size(1),
      "graph_fitting: wrong head weight width");
}

/// Prefix sums of the hidden widths, which address the saved buffer.
struct FittingLayerPlan {
  std::vector<long> offset;  //!< Prefix sum of the hidden widths.
  long width_max;            //!< Widest hidden layer.
  int n_layer;
  int columns_per_channel = 1;

  long hidden_width() const { return width_max / columns_per_channel; }
  bool gated() const { return columns_per_channel == 2; }
  bool vector_rows = true;

  /// Floats of saved state per node.
  long saved_width() const { return offset[n_layer]; }
};

/// Derive the layer geometry from the weight list.
inline FittingLayerPlan fitting_layer_plan(const std::vector<torch::Tensor>& ws,
                                           int64_t act = 0) {
  FittingLayerPlan plan{std::vector<long>(ws.size() + 1, 0), 0,
                        static_cast<int>(ws.size())};
  if (act == kFittingSwiGLU) {
    plan.columns_per_channel = 2;
  }
  for (size_t layer = 0; layer < ws.size(); ++layer) {
    const auto& w = ws[layer];
    TORCH_CHECK(w.dim() == 2 && w.size(0) > 0 && w.size(1) > 0 &&
                    w.size(1) % plan.columns_per_channel == 0 &&
                    (!layer || w.size(0) * plan.columns_per_channel ==
                                   ws[layer - 1].size(1)),
                "graph_fitting: incompatible layer ", layer);
    plan.vector_rows &= w.size(1) % 4 == 0;
    plan.offset[layer + 1] = plan.offset[layer] + ws[layer].size(1);
    plan.width_max =
        std::max(plan.width_max, static_cast<long>(ws[layer].size(1)));
  }
  return plan;
}

inline FittingLayerPlan validate_fitting_forward_inputs(
    const char* operation,
    const torch::Tensor& x,
    const torch::Tensor& atype,
    const std::vector<torch::Tensor>& ws,
    const torch::Tensor& bias_atom_e,
    int64_t act,
    c10::DeviceType device) {
  const char* name = device == torch::kCUDA ? "CUDA" : "CPU";
  TORCH_CHECK(x.dim() == 2 && x.device().type() == device &&
                  x.is_contiguous() && x.scalar_type() == torch::kFloat32,
              operation, ": x must be contiguous ", name,
              " fp32 with shape (N, D)");
  TORCH_CHECK(atype.dim() == 1 && atype.size(0) == x.size(0) &&
                  atype.device() == x.device() && atype.is_contiguous() &&
                  atype.scalar_type() == torch::kInt64,
              operation, ": atype must be contiguous ", name,
              " int64 with shape (N,) on the device of x");
  const auto plan = fitting_layer_plan(ws, act);
  TORCH_CHECK(plan.n_layer && ws[0].dim() == 2 && ws[0].size(0) == x.size(1),
              operation,
              ": the first fitting weight must match the input width");
  TORCH_CHECK(bias_atom_e.dim() == 1 && bias_atom_e.device() == x.device() &&
                  bias_atom_e.is_contiguous() &&
                  bias_atom_e.scalar_type() == torch::kFloat64,
              operation, ": bias_atom_e must be contiguous ", name,
              " fp64 on the device of x");
  TORCH_CHECK_INDEX(!atype.numel() || bias_atom_e.numel(), operation,
                    ": nonempty input requires a nonempty bias_atom_e");
  // Validate every index before the tiled energy-gradient operator overwrites
  // descriptor rows with their cotangents. Checking in the head epilogue could
  // leave the input partially modified when a later tile contains an invalid
  // atom type.
  if (device == torch::kCPU && atype.numel()) {
    const int64_t* begin = atype.const_data_ptr<int64_t>();
    const auto [min_type, max_type] =
        std::minmax_element(begin, begin + atype.numel());
    TORCH_CHECK_INDEX(*min_type >= 0 && *max_type < bias_atom_e.numel(),
                      operation, ": atype values must satisfy 0 <= atype < ",
                      bias_atom_e.numel(), ", but got range [", *min_type, ", ",
                      *max_type, "]");
  }
  return plan;
}
