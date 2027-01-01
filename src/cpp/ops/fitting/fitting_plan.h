// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <torch/types.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>
#include <vector>

constexpr int64_t kFittingTanh = 0;
constexpr int64_t kFittingSilu = 1;
constexpr int64_t kFittingSwiGLU = 2;

enum class FittingActivations { Elementwise, WithSwiGLU };

template <typename Body>
void dispatch_fitting_activation(int64_t act, Body&& body) {
  if (act == kFittingTanh) {
    body(std::integral_constant<int64_t, kFittingTanh>{});
  } else {
    TORCH_CHECK(act == kFittingSilu,
                "Expected tanh or SiLU for fitting, got code ", act);
    body(std::integral_constant<int64_t, kFittingSilu>{});
  }
}

/// Layer l occupies a contiguous sheet starting at nodes * offset[l].
/// Each backend chooses which values to save for its own backward pass.
struct FittingLayerPlan {
  std::vector<long> offset;
  long width_max;
  int n_layer;
  int columns_per_channel;

  long hidden_width() const { return width_max / columns_per_channel; }
  bool gated() const { return columns_per_channel == 2; }
  long saved_width() const { return offset.back(); }
};

/// Consecutive layers alternate between two slots in one allocation.
struct FittingScratch {
  torch::Tensor storage;
  float* slot[2] = {nullptr, nullptr};

  FittingScratch(int writers,
                 int64_t nodes,
                 int64_t width,
                 const torch::TensorOptions& options)
      : FittingScratch(writers > 0 ? nodes * width : 0,
                       writers > 1 ? nodes * width : 0,
                       options) {}

  FittingScratch(int64_t first,
                 int64_t second,
                 const torch::TensorOptions& options) {
    if (first || second) {
      storage = torch::empty({first + second}, options);
      slot[0] = storage.data_ptr<float>();
      slot[1] = second ? slot[0] + first : nullptr;
    }
  }
};

/// Check the layer chain in channels and size the saved sheets in columns.
inline FittingLayerPlan fitting_layer_plan(
    const std::vector<torch::Tensor>& ws,
    int64_t act,
    FittingActivations supported = FittingActivations::WithSwiGLU) {
  const bool gated = act == kFittingSwiGLU;
  TORCH_CHECK(act == kFittingTanh || act == kFittingSilu ||
                  (gated && supported == FittingActivations::WithSwiGLU),
              "Unsupported fitting activation code ", act);
  TORCH_CHECK(!ws.empty(), "Expected at least one fitting layer");
  FittingLayerPlan plan{std::vector<long>(ws.size() + 1, 0), 0,
                        static_cast<int>(ws.size()), gated ? 2 : 1};
  long channels = 0;
  for (size_t l = 0; l < ws.size(); ++l) {
    TORCH_CHECK(ws[l].dim() == 2, "Expected a fitting matrix at layer ", l);
    TORCH_CHECK(l == 0 || ws[l].size(0) == channels, "Fitting layer ", l,
                " takes ", ws[l].size(0), " features but the preceding layer ",
                "produces ", channels, " channels");
    const long columns = ws[l].size(1);
    TORCH_CHECK(columns > 0 && columns % plan.columns_per_channel == 0,
                "Invalid projection width ", columns, " at fitting layer ", l);
    channels = columns / plan.columns_per_channel;
    plan.offset[l + 1] = plan.offset[l] + columns;
    plan.width_max = std::max(plan.width_max, columns);
  }
  TORCH_CHECK(!gated || (ws.size() == 2 && ws[0].size(1) == ws[1].size(1) &&
                         channels <= 1024 && channels % 32 == 0),
              "SwiGLU requires two value/gate layers of equal width, "
              "a multiple of 32 up to 1024");
  return plan;
}

inline void check_fitting_inputs(const char* operation,
                                 const torch::Tensor& x,
                                 const torch::Tensor& atype,
                                 const std::vector<torch::Tensor>& ws,
                                 c10::DeviceType device) {
  TORCH_CHECK(x.dim() == 2 && x.device().type() == device &&
                  x.is_contiguous() && x.scalar_type() == torch::kFloat32,
              operation, ": x must be contiguous ", c10::DeviceTypeName(device),
              " fp32 with shape (N, D)");
  TORCH_CHECK(atype.dim() == 1 && atype.size(0) == x.size(0) &&
                  atype.device() == x.device() && atype.is_contiguous() &&
                  atype.scalar_type() == torch::kInt64,
              operation, ": atype must be contiguous ",
              c10::DeviceTypeName(device),
              " int64 with shape (N,) on the device of x");
  TORCH_CHECK(ws.front().size(0) == x.size(1), operation,
              ": the first fitting weight must match the input width");
}

inline void check_fitting_parameters(const FittingLayerPlan& plan,
                                     const std::vector<torch::Tensor>& ws,
                                     const std::vector<torch::Tensor>& bs,
                                     const std::vector<int64_t>& resnets,
                                     const torch::Tensor& w_head,
                                     c10::Device device) {
  TORCH_CHECK(bs.size() == ws.size() && resnets.size() == ws.size(),
              "Expected one bias and one residual flag per fitting layer, got ",
              bs.size(), " and ", resnets.size(), " for ", ws.size(),
              " layers");
  TORCH_CHECK(!plan.gated() || (!resnets[0] && !resnets[1]),
              "SwiGLU requires two non-residual layers");
  const auto valid = [device](const torch::Tensor& t) {
    return t.device() == device && t.is_contiguous() &&
           t.scalar_type() == torch::kFloat32;
  };
  for (size_t l = 0; l < ws.size(); ++l) {
    TORCH_CHECK(!resnets[l] || ws[l].size(1) != 2 * ws[l].size(0),
                "Fitting layer ", l, " cannot fuse a width-doubling residual");
    TORCH_CHECK(valid(ws[l]), "Expected contiguous fp32 fitting weights on ",
                device, " at layer ", l);
    TORCH_CHECK(
        bs[l].numel() == 0 || (valid(bs[l]) && bs[l].numel() == ws[l].size(1)),
        "Expected an empty bias or ", ws[l].size(1),
        " contiguous fp32 bias entries on ", device, " at layer ", l);
  }
  const long width = ws.back().size(1) / plan.columns_per_channel;
  TORCH_CHECK(w_head.numel() == width, "Expected ", width,
              " head weights, got ", w_head.numel());
  TORCH_CHECK(valid(w_head), "Expected contiguous fp32 head weights on ",
              device);
}

inline void check_fitting_biases(const torch::Tensor& b_head,
                                 const torch::Tensor& bias_atom_e,
                                 c10::Device device) {
  TORCH_CHECK(b_head.numel() == 0 ||
                  (b_head.numel() == 1 && b_head.device() == device &&
                   b_head.scalar_type() == torch::kFloat32),
              "Expected an empty head bias or a single fp32 value on ", device);
  TORCH_CHECK(bias_atom_e.dim() == 1 && bias_atom_e.device() == device &&
                  bias_atom_e.is_contiguous() &&
                  bias_atom_e.scalar_type() == torch::kFloat64,
              "bias_atom_e must be contiguous ",
              c10::DeviceTypeName(device.type()), " fp64 with shape (ntypes,)",
              " on ", device);
}

/// Infer the row count from the saved sheets without retaining the input.
inline int64_t fitting_backward_nodes(const FittingLayerPlan& plan,
                                      const torch::Tensor& saved,
                                      const torch::Tensor& d_e,
                                      c10::DeviceType device) {
  TORCH_CHECK(saved.device().type() == device && saved.is_contiguous() &&
                  saved.scalar_type() == torch::kFloat32 &&
                  saved.numel() % plan.saved_width() == 0,
              "Expected a contiguous fp32 saved fitting buffer on ",
              c10::DeviceTypeName(device), " with ", plan.saved_width(),
              " entries per node");
  const int64_t nodes = saved.numel() / plan.saved_width();
  TORCH_CHECK(d_e.numel() == nodes && d_e.device() == saved.device(),
              "Expected one energy cotangent per node on ", saved.device(),
              " for ", nodes, " nodes");
  return nodes;
}
