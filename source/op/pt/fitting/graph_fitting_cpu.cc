// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Fused energy fitting network of the graph lower on the CPU.
//
//   h_0 = act(x @ W_0 + b_0)                 (+ identity residual when square)
//   h_l = act(h_{l-1} @ W_l + b_l)
//   e   = h_{L-1} @ w_head + b_head + bias_atom_e[atype]        (fp64 output)
//
// BLAS writes pre-activations. The epilogue replaces them in place with
// local derivatives, one per channel for dense layers and two for gates.

#include <ATen/Parallel.h>
#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <tuple>
#include <vector>

#include "activation.h"
#include "cpu/dispatch.h"
#include "fitting_plan.h"

namespace {

/// Nodes per parallel chunk of an elementwise epilogue.
///
/// The epilogues are bandwidth bound, so the chunk only has to be large
/// enough that the fork cost disappears against a row of a few hundred
/// floats.
constexpr int64_t kEpilogueGrain = 64;

template <int Act>
void layer_epilogue(int64_t nodes,
                    int64_t width,
                    float* DEEPMD_RESTRICT pre,
                    const float* bias,
                    const float* dt,
                    const float* residual,
                    float* DEEPMD_RESTRICT out) {
  constexpr bool gated = Act == kFittingSwiGLU;
  at::parallel_for(0, nodes, kEpilogueGrain, [&](int64_t begin, int64_t end) {
    for (int64_t node = begin; node < end; ++node) {
      float* row = pre + node * width * (gated ? 2 : 1);
      for (int64_t c = 0; c < width; ++c) {
        const float z = row[c] + (bias ? bias[c] : 0.f);
        float value;
        if constexpr (gated) {
          const float u = row[c + width] + (bias ? bias[c + width] : 0.f);
          const deepmd::SwiGLUPair pair(z, u);
          value = pair.activation();
          pair.pullback(1.f, row[c], row[c + width]);
        } else {
          const auto a = deepmd::activation(Act, z);
          value = a.x;
          row[c] = a.y;
        }
        if (dt) {
          value *= dt[c];
          row[c] *= dt[c];
        }
        const auto i = node * width + c;
        out[i] = value + (residual ? residual[i] : 0.f);
      }
    }
  });
}

// Each row of the narrow cotangent expands into two branches at a gate.
// Keep it intact until BLAS consumes the entire expanded input.
void pullback(const FittingLayerPlan& plan,
              const torch::Tensor& seed,
              const torch::Tensor& saved,
              const std::vector<torch::Tensor>& ws,
              const std::vector<int64_t>& resnets,
              const torch::Tensor& head,
              const torch::Tensor& scratch,
              torch::Tensor dx) {
  const auto nodes = dx.size(0);
  const auto* de = seed.const_data_ptr<double>();
  const auto* weight = head.const_data_ptr<float>();
  auto projected = scratch.select(0, 0);
  auto next = scratch.select(0, std::min(plan.n_layer - 1, 1));
  for (int l = plan.n_layer - 1; l >= 0; --l) {
    const auto din = ws[l].size(0), dout = ws[l].size(1);
    const auto width = dout / plan.columns_per_channel;
    const bool residual = resnets[l] && width == din;
    const auto* slope = saved.const_data_ptr<float>() + plan.offset[l] * nodes;
    auto dz = projected.narrow(0, 0, nodes * dout).view({nodes, dout});
    auto out = l ? next.narrow(0, 0, nodes * din).view({nodes, din}) : dx;
    auto* gradient = dz.data_ptr<float>();
    const auto* input =
        (plan.gated() ? next : projected).const_data_ptr<float>();
    auto* skip = residual ? out.data_ptr<float>() : nullptr;
    at::parallel_for(0, nodes, kEpilogueGrain, [&](int64_t first, int64_t end) {
      for (auto n = first; n < end; ++n) {
        for (int64_t c = 0; c < width; ++c) {
          const auto i = n * width + c, j = n * dout + c;
          const float g =
              l + 1 == plan.n_layer ? float(de[n]) * weight[c] : input[i];
          if (skip) {
            skip[i] = g;
          }
          gradient[j] = g * slope[j];
          if (plan.gated()) {
            gradient[j + width] = g * slope[j + width];
          }
        }
      }
    });
    if (residual) {
      out.addmm_(dz, ws[l].t());
    } else {
      torch::mm_out(out, dz, ws[l].t());
    }
    if (!plan.gated()) {
      std::swap(projected, next);
    }
  }
}

// Standalone forward retains every sheet. A joint call replaces its input
// with the gradient, then reuses the sheets on the next tile.
using Result = std::tuple<torch::Tensor, torch::Tensor>;
Result evaluate(torch::Tensor x,
                const torch::Tensor& atype,
                const std::vector<torch::Tensor>& ws,
                const std::vector<torch::Tensor>& bs,
                const std::vector<int64_t>& resnets,
                const torch::Tensor& head,
                const torch::Tensor& b_head,
                const torch::Tensor& atom_bias,
                int64_t act,
                torch::Tensor seed = {},
                int64_t tile = 0) {
  const at::NoGradGuard guard;
  const auto plan = validate_fitting_forward_inputs(
      "graph_fitting", x, atype, ws, atom_bias, act, torch::kCPU);
  check_fitting_layout(ws, bs, resnets, head, plan.columns_per_channel);
  const auto n = x.size(0), run = tile > 0 ? std::min(n, tile) : n;
  auto energy = torch::empty({n, 1}, atom_bias.options());
  auto saved = torch::empty({run * plan.saved_width()}, x.options());
  if (!n) {
    return {energy, saved};
  }
  if (seed.defined()) {
    TORCH_CHECK(
        seed.numel() == n,
        "graph_fitting_energy_gradient: seed must carry one entry per node");
    seed = seed.to(torch::kFloat64).contiguous().view({n});
  }
  auto scratch = torch::empty({std::min(plan.n_layer, 2), run * plan.width_max},
                              x.options());
  const auto* w = head.const_data_ptr<float>();
  const auto bias = b_head.numel() ? b_head.const_data_ptr<float>()[0] : 0.f;
  const auto* types = atype.const_data_ptr<int64_t>();
  const auto* offsets = atom_bias.const_data_ptr<double>();
  auto* output = energy.data_ptr<double>();
  for (int64_t first = 0; first < n; first += run) {
    const auto nodes = std::min(n - first, run);
    auto input = x.narrow(0, first, nodes);
    auto cur = input;
    for (int l = 0; l < plan.n_layer; ++l) {
      const auto cols = ws[l].size(1), width = cols / plan.columns_per_channel;
      auto pre = saved.narrow(0, plan.offset[l] * nodes, nodes * cols)
                     .view({nodes, cols});
      torch::mm_out(pre, cur, ws[l]);
      auto out =
          scratch[l & 1].narrow(0, 0, nodes * width).view({nodes, width});
      const auto* b = bs[l].numel() ? bs[l].const_data_ptr<float>() : nullptr;
      const auto* skip = resnets[l] && cur.size(1) == width
                             ? cur.const_data_ptr<float>()
                             : nullptr;
      dispatch_fitting_activation<true, true>(act, [&](auto tag) {
        layer_epilogue<decltype(tag)::value>(
            nodes, width, pre.data_ptr<float>(), b,
            has_timestep(bs[l]) ? b + width : nullptr, skip,
            out.data_ptr<float>());
      });
      cur = out;
    }
    const auto* rows = cur.const_data_ptr<float>();
    const auto width = cur.size(1);
    at::parallel_for(0, nodes, kEpilogueGrain, [&](int64_t begin, int64_t end) {
      for (auto i = begin; i < end; ++i) {
        float total = 0.f;
        for (int64_t c = 0; c < width; ++c) {
          total += rows[i * width + c] * w[c];
        }
        output[first + i] =
            double(total) + double(bias) + offsets[types[first + i]];
      }
    });
    if (seed.defined()) {
      pullback(plan, seed.narrow(0, first, nodes), saved, ws, resnets, head,
               scratch, input);
    }
  }
  return {energy, saved};
}

Result graph_fitting(torch::Tensor x,
                     torch::Tensor atype,
                     std::vector<torch::Tensor> ws,
                     std::vector<torch::Tensor> bs,
                     std::vector<int64_t> resnets,
                     torch::Tensor w_head,
                     torch::Tensor b_head,
                     torch::Tensor atom_bias,
                     int64_t act) {
  return evaluate(x, atype, ws, bs, resnets, w_head, b_head, atom_bias, act);
}

torch::Tensor graph_fitting_backward(torch::Tensor d_e,
                                     torch::Tensor saved,
                                     std::vector<torch::Tensor> ws,
                                     std::vector<torch::Tensor> bs,
                                     std::vector<int64_t> resnets,
                                     torch::Tensor w_head,
                                     int64_t act) {
  const FittingLayerPlan plan = fitting_layer_plan(ws, act);
  check_fitting_layout(ws, bs, resnets, w_head, plan.columns_per_channel);
  TORCH_CHECK(plan.saved_width() > 0 && saved.numel() % plan.saved_width() == 0,
              "graph_fitting_backward: the saved buffer does not match the "
              "layer widths");
  const int64_t nodes = saved.numel() / plan.saved_width();
  TORCH_CHECK(
      saved.is_contiguous() && d_e.numel() == nodes,
      "graph_fitting_backward: expected contiguous state and one seed per row");
  auto options = saved.options();
  auto input_cotangent = torch::empty({nodes, ws[0].size(0)}, options);
  if (nodes == 0) {
    return input_cotangent;
  }
  const int64_t sheet = nodes * plan.width_max;
  auto scratch = torch::empty({std::min(plan.n_layer, 2), sheet}, options);
  const at::NoGradGuard guard;
  pullback(plan, d_e.to(torch::kFloat64).contiguous(), saved, ws, resnets,
           w_head, scratch, input_cotangent);
  return input_cotangent;
}

torch::Tensor graph_fitting_energy_gradient(
    torch::Tensor x,
    torch::Tensor atype,
    std::vector<torch::Tensor> ws,
    std::vector<torch::Tensor> bs,
    std::vector<int64_t> resnets,
    torch::Tensor w_head,
    torch::Tensor b_head,
    torch::Tensor bias_atom_e,
    int64_t act,
    torch::Tensor seed,
    int64_t tile,
    int64_t products,
    const std::optional<torch::Tensor>& packed_weights) {
  check_fitting_products(products);
  TORCH_CHECK(products == 0,
              "graph_fitting: split products unavailable on CPU, use fp32");
  return std::get<0>(evaluate(x, atype, ws, bs, resnets, w_head, b_head,
                              bias_atom_e, act, seed, tile));
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(deepmd, library) {
  library.impl("graph_fitting", torch::kCPU, &graph_fitting);
  library.impl("graph_fitting_backward", torch::kCPU, &graph_fitting_backward);
  library.impl("graph_fitting_energy_gradient", torch::kCPU,
               &graph_fitting_energy_gradient);
}
