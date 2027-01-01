// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Fused energy fitting network of the graph lower on the CPU.
//
//   h_0 = act(x @ W_0 + b_0)                 (+ identity residual when square)
//   h_l = act(h_{l-1} @ W_l + b_l)
//   e   = h_{L-1} @ w_head + b_head + bias_atom_e[atype]        (fp64 output)
//
// The GEMM epilogue combines bias, activation and the optional residual.
// The backward pass uses the tanh output or the biased SiLU input.

#include "graph_fitting.h"

#include <ATen/Parallel.h>
#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <tuple>
#include <vector>

#include "activation.h"
#include "device/cpu/dispatch/isa.h"
#include "fitting/fitting_plan.h"
#include "ops/registration/operators.h"

namespace {

/// Nodes per parallel chunk of an elementwise epilogue.
constexpr int64_t kEpilogueGrain = 64;

template <int64_t Act>
inline float activation(float z) {
  return Act == kFittingTanh ? deepmd::fast_tanh(z)
                             : z * deepmd::fast_sigmoid(z);
}

/// Tanh has an algebraic derivative in terms of its output. SiLU needs
/// the biased input to recompute its sigmoid.
template <int64_t Act>
inline float activation_state(float biased, float value) {
  return Act == kFittingTanh ? value : biased;
}

/// Activation derivative, from the state the forward stored.
template <int64_t Act>
inline float derivative_from_state(float state) {
  if (Act == kFittingTanh) {
    return 1.0f - state * state;
  }
  const float s = deepmd::fast_sigmoid(state);
  return s * (1.0f + state * (1.0f - s));
}

/// Bias, activation and optional identity residual of one layer.
///
/// The pre-activation buffer is overwritten in place with the state the
/// backward needs, so the layer costs one pass whatever that state is.
template <int64_t Act>
void layer_epilogue(int64_t nodes,
                    int64_t width,
                    float* DEEPMD_RESTRICT pre,
                    const float* DEEPMD_RESTRICT bias,
                    const float* DEEPMD_RESTRICT residual,
                    float* DEEPMD_RESTRICT out) {
  at::parallel_for(0, nodes, kEpilogueGrain, [&](int64_t begin, int64_t end) {
    for (int64_t node = begin; node < end; ++node) {
      float* DEEPMD_RESTRICT row = pre + node * width;
      float* DEEPMD_RESTRICT target = out + node * width;
      const float* skip = residual ? residual + node * width : nullptr;
      for (int64_t channel = 0; channel < width; ++channel) {
        const float biased = row[channel] + (bias ? bias[channel] : 0.0f);
        const float value = activation<Act>(biased);
        row[channel] = activation_state<Act>(biased, value);
        target[channel] = skip ? value + skip[channel] : value;
      }
    }
  });
}

/// Compute the head dot product in float32 and add both biases in float64.
void head(int64_t nodes,
          int64_t width,
          const float* DEEPMD_RESTRICT activation_in,
          const float* DEEPMD_RESTRICT weight,
          float head_bias,
          const double* DEEPMD_RESTRICT atom_bias,
          const int64_t* DEEPMD_RESTRICT atype,
          double* DEEPMD_RESTRICT energy) {
  at::parallel_for(0, nodes, kEpilogueGrain, [&](int64_t begin, int64_t end) {
    for (int64_t node = begin; node < end; ++node) {
      const float* DEEPMD_RESTRICT row = activation_in + node * width;
      float total = 0.0f;
      for (int64_t channel = 0; channel < width; ++channel) {
        total += row[channel] * weight[channel];
      }
      energy[node] = static_cast<double>(total) +
                     static_cast<double>(head_bias) + atom_bias[atype[node]];
    }
  });
}

/// Seed the backward from the head cotangent, then convert it in place.
///
/// The last layer's output cotangent is the outer product of the per-node
/// energy cotangent with the head weight, which is cheaper to form here than
/// to materialize as a tensor.
template <int64_t Act>
void seed_epilogue(int64_t nodes,
                   int64_t width,
                   const double* DEEPMD_RESTRICT energy_cotangent,
                   const float* DEEPMD_RESTRICT head_weight,
                   const float* DEEPMD_RESTRICT state,
                   float* DEEPMD_RESTRICT pre_cotangent,
                   float* DEEPMD_RESTRICT residual_out) {
  at::parallel_for(0, nodes, kEpilogueGrain, [&](int64_t begin, int64_t end) {
    for (int64_t node = begin; node < end; ++node) {
      const float seed = static_cast<float>(energy_cotangent[node]);
      const float* DEEPMD_RESTRICT row = state + node * width;
      float* DEEPMD_RESTRICT target = pre_cotangent + node * width;
      float* skip = residual_out ? residual_out + node * width : nullptr;
      for (int64_t channel = 0; channel < width; ++channel) {
        const float upstream = seed * head_weight[channel];
        if (skip) {
          skip[channel] = upstream;
        }
        target[channel] = upstream * derivative_from_state<Act>(row[channel]);
      }
    }
  });
}

/// Convert an output cotangent into a pre-activation cotangent in place.
template <int64_t Act>
void backward_epilogue(int64_t nodes,
                       int64_t width,
                       const float* DEEPMD_RESTRICT state,
                       float* DEEPMD_RESTRICT cotangent,
                       float* DEEPMD_RESTRICT residual_out) {
  at::parallel_for(0, nodes, kEpilogueGrain, [&](int64_t begin, int64_t end) {
    for (int64_t node = begin; node < end; ++node) {
      const float* DEEPMD_RESTRICT row = state + node * width;
      float* DEEPMD_RESTRICT target = cotangent + node * width;
      if (residual_out != nullptr) {
        float* DEEPMD_RESTRICT skip = residual_out + node * width;
        for (int64_t channel = 0; channel < width; ++channel) {
          skip[channel] = target[channel];
        }
      }
      for (int64_t channel = 0; channel < width; ++channel) {
        target[channel] *= derivative_from_state<Act>(row[channel]);
      }
    }
  });
}

/// Wrap a raw buffer as a node-major matrix without copying.
torch::Tensor as_matrix(float* data,
                        int64_t nodes,
                        int64_t width,
                        const torch::TensorOptions& options) {
  return torch::from_blob(data, {nodes, width}, options);
}

/// Evaluate every layer of one node range and its per-atom energy.
void fitting_forward_range(const FittingLayerPlan& plan,
                           const float* input,
                           int64_t input_width,
                           const int64_t* atype,
                           const std::vector<torch::Tensor>& ws,
                           const std::vector<torch::Tensor>& bs,
                           const std::vector<int64_t>& resnets,
                           const torch::Tensor& w_head,
                           const torch::Tensor& b_head,
                           const torch::Tensor& bias_atom_e,
                           int64_t act,
                           int64_t nodes,
                           float* saved,
                           float* const activation_slot[2],
                           double* energy) {
  const at::NoGradGuard guard;
  const auto options = ws[0].options();
  const float* current = input;
  int64_t width_in = input_width;
  for (int layer = 0; layer < plan.n_layer; ++layer) {
    const int64_t width_out = ws[layer].size(1);
    float* pre = saved + plan.offset[layer] * nodes;
    float* out = activation_slot[layer & 1];
    auto pre_matrix = as_matrix(pre, nodes, width_out, options);
    torch::mm_out(pre_matrix,
                  torch::from_blob(const_cast<float*>(current),
                                   {nodes, width_in}, options),
                  ws[layer]);
    const bool residual = resnets[layer] && width_out == width_in;
    dispatch_fitting_activation(act, [&](auto tag) {
      layer_epilogue<decltype(tag)::value>(
          nodes, width_out, pre,
          bs[layer].numel() ? bs[layer].const_data_ptr<float>() : nullptr,
          residual ? current : nullptr, out);
    });
    current = out;
    width_in = width_out;
  }
  head(nodes, width_in, current, w_head.const_data_ptr<float>(),
       b_head.numel() ? b_head.const_data_ptr<float>()[0] : 0.0f,
       bias_atom_e.const_data_ptr<double>(), atype, energy);
}

/// Propagate the head cotangent of one node range back to the input.
void fitting_backward_range(const FittingLayerPlan& plan,
                            const double* energy_cotangent,
                            const float* saved,
                            const std::vector<torch::Tensor>& ws,
                            const std::vector<int64_t>& resnets,
                            const torch::Tensor& w_head,
                            int64_t act,
                            int64_t nodes,
                            float* cotangent,
                            float* cotangent_next,
                            float* input_cotangent) {
  const at::NoGradGuard guard;
  const auto options = ws[0].options();
  for (int layer = plan.n_layer - 1; layer >= 0; --layer) {
    const int64_t width_out = ws[layer].size(1);
    const int64_t width_in = ws[layer].size(0);
    const float* state = saved + plan.offset[layer] * nodes;
    float* out = layer > 0 ? cotangent_next : input_cotangent;
    const bool residual = resnets[layer] && width_out == width_in;
    dispatch_fitting_activation(act, [&](auto tag) {
      constexpr int64_t kAct = decltype(tag)::value;
      if (layer == plan.n_layer - 1) {
        seed_epilogue<kAct>(nodes, width_out, energy_cotangent,
                            w_head.const_data_ptr<float>(), state, cotangent,
                            residual ? out : nullptr);
      } else {
        backward_epilogue<kAct>(nodes, width_out, state, cotangent,
                                residual ? out : nullptr);
      }
    });
    auto out_matrix = as_matrix(out, nodes, width_in, options);
    auto cotangent_matrix = as_matrix(cotangent, nodes, width_out, options);
    if (residual) {
      out_matrix.addmm_(cotangent_matrix, ws[layer].t());
    } else {
      torch::mm_out(out_matrix, cotangent_matrix, ws[layer].t());
    }
    if (layer > 0) {
      std::swap(cotangent, cotangent_next);
    }
  }
}

FittingLayerPlan validate(const char* operation,
                          const torch::Tensor& x,
                          const torch::Tensor& atype,
                          const std::vector<torch::Tensor>& ws,
                          const std::vector<torch::Tensor>& bs,
                          const std::vector<int64_t>& resnets,
                          const torch::Tensor& w_head,
                          const torch::Tensor& b_head,
                          const torch::Tensor& bias_atom_e,
                          int64_t act) {
  auto plan = fitting_layer_plan(ws, act, FittingActivations::Elementwise);
  check_fitting_inputs(operation, x, atype, ws, torch::kCPU);
  check_fitting_parameters(plan, ws, bs, resnets, w_head, x.device());
  check_fitting_biases(b_head, bias_atom_e, x.device());
  // Validate every index before the tiled energy-gradient operator overwrites
  // descriptor rows with their cotangents. Checking in the head epilogue could
  // leave the input partially modified when a later tile contains an invalid
  // atom type.
  if (atype.numel() != 0) {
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

}  // namespace

namespace deepmd::cpu {

std::tuple<torch::Tensor, torch::Tensor> graph_fitting(
    torch::Tensor x,
    torch::Tensor atype,
    std::vector<torch::Tensor> ws,
    std::vector<torch::Tensor> bs,
    std::vector<int64_t> resnets,
    torch::Tensor w_head,
    torch::Tensor b_head,
    torch::Tensor bias_atom_e,
    int64_t act) {
  const auto plan = validate("graph_fitting", x, atype, ws, bs, resnets, w_head,
                             b_head, bias_atom_e, act);
  const int64_t nodes = x.size(0);
  auto options = x.options();
  auto energy = torch::empty({nodes, 1}, options.dtype(torch::kFloat64));
  auto saved = torch::empty({nodes * plan.saved_width()}, options);
  if (nodes == 0) {
    return {energy, saved};
  }
  FittingScratch scratch(plan.n_layer, nodes, plan.width_max, options);
  fitting_forward_range(plan, x.const_data_ptr<float>(), x.size(1),
                        atype.const_data_ptr<int64_t>(), ws, bs, resnets,
                        w_head, b_head, bias_atom_e, act, nodes,
                        saved.data_ptr<float>(), scratch.slot,
                        energy.data_ptr<double>());
  return {energy, saved};
}

torch::Tensor graph_fitting_backward(torch::Tensor d_e,
                                     torch::Tensor saved,
                                     std::vector<torch::Tensor> ws,
                                     std::vector<torch::Tensor> bs,
                                     std::vector<int64_t> resnets,
                                     torch::Tensor w_head,
                                     int64_t act) {
  const auto plan =
      fitting_layer_plan(ws, act, FittingActivations::Elementwise);
  const auto nodes = fitting_backward_nodes(plan, saved, d_e, torch::kCPU);
  check_fitting_parameters(plan, ws, bs, resnets, w_head, saved.device());
  auto options = saved.options();
  auto input_cotangent = torch::empty({nodes, ws[0].size(0)}, options);
  if (nodes == 0) {
    return input_cotangent;
  }
  FittingScratch scratch(plan.n_layer, nodes, plan.width_max, options);
  fitting_backward_range(
      plan, d_e.to(torch::kFloat64).contiguous().const_data_ptr<double>(),
      saved.const_data_ptr<float>(), ws, resnets, w_head, act, nodes,
      scratch.slot[0], scratch.slot[1], input_cotangent.data_ptr<float>());
  return input_cotangent;
}

// Energy and descriptor cotangent of one inference step, evaluated over runs
// of nodes so that the layer activations of a run retire before the next
// begins. The descriptor buffer is overwritten with its own cotangent, which
// the caller no longer needs in its forward form.
torch::Tensor graph_fitting_energy_gradient(torch::Tensor x,
                                            torch::Tensor atype,
                                            std::vector<torch::Tensor> ws,
                                            std::vector<torch::Tensor> bs,
                                            std::vector<int64_t> resnets,
                                            torch::Tensor w_head,
                                            torch::Tensor b_head,
                                            torch::Tensor bias_atom_e,
                                            int64_t act,
                                            torch::Tensor seed,
                                            int64_t tile) {
  const auto plan = validate("graph_fitting_energy_gradient", x, atype, ws, bs,
                             resnets, w_head, b_head, bias_atom_e, act);
  const int64_t nodes = x.size(0);
  TORCH_CHECK(seed.numel() == nodes && seed.device() == x.device(),
              "graph_fitting_energy_gradient: seed must carry one entry per "
              "node on the device of x");
  auto options = x.options();
  auto energy = torch::empty({nodes, 1}, options.dtype(torch::kFloat64));
  if (nodes == 0) {
    return energy;
  }
  auto seed_contiguous = seed.to(torch::kFloat64).contiguous();
  const int64_t run = tile > 0 ? std::min(tile, nodes) : nodes;
  auto saved = torch::empty({run * plan.saved_width()}, options);
  // Only the saved state survives the forward pass. The backward pass
  // reuses the activation slots for its two alternating cotangents.
  FittingScratch scratch(plan.n_layer, run, plan.width_max, options);
  const int64_t width = x.size(1);
  float* descriptor = x.data_ptr<float>();
  for (int64_t begin = 0; begin < nodes; begin += run) {
    const int64_t count = std::min(run, nodes - begin);
    fitting_forward_range(plan, descriptor + begin * width, width,
                          atype.const_data_ptr<int64_t>() + begin, ws, bs,
                          resnets, w_head, b_head, bias_atom_e, act, count,
                          saved.data_ptr<float>(), scratch.slot,
                          energy.data_ptr<double>() + begin);
    fitting_backward_range(
        plan, seed_contiguous.const_data_ptr<double>() + begin,
        saved.const_data_ptr<float>(), ws, resnets, w_head, act, count,
        scratch.slot[0], scratch.slot[1], descriptor + begin * width);
  }
  return energy;
}

}  // namespace deepmd::cpu

void deepmd::register_cpu_fitting(torch::Library& library) {
  library.impl("graph_fitting", torch::kCPU, &cpu::graph_fitting);
  library.impl("graph_fitting_backward", torch::kCPU,
               &cpu::graph_fitting_backward);
  library.impl("graph_fitting_energy_gradient", torch::kCPU,
               &cpu::graph_fitting_energy_gradient);
}
