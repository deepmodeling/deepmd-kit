// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <optional>
#include <utility>

#include "graph_fitting.h"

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

// A fitting network of the fused energy-force operators -- the energy fitting
// or the charge network of a long-range module: its layer plan, weights,
// head, per-type bias and activation.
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

// The fitting routes of the runs of ``run`` nodes into which a fused operator
// splits its node axis, and the buffers they need. The full runs and the tail
// run each take the route of their own size; an absent table, like an empty
// one, leaves both to the rules. Per-layer runs ping-pong their activations.
// A forward-only run needs no transpose or saved state for differentiation.
// A fused run may still need scratch for exchanging columns between CTAs
// or staging a tiled SwiGLU projection.
class FittingRuns {
 public:
  // Deferred per-layer pullbacks retain the pre-activations of all runs.
  // Fused pullbacks always execute in the forward launch.
  enum class Derivative { None, Immediate, Deferred };

  FittingRuns(cudaStream_t stream,
              const FittingNetwork& fitting,
              long run,
              long node_count,
              std::optional<std::vector<int64_t>> table,
              const torch::TensorOptions& f32,
              Derivative derivative = Derivative::Immediate)
      : fitting_(fitting),
        plan_(fitting_chunk_plan(
            fitting.plan,
            fitting.ws,
            node_count,
            run,
            std::move(table).value_or(std::vector<int64_t>{}))) {
    const bool gradients = derivative != Derivative::None;
    if (gradients && plan_.needs_transpose) {
      if (fitting.wt) {
        transposed_ = *fitting.wt;
        transposed_ptr_ = fitting_validate_transposed_weights(
            transposed_, fitting.ws, "graph fitting");
        TORCH_CHECK(
            transposed_ptr_ != nullptr,
            "graph fitting: packed fitting transpose must not be empty");
      } else {
        // An eager fitting may change its weights between evaluations.
        const long elements = fitting_fused_transposed_floats(fitting.ws);
        transposed_ = torch::empty({elements}, f32);
        transposed_ptr_ = transposed_.data_ptr<float>();
        fitting_fused_transpose(stream, fitting.plan, fitting.ws,
                                transposed_.data_ptr<float>());
      }
    }
    if (plan_.per_layer_nodes > 0) {
      const int slots = fitting.plan.n_layer > 1 ? 2 : 1;
      scratch_ = torch::empty(
          {slots, plan_.per_layer_nodes, fitting.plan.width_max}, f32);
      slot_[0] = scratch_[0].data_ptr<float>();
      slot_[1] = slots > 1 ? scratch_[1].data_ptr<float>() : slot_[0];
    }
    // The kept pre-activations of the run from node ``begin`` start at
    // ``begin * saved_width``, a 16-byte boundary, since every hidden width is
    // a multiple of four (check_weights of graph_fitting.cu).
    kept_ = derivative == Derivative::Deferred && plan_.per_layer_nodes > 0;
    const long elements =
        gradients ? (kept_ ? node_count : run) * fitting.plan.saved_width()
                  : fitting_output_workspace(fitting.plan, plan_);
    if (elements) {
      saved_ = torch::empty({elements}, f32);
    }
  }

  // The outputs ``output`` of the ``count`` nodes of the run from node
  // ``begin``, whose descriptor rows are ``x``, and the cotangent ``d_x`` of
  // those rows from the output cotangent ``seed``; ``d_x`` may take the place
  // of ``x``. With Derivative::None both ``d_x`` and ``seed`` are null.
  void output_and_cotangent(cudaStream_t stream,
                            long begin,
                            long count,
                            const float* x,
                            float* d_x,
                            long width,
                            const long* node_type,
                            const double* seed,
                            double* output,
                            long input_stride = -1) const {
    forward(stream, begin, count, x, d_x, width, node_type, seed, output,
            input_stride);
    backward(stream, begin, count, seed, d_x, input_stride);
  }

  // The outputs of a run as in output_and_cotangent, and on a route of the
  // fused network its requested cotangent as well. A per-layer run with
  // a requested cotangent saves its pre-activations for backward().
  void forward(cudaStream_t stream,
               long begin,
               long count,
               const float* x,
               float* d_x,
               long width,
               const long* node_type,
               const double* seed,
               double* output,
               long input_stride = -1) const {
    const FittingNetwork& fitting = fitting_;
    const int64_t route = plan_.route_for(count);
    if (route != kFittingPerLayer) {
      fitting_energy_gradient_range(
          stream, fitting.plan, x, width, node_type, fitting.ws, fitting.bs,
          fitting.resnets, fitting.w_head, fitting.b_head, fitting.bias_atom_e,
          fitting.act, transposed_ptr_, seed, count, saved(begin), output, d_x,
          route, input_stride);
      return;
    }
    fitting_forward_range(stream, fitting.plan, x, width, node_type, fitting.ws,
                          fitting.bs, fitting.resnets, fitting.w_head,
                          fitting.b_head, fitting.bias_atom_e, fitting.act,
                          count, d_x ? saved(begin) : nullptr, slot_, output,
                          input_stride);
  }

  // The cotangent ``d_x`` of a run of the per-layer kernels from ``seed``,
  // after its forward(); nothing for a run of the fused network, whose
  // forward() has formed it. Immediate pullbacks follow their own forward.
  void backward(cudaStream_t stream,
                long begin,
                long count,
                const double* seed,
                float* d_x,
                long input_stride = -1) const {
    if (!d_x || plan_.route_for(count) != kFittingPerLayer) {
      return;
    }
    const FittingNetwork& fitting = fitting_;
    fitting_backward_range(
        stream, fitting.plan, seed, saved(begin), fitting.ws, fitting.bs,
        fitting.resnets, fitting.w_head, fitting.act, count, slot_[0],
        fitting.plan.n_layer > 1 ? slot_[1] : nullptr, d_x, input_stride);
  }

 private:
  float* saved(long begin) const {
    if (!saved_.defined()) {
      return nullptr;
    }
    return saved_.data_ptr<float>() +
           (kept_ ? begin * fitting_.plan.saved_width() : 0);
  }

  const FittingNetwork& fitting_;
  FittingChunkPlan plan_;
  bool kept_ = false;
  torch::Tensor transposed_;
  const float* transposed_ptr_ = nullptr;
  torch::Tensor scratch_;
  torch::Tensor saved_;
  float* slot_[2] = {nullptr, nullptr};
};

}  // namespace deepmd
