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
  int64_t products = 0;
  std::optional<torch::Tensor> packed_weights = {};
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
              Derivative derivative = Derivative::Immediate,
              FittingSplit split = {});

  const FittingSplit& split() const { return split_; }
  const torch::Tensor& transpose() const { return transposed_; }

  // Inputs and outputs start at this run's first row. d_x may alias x.
  // Pad x with zeros through input_stride for vector loads. A forward-only
  // run receives null d_x and seed. A split run computes the pullback now
  // and retains the accepted slopes if a reverse product needs FP32.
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
               long input_stride = -1) const;

  // The cotangent ``d_x`` of a run of the per-layer kernels from ``seed``,
  // after its forward(); nothing for a run of the fused network, whose
  // forward() has formed it. Immediate pullbacks follow their own forward.
  void backward(cudaStream_t stream,
                long begin,
                long count,
                const double* seed,
                float* d_x,
                long input_stride = -1) const;

 private:
  int64_t route_for(long count) const {
    return count == run_ ? full_route_ : tail_route_;
  }

  float* saved(long begin) const {
    if (!saved_.defined()) {
      return nullptr;
    }
    return saved_.data_ptr<float>() +
           (kept_ ? begin * fitting_.plan.saved_width() : 0);
  }

  const FittingNetwork& fitting_;
  FittingSplit split_;
  long run_;
  int64_t full_route_ = 0, tail_route_ = 0;
  bool kept_ = false;
  torch::Tensor transposed_;
  torch::Tensor scratch_;
  torch::Tensor saved_;
  float* slot_[2] = {nullptr, nullptr};
};

}  // namespace deepmd
