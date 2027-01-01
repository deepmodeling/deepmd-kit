// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cuda_runtime_api.h>

#include "graph_fitting.h"

namespace deepmd {

// A positive route identifies a compiled shape. Ordinary networks can
// also use the per-layer path. SwiGLU selects a panel or a tiled projection.
constexpr int64_t kFittingPerLayer = -1;
constexpr int64_t kFittingRules = 0;

struct FittingChunkPlan {
  long nodes = 0;
  long run = 0;
  long tail = 0;
  int64_t full_route = kFittingPerLayer;
  int64_t tail_route = kFittingPerLayer;

  long per_layer_nodes() const {
    if (full_route == kFittingPerLayer) {
      return run;
    }
    return tail_route == kFittingPerLayer ? tail : 0;
  }

  int64_t route_for(long count) const {
    return count == run ? full_route : tail_route;
  }
};

/// Execute a fitting network in contiguous runs on one stream. Weights
/// and the layer plan are borrowed. Transposed weights and working storage
/// remain live until the last pullback.
class FittingRuns {
 public:
  // A deferred pullback requires forward runs in order on one stream,
  // with the short tail last. Fused pullbacks execute in the forward launch.
  enum class Derivative { None, Immediate, Deferred };

  // Whole-model inference selects the full and tail routes independently.
  FittingRuns(cudaStream_t stream,
              const FittingNetwork& fitting,
              long run,
              long node_count,
              std::optional<std::vector<int64_t>> table,
              const torch::TensorOptions& f32,
              Derivative derivative);

  FittingRuns(cudaStream_t stream,
              const FittingNetwork& fitting,
              FittingChunkPlan chunks,
              const torch::TensorOptions& f32,
              Derivative derivative);

  // Pointers refer to the first node of the run. Descriptor and cotangent
  // rows may start at any float boundary and d_x may replace x. Where
  // input_stride exceeds width, x must have a zero-padded tail because
  // aligned loads read complete float4 groups. Hidden rows and transposed
  // sheets are 16-byte aligned. With Derivative::None, seed and d_x are null.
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

  // Complete a per-layer run after forward(). A fused run already
  // produced its cotangent in the same launch as the output.
  void backward(cudaStream_t stream,
                long begin,
                long count,
                const double* seed,
                float* d_x,
                long input_stride = -1) const;

 private:
  float* saved(long begin) const;

  FittingParameters parameters_;
  FittingChunkPlan chunks_;
  FusedNetwork fused_{};
  torch::Tensor transposed_;
  FittingScratch scratch_;
  torch::Tensor saved_;
  long saved_stride_ = 0;
};

}  // namespace deepmd
