// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

#include "device/nv/long_range/field/response.h"
#include "graph/tally.h"

namespace deepmd::long_range {

// Types, coordinates and validity bits span the extended domain. Only the
// owned prefix supplies sources to the interaction. The submitting stream
// is current for the projection, local work and gradient accumulation.
struct FrameInputs {
  std::int64_t owned;
  const at::Tensor& types;
  const at::Tensor& node_mask;
  const at::Tensor& coord;
  const std::optional<at::Tensor>& box;
  const at::Tensor& n_node;
  const at::Tensor& offsets;  // Prefix sums for batches with multiple frames.
  const at::Tensor& n_local;
  const at::Tensor& communicator;
  c10::cuda::CUDAStream stream;
  Tally tally;
};

// Fitting routes address full runs and the final short run. Each source
// row has width live columns and zero padding up to stride.
struct DescriptorLayout {
  std::int64_t width, stride, run;

  template <class Apply>
  void for_each_run(std::int64_t rows, const Apply& apply) const {
    for (std::int64_t first = 0; first < rows; first += run) {
      apply(first, std::min(run, rows - first));
    }
  }
};

template <typename T>
struct FeatureTile {
  std::int64_t first, count;
  T* descriptor;
  std::int64_t stride;
};

struct ChargeInteraction {
  const at::Tensor& total_charge;
  const at::Tensor& coefficient;
  std::int64_t kernel, channel, order;
  double spacing, prefactor;
};

// The operator supplies one hidden matrix per layer and may append the
// packed transpose. An evaluation consumes this pack and lends the tile
// callbacks to the descriptor through the last gradient accumulation.
struct ChargeHead {
  std::vector<at::Tensor> ws, bs;
  std::vector<std::int64_t> resnets;
  at::Tensor w_head, b_head, bias;
  std::int64_t act;

  void evaluate(const FrameInputs& frame,
                DescriptorLayout layout,
                const ChargeInteraction& interaction,
                InteractionTerms& terms,
                std::optional<std::vector<std::int64_t>> routes,
                float* rows,
                const std::function<void(long, long, float*)>& fit);
};

}  // namespace deepmd::long_range
