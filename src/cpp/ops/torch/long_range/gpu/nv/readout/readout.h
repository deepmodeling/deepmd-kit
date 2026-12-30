// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/core/Tensor.h>
#include <ATen/ops/from_blob.h>
#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <optional>

#include "local_node_extent.h"

namespace deepmd::long_range {

// A zero-row domain can supply a null pointer. Its device is determined
// by the caller's workspace, never inferred from the borrowed address.
inline at::Tensor workspace_view(void* data,
                                 at::IntArrayRef size,
                                 const at::TensorOptions& options) {
  return at::for_blob(data, size)
      .options(options)
      .target_device(options.device())
      .make_tensor();
}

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
  LocalNodeExtent::Tally tally;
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

// Cartesian components can be disjoint planes of a padded node row.
// A unique writer per (row, axis, channel) applies the transpose in the
// layout of the gradient, which can differ from the input layout.
struct VectorLayout {
  std::int64_t stride, offset[3];
  float scale[3];

  C10_HOST_DEVICE std::int64_t index(std::int64_t row,
                                     int axis,
                                     int channel) const {
    return row * stride + offset[axis] + channel;
  }

  C10_HOST_DEVICE float value(const float* data,
                              std::int64_t row,
                              int axis,
                              int channel) const {
    return data[index(row, axis, channel)] * scale[axis];
  }

  C10_HOST_DEVICE void accumulate(float* gradient,
                                  std::int64_t row,
                                  int axis,
                                  int channel,
                                  float value) const {
    gradient[index(row, axis, channel)] += value * scale[axis];
  }
};

// Each tile borrows only the rows participating in one projection or
// pullback. Scalar and vector gradients can be added at separate stages.
template <typename T>
struct FeatureTile {
  std::int64_t first, count;
  T* descriptor;
  std::int64_t stride;
  T* vectors = nullptr;
  VectorLayout layout{};
};

// Projection visits owned rows before the frame solve. The pullback may
// replay each tile from terminal node state. A saved Jacobian requires
// only the gradient destination; retain_input keeps the original scalar
// features available to readouts that differentiate the projection on demand.
// Vector cotangents enter at the producer's normalization boundary.
struct FeatureRequest {
  bool vectors = false;
  bool retain_input = false;
};

struct FeatureReadout {
  using Features = FeatureTile<const float>;
  using Gradient = FeatureTile<float>;

  std::function<void(const Features&)> project;
  std::function<void(const std::function<void()>&)> solve;
  std::function<void(const Features&, const Gradient&)> accumulate;
  std::function<void(const Gradient&)> inject_vector;
  FeatureRequest request{};
};

// The total strain derivative is reduced before rounding the atomic
// shares. Its value is independent of the requested atomic outputs.
struct InteractionTerms {
  at::Tensor atom_energy, force, atom_virial, frame_virial;
};

// The explicit terms enter the epilogue. The derivative with respect to the
// projected sources feeds the descriptor pullback when forces are requested.
struct FieldResponse {
  InteractionTerms terms;
  at::Tensor derivative;
};

// The sources are ready on the compute stream. The local work may consume
// the descriptor independently of the field solve, even on an empty rank.
FieldResponse evaluate_interaction(
    const FrameInputs& frame,
    const std::function<FieldResponse(CanonicalWorkspace*)>& solve,
    const std::function<void()>& local);

}  // namespace deepmd::long_range
