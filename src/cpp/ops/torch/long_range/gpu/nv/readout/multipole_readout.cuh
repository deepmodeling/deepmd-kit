// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "long_range/gpu/nv/multipole.cuh"
#include "math/gpu/nv/reduction.cuh"

namespace deepmd::long_range {
namespace {

// A warp contracts one active row. The caller selects either a shared
// coefficient vector or the coefficients of this row. Keeping the row
// operations local lets a source kernel write the charge in the same pass.
__device__ __forceinline__ void contract_vectors(
    const FeatureTile<const float>& tile,
    int64_t row,
    int channels,
    const float* coefficients,
    double* dipole) {
  const int lane = threadIdx.x % 32;
  double value[3] = {};
  for (int j = lane; j < channels; j += 32) {
    const double weight = coefficients[j];
#pragma unroll
    for (int axis = 0; axis < 3; ++axis) {
      value[axis] += weight * tile.layout.value(tile.vectors, row, axis, j);
    }
  }
#pragma unroll
  for (int axis = 0; axis < 3; ++axis) {
    const double sum = warp_reduce(value[axis]);
    if (lane == 0) {
      dipole[axis] = sum;
    }
  }
}

// Each transpose has one writer per active (row, channel). Coefficient
// derivatives use the forward layout. Vector derivatives accumulate into
// an independent tile, which may have different strides and axis scales.
__device__ __forceinline__ double vector_coefficient_gradient(
    const FeatureTile<const float>& tile,
    int64_t row,
    int channel,
    const double* gradient) {
  double sum = 0.;
#pragma unroll
  for (int axis = 0; axis < 3; ++axis) {
    sum += gradient[axis] * tile.layout.value(tile.vectors, row, axis, channel);
  }
  return sum;
}

__device__ __forceinline__ void accumulate_vector_gradient(
    const FeatureTile<float>& tile,
    int64_t row,
    int channel,
    float coefficient,
    const double* gradient) {
#pragma unroll
  for (int axis = 0; axis < 3; ++axis) {
    tile.layout.accumulate(tile.vectors, row, axis, channel,
                           static_cast<float>(gradient[axis] * coefficient));
  }
}

// With a fixed target Q and positive weights w on active owners, the
// projection is q' = q - w s, s = (sum(q) - Q) / sum(w). Its pullback
// maps g to dq = g - sum(w g) / sum(w) and dw = -s dq. The source and
// cotangent are multipole rows. Only the charge component is overwritten.
struct WeightedChargeProjection {
  const double* weight;  // One positive weight per active owner slot.
  const double* target;  // One prescribed charge per frame.
  // For F frames, the first 2F entries store (sum(q), sum(w)) pairs.
  // The last F entries hold sum(w g) during the pullback.
  double* sums;
};

template <bool Transpose>
__global__ void weighted_charge_slices(MultipoleRows nodes,
                                       const double* weight,
                                       const double* source,
                                       double* partial) {
  const auto rows = nodes.slice();
  double values[Transpose ? 1 : 2] = {};
  for (int64_t i = rows.begin + threadIdx.x; i < rows.end; i += kFrameThreads) {
    if (!nodes.mask[i]) {
      continue;
    }
    if constexpr (Transpose) {
      values[0] += source[4 * i] * weight[i];
    } else {
      values[0] += source[4 * i];
      values[1] += weight[i];
    }
  }
  write_slice_sum(values, partial);
}

template <bool Transpose>
__global__ void weighted_charge_rows(MultipoleRows nodes,
                                     WeightedChargeProjection projection,
                                     double* source,
                                     double* weight_gradient) {
  const int64_t i = int64_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i >= nodes.size) {
    return;
  }
  double& q = source[4 * i];
  if (!nodes.mask[i]) {
    q = 0.;
    if constexpr (Transpose) {
      weight_gradient[i] = 0.;
    }
    return;
  }
  // Only a nonempty frame reaches this division. Its mass is positive
  // but can be less than one.
  const int f = nodes.frame(i);
  const double mass = projection.sums[2 * f + 1];
  const double shift = (projection.sums[2 * f] - projection.target[f]) / mass;
  if constexpr (Transpose) {
    q -= projection.sums[2LL * nodes.frames + f] / mass;
    weight_gradient[i] = -shift * q;
  } else {
    q -= projection.weight[i] * shift;
  }
}

// A rank with no local owners still participates in the frame reduction.
// The caller keeps the prepared stream current and the forward sums alive
// through the pullback. The forward pass takes a null weight_gradient.
// The transpose writes a gradient for each owner slot.
template <bool Transpose>
inline void project_weighted_charges(const MultipoleSystem& sys,
                                     WeightedChargeProjection projection,
                                     double* source,
                                     double* weight_gradient) {
  if (!sys.frames) {
    return;
  }
  const MultipoleRows nodes(sys, sys.mask);
  const int slices = frame_slices(nodes.size, nodes.frames);
  constexpr int width = Transpose ? 1 : 2;
  auto* sums = projection.sums + (Transpose ? 2 * sys.frames : 0);
  at::Tensor scratch;
  if (slices > 1) {
    scratch = at::empty({sys.frames, slices, width}, sys.coord.options());
  }
  auto* partial = slices > 1 ? scratch.data_ptr<double>() : sums;
  weighted_charge_slices<Transpose>
      <<<dim3(nodes.frames, slices), kFrameThreads, 0, sys.stream>>>(
          nodes, projection.weight, source, partial);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (slices > 1) {
    collect_slices<width>
        <<<nodes.frames, 32, 0, sys.stream>>>(partial, slices, sums);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  sys.sum(sums, sys.frames * width);
  if (nodes.size) {
    const auto blocks = (nodes.size + kFrameThreads - 1) / kFrameThreads;
    weighted_charge_rows<Transpose><<<blocks, kFrameThreads, 0, sys.stream>>>(
        nodes, projection, source, weight_gradient);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

}  // namespace
}  // namespace deepmd::long_range
