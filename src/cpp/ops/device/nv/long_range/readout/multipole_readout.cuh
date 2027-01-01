// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/ops/empty.h>
#include <c10/cuda/CUDAException.h>

#include "device/nv/long_range/multipole.cuh"
#include "device/nv/long_range/weighted_charge.cuh"

namespace deepmd::long_range {
namespace {

// Only the charge component of a multipole row is overwritten.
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
  const int f = nodes.frame(i);
  const WeightedCharge<double> constraint(
      projection.sums[2 * f], projection.target[f], projection.sums[2 * f + 1]);
  if constexpr (Transpose) {
    weight_gradient[i] =
        constraint.pullback(q, projection.sums[2LL * nodes.frames + f]);
  } else {
    q = constraint.project(q, projection.weight[i]);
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
