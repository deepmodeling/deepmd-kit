// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cuda_runtime.h>

namespace deepmd {

__device__ __forceinline__ float septic_step_val(float t) {
  if (t <= 0.0f) {
    return 0.0f;
  }
  if (t >= 1.0f) {
    return 1.0f;
  }
  const float t2 = t * t;
  return (t2 * t2) * (35.0f + t * (-84.0f + t * (70.0f - 20.0f * t)));
}

__device__ __forceinline__ float septic_step_deriv(float t) {
  if (t <= 0.0f || t >= 1.0f) {
    return 0.0f;
  }
  const float u = 1.0f - t;
  const float tu = t * u;
  return 140.0f * tu * tu * tu;
}

/// Resolve the frame of a node in the rank-local graph. Padding beyond the
/// final frame uses its condition but contributes no energy.
__device__ __forceinline__ long resolve_node_frame(
    long abs_node, long frame_count, const long* __restrict__ frame_row_ptr) {
  if (frame_row_ptr == nullptr) {
    return 0;
  }
  long lo = 0;
  long hi = frame_count;
  while (lo + 1 < hi) {
    const long mid = (lo + hi) >> 1;
    if (frame_row_ptr[mid] <= abs_node) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return lo;
}

/// Normalize whole-frame charge and excess multiplicity by the global
/// number of model atoms. Ownership and graph storage remain rank-local.
__device__ __forceinline__ float intensity_denominator(
    long frame,
    long system_node_count,
    const long* __restrict__ frame_row_ptr,
    const long* __restrict__ frame_n_local,
    const long* __restrict__ frame_n_global) {
  long count = frame_n_global ? frame_n_global[frame] : 0;
  if (count <= 0 && frame_n_local) {
    count = frame_n_local[frame];
  }
  if (count <= 0) {
    count = frame_row_ptr ? frame_row_ptr[frame + 1] - frame_row_ptr[frame]
                          : system_node_count;
  }
  return fmaxf(static_cast<float>(count), 1.0f);
}

}  // namespace deepmd
