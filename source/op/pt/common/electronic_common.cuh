// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cuda_runtime.h>

#include "graph/canonical_frame.cuh"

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

/// Check whether absolute node ``abs_node`` belongs to a non-neutral or
/// non-singlet frame (Q != 0 or M > 1) using device-only reads.
__device__ __forceinline__ bool node_has_charge_spin_state(
    long abs_node,
    long frame_count,
    long system_node_count,
    int charge_spin_rows,
    const long* __restrict__ frame_row_ptr,
    const float* __restrict__ charge_spin) {
  if (charge_spin == nullptr) {
    return false;
  }
  const long frame_idx =
      resolve_node_frame(abs_node, frame_count, frame_row_ptr);
  const long cs_row = charge_spin_rows > 1 ? frame_idx : 0;
  const float q_tot = __ldg(charge_spin + cs_row * 2 + 0);
  const float s_tot = fmaxf(__ldg(charge_spin + cs_row * 2 + 1) - 1.0f, 0.0f);
  return (fabsf(q_tot) > 0.0f) || (s_tot > 0.0f);
}

// Both models use the same intensive frame quantities. A neutral singlet
// suppresses modulation only. The embedding and the isolated-site reference
// remain model-specific and can depend on a non-singlet elemental reference.
struct ElectronicState {
  float charge, excess, count;
  __device__ bool active() const { return charge != 0.f || excess != 0.f; }
};

__device__ __forceinline__ ElectronicState electronic_state(long frame,
                                                            long nodes,
                                                            const long* offsets,
                                                            const long* local,
                                                            const long* global,
                                                            float charge,
                                                            float excess) {
  const float count =
      intensity_denominator(frame, nodes, offsets, local, global);
  return {charge / count, excess / count, count};
}

}  // namespace deepmd
