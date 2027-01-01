// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "device/nv/math/reduction.cuh"
#include "readout.h"

namespace deepmd::long_range {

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

}  // namespace deepmd::long_range
