// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
#include "graph_compress.cuh"

namespace deepmd_dpa4c {

// Degree one and degree two share the first three terms. A compact group
// interleaves them, while a full warp knows the degree at compile time.
template <int Width>
__device__ __forceinline__ float gram_entry(const float* row,
                                            int i,
                                            int j,
                                            bool tensor) {
  float value = 0.f;
#pragma unroll
  for (int d = 0; d < 3; ++d) {
    value = fmaf(row[Width * d + i], row[Width * d + j], value);
  }
  if (tensor) {
#pragma unroll
    for (int d = 3; d < 5; ++d) {
      value = fmaf(row[Width * d + i], row[Width * d + j], value);
    }
  }
  return (i == j ? 1.f : kSqrtTwo) * value;
}

// Folding moves the gain after the contraction. The unscaled result can
// overflow or lose significant bits before a representable scaled result.
template <int Width>
__device__ __forceinline__ float folded_gram(
    const float* row, int i, int j, bool tensor, float gain) {
  const float raw = gram_entry<Width>(row, i, j, tensor);
  if (isfinite(raw) && fabsf(raw) >= 0x1p-126f) {
    return raw * gain;
  }
  if (raw == 0.f) {
    bool zero = true;
    for (int d = 0; d < (tensor ? 5 : 3); ++d) {
      zero &= row[Width * d + i] == 0.f || row[Width * d + j] == 0.f;
    }
    if (zero) {
      return raw * gain;
    }
  }
  double value = 0.;
  for (int d = 0; d < (tensor ? 5 : 3); ++d) {
    value += static_cast<double>(row[Width * d + i]) * row[Width * d + j];
  }
  return static_cast<float>(value * (i == j ? 1.f : kSqrtTwo) * gain);
}

// Pull back the four symmetric cubic traces in checkpoint order.
template <class P, class Gradient>
__device__ __forceinline__ void bis222_pullback(int lane,
                                                const Matrix3& left,
                                                const Matrix3& right,
                                                Gradient grad,
                                                float (&packed)[5]) {
  const float ga = kBis222Scale * grad(P::OutputBis222);
  const float gab = kBis222Scale * kSqrtThree * grad(P::OutputBis222 + 1);
  const float gba = kBis222Scale * kSqrtThree * grad(P::OutputBis222 + 2);
  const float gb = kBis222Scale * grad(P::OutputBis222 + 3);
  const auto& a = left.value;
  const auto& b = right.value;
  Matrix3 m;
#pragma unroll
  for (int r = 0; r < 3; ++r) {
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      float aa = 0.f, ab = 0.f, ba = 0.f, bb = 0.f;
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        aa = fmaf(a[r][k], a[k][c], aa);
        ab = fmaf(a[r][k], b[k][c], ab);
        ba = fmaf(b[r][k], a[k][c], ba);
        bb = fmaf(b[r][k], b[k][c], bb);
      }
      m.value[r][c] = lane ? gab * aa + gba * (ab + ba) + 3.f * gb * bb
                           : 3.f * ga * aa + gab * (ab + ba) + gba * bb;
    }
  }
  matrix_gradient_to_packed(m, packed);
}

__device__ __forceinline__ void add_probe_outer(float (&gradient)[5],
                                                float scale,
                                                const float* left,
                                                const float* right) {
  Matrix3 matrix;
#pragma unroll
  for (int r = 0; r < 3; ++r) {
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      matrix.value[r][c] = scale * left[r] * right[c];
    }
  }
  float packed[5];
  matrix_gradient_to_packed(matrix, packed);
#pragma unroll
  for (int k = 0; k < 5; ++k) {
    gradient[k] += packed[k];
  }
}

}  // namespace deepmd_dpa4c
