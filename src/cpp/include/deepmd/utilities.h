// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cmath>
#include <iostream>
#include <string>
#include <vector>

namespace deepmd {

/// Store prefix offsets starting at zero, including the final total.
void cum_sum(std::vector<int>& sec, const std::vector<int>& n_sel);

template <typename TYPE>
inline TYPE dot1(const TYPE* r0, const TYPE* r1) {
  return r0[0] * r1[0];
}

template <typename TYPE>
inline TYPE dot2(const TYPE* r0, const TYPE* r1) {
  return r0[0] * r1[0] + r0[1] * r1[1];
}

template <typename TYPE>
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
    inline TYPE dot3(const TYPE* r0, const TYPE* r1) {
  return r0[0] * r1[0] + r0[1] * r1[1] + r0[2] * r1[2];
}

template <typename TYPE>
inline TYPE dot4(const TYPE* r0, const TYPE* r1) {
  return r0[0] * r1[0] + r0[1] * r1[1] + r0[2] * r1[2] + r0[3] * r1[3];
}

// Multiply a row-major matrix or its transpose. The vectors may alias.
template <typename TYPE>
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
    inline void dotmv3(TYPE* vec_o, const TYPE* tensor, const TYPE* vec_i) {
  const TYPE v[] = {vec_i[0], vec_i[1], vec_i[2]};
  vec_o[0] = dot3(tensor + 0, v);
  vec_o[1] = dot3(tensor + 3, v);
  vec_o[2] = dot3(tensor + 6, v);
}

template <typename TYPE>
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
    inline void dotmtv3(TYPE* vec_o, const TYPE* tensor, const TYPE* vec_i) {
  const TYPE v[] = {vec_i[0], vec_i[1], vec_i[2]};
  for (int d = 0; d < 3; ++d) {
    vec_o[d] = tensor[d] * v[0] + tensor[d + 3] * v[1] + tensor[d + 6] * v[2];
  }
}

template <typename TYPE>
inline void cprod(const TYPE* r0, const TYPE* r1, TYPE* r2) {
  r2[0] = r0[1] * r1[2] - r0[2] * r1[1];
  r2[1] = r0[2] * r1[0] - r0[0] * r1[2];
  r2[2] = r0[0] * r1[1] - r0[1] * r1[0];
}

template <typename TYPE>
inline TYPE invsqrt(const TYPE x);

template <>
inline double invsqrt<double>(const double x) {
  return 1. / sqrt(x);
}

template <>
inline float invsqrt<float>(const float x) {
  return 1.f / sqrtf(x);
}

}  // namespace deepmd
