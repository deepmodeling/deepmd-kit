// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cmath>

namespace deepmd::fp32 {

#ifdef __CUDACC__
#define DEEPMD_FP32_INLINE __host__ __device__ __forceinline__
#else
#define DEEPMD_FP32_INLINE inline
#endif

// These short scalar expressions retain the leading rounding error
// in a second FP32 word. A result is rounded once at the interface to
// dense projections or accumulated in the physical output precision.
struct Compensated {
  float value, error;
  DEEPMD_FP32_INLINE Compensated(float x, float e = 0.f) : value(x), error(e) {}
};

// Knuth's TwoSum recovers the rounding error for either ordering of
// the operands. Each subtraction must round before the next operation.
DEEPMD_FP32_INLINE Compensated two_sum(float a, float b) {
#ifdef __CUDA_ARCH__
  const float sum = __fadd_rn(a, b);
  const float part = __fsub_rn(sum, a);
  const float da = __fsub_rn(a, __fsub_rn(sum, part));
  const float db = __fsub_rn(b, part);
  return {sum, __fadd_rn(da, db)};
#else
  const float sum = a + b;
  const float part = sum - a;
  return {sum, (a - (sum - part)) + (b - part)};
#endif
}

DEEPMD_FP32_INLINE Compensated operator+(Compensated a, Compensated b) {
  const auto sum = two_sum(a.value, b.value);
#ifdef __CUDA_ARCH__
  return {sum.value, __fadd_rn(sum.error, __fadd_rn(a.error, b.error))};
#else
  return {sum.value, sum.error + (a.error + b.error)};
#endif
}
DEEPMD_FP32_INLINE Compensated operator-(Compensated a) {
  return {-a.value, -a.error};
}
DEEPMD_FP32_INLINE Compensated operator-(Compensated a, Compensated b) {
  return a + (-b);
}
DEEPMD_FP32_INLINE Compensated operator*(Compensated a, Compensated b) {
  const float p = a.value * b.value;
  const float lost = fmaf(a.value, b.value, -p);
  return {p, lost + fmaf(a.value, b.error, a.error * b.value)};
}
DEEPMD_FP32_INLINE Compensated operator/(Compensated a, Compensated b) {
  const float q = a.value / b.value;
  const float lost = fmaf(-b.value, q, a.value) + fmaf(-b.error, q, a.error);
  return {q, lost / b.value};
}

DEEPMD_FP32_INLINE float exponential(float x) { return expf(x); }

DEEPMD_FP32_INLINE Compensated exponential(Compensated x) {
  // x = n log(2) + z with |z| <= log(2)/2. The low part of log(2)
  // corrects the reduced argument. expm1f preserves the small increment
  // to the exact power of two through the final addition.
  const float n = nearbyintf(x.value * 1.4426950408889634f);
  const float z = fmaf(-n, 0.6931471805599453f, x.value);
  const float dz = fmaf(n, 1.904654299957768e-9f, x.error);
  const float delta = expm1f(z);
  return Compensated(ldexpf(1.f, static_cast<int>(n))) *
         (Compensated(1.f) + Compensated(delta, (1.f + delta) * dz));
}

#undef DEEPMD_FP32_INLINE

}  // namespace deepmd::fp32
