// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include <algorithm>
#include <type_traits>

#include "dispatch/gpu/nv/device_profile.h"
#include "math/gpu/nv/reduction.cuh"
#include "train/gpu/nv/program.cuh"

namespace deepmd::training::math {

// === Scalar math helpers ===

template <typename T>
__device__ __forceinline__ T t_rsqrt(T x);
template <>
__device__ __forceinline__ float t_rsqrt<float>(float x) {
  return rsqrtf(x);
}

template <typename T>
__device__ __forceinline__ T t_exp(T x);
template <>
__device__ __forceinline__ float t_exp<float>(float x) {
  return expf(x);
}

template <typename T>
__device__ __forceinline__ T t_tanh(T x);
template <>
__device__ __forceinline__ float t_tanh<float>(float x) {
  return tanhf(x);
}

template <typename T>
__device__ __forceinline__ T t_min(T a, T b) {
  return a < b ? a : b;
}

template <typename T>
__device__ __forceinline__ T t_sigmoid(T x) {
  return T(1) / (T(1) + t_exp(-x));
}

template <typename T>
__device__ __forceinline__ void silu_d012(T g, T& y, T& dy, T& d2y) {
  const T s = t_sigmoid(g);
  const T om = T(1) - s;
  y = g * s;
  dy = s * (T(1) + g * om);
  d2y = s * om * (T(2) + g * (T(1) - T(2) * s));
}

template <typename T>
__device__ __forceinline__ void silu_d01(T g, T& y, T& dy) {
  const T s = t_sigmoid(g);
  y = g * s;
  dy = s * (T(1) + g * (T(1) - s));
}

template <typename T>
__device__ __forceinline__ void tanh_d012(T z, T& y, T& dy, T& d2y) {
  const T th = t_tanh(z);
  const T dt = T(1) - th * th;
  y = th;
  dy = dt;
  d2y = T(-2) * th * dt;
}

template <typename T>
__device__ __forceinline__ void soft_sat_d012(
    T x, T knee, T& y, T& dy, T& d2y) {
  const T ax = fabs(x);
  if (ax > knee) {
    // Rescale by |x| to prevent r^2 overflow for large inputs.
    const T q = knee / ax;
    const T inv_q = t_rsqrt(T(1) + q * q);
    const T sgn = x >= T(0) ? T(1) : T(-1);
    const T inv = q * inv_q;
    const T inv2 = inv * inv;
    const T inv3 = inv2 * inv;
    y = sgn * knee * inv_q;
    dy = inv3;
    d2y = T(-3) * (sgn / knee) * (inv2 * inv2) * inv_q;
    return;
  }
  const T inv_k = T(1) / knee;
  const T r = x * inv_k;
  const T inv = t_rsqrt(T(1) + r * r);
  const T inv2 = inv * inv;
  const T inv3 = inv2 * inv;
  y = x * inv;
  dy = inv3;
  d2y = T(-3) * x * (inv_k * inv_k) * inv3 * inv2;
}

template <class S, bool Reverse>
__device__ S saturate(S x, float knee) {
  float y, slope, curvature;
  if constexpr (std::is_same_v<S, float>) {
    soft_sat_d012(x, knee, y, slope, curvature);
    return Reverse ? slope : y;
  } else {
    soft_sat_d012(x.v, knee, y, slope, curvature);
    return Reverse ? S{slope, x.d * curvature} : S{y, x.d * slope};
  }
}

// === C^3 cutoff envelope (p = 5) ===
// E_5(x) = u^4 * (1 + 4x + 10x^2 + 20x^3 + 35x^4), x = r / rcut, u = 1 - x.
// E_5'(x) = -280 * u^3 * x^4
// E_5''(x) = 280 * u^2 * x^3 * (7x - 4)

template <class S>
__device__ __forceinline__ S c3_envelope(S radius, float rcut, S& slope) {
  if (primal(radius) >= rcut) {
    slope = scalar<S>(0.f);
    return slope;
  }
  // Computing both distances directly avoids a cancellation in the
  // radial derivative, whose error adds coherently in the virial trace.
  const S u = (rcut - radius) / rcut;
  const S x = radius / rcut;
  slope = -280.f * u * u * u * x * x * x * x / rcut;
  // The complementary polynomial keeps the leading unit term exact at
  // short range. Raising a rounded u near one to the fourth power would
  // amplify its error in the envelope sum and the isolated-site response.
  if (primal(radius) < 0.5f * rcut) {
    const S x2 = x * x;
    const S tail = 1.f + u * (5.f + u * (15.f + 35.f * u));
    return 1.f - (x2 * x2 * x) * tail;
  }
  const S u2 = u * u;
  const S series = 1.f + x * (4.f + x * (10.f + x * (20.f + 35.f * x)));
  return (u2 * u2) * series;
}

// === Real Cartesian harmonics B_l(u) (l = 0..4), matching geometry.py ===
// Note: build_angular_basis uses squared_norm = x^2 + y^2 + z^2 (which equals
// 1 - eps^2 / r^2 rather than identically 1), so the exact Cartesian polynomial
// derivatives with respect to (x, y, z) differentiate squared_norm as well.

template <typename T, int LMAX>
__device__ __forceinline__ void eval_basis(T x, T y, T z, T* B) {
  const T x2 = x * x;
  const T y2 = y * y;
  const T z2 = z * z;
  const T r2 = x2 + y2 + z2;
  B[0] = T(1);
  if constexpr (LMAX >= 1) {
    B[1] = x;
    B[2] = y;
    B[3] = z;
  }
  if constexpr (LMAX >= 2) {
    constexpr T c_s3 = T(1.73205080756887729353);
    constexpr T c_hs3 = T(0.86602540378443864676);
    B[4] = c_s3 * x * y;
    B[5] = c_s3 * y * z;
    B[6] = T(0.5) * (T(3) * z2 - r2);
    B[7] = c_s3 * x * z;
    B[8] = c_hs3 * (x2 - y2);
  }
  if constexpr (LMAX >= 3) {
    constexpr T c_s58 = T(0.79056941504209483300);   // sqrt(5/8)
    constexpr T c_s15 = T(3.87298334620741688518);   // sqrt(15)
    constexpr T c_s38 = T(0.61237243569579452455);   // sqrt(3/8)
    constexpr T c_hs15 = T(1.93649167310370844259);  // 0.5*sqrt(15)
    const T z5_r2 = T(5) * z2 - r2;
    B[9] = c_s58 * y * (T(3) * x2 - y2);
    B[10] = c_s15 * x * y * z;
    B[11] = c_s38 * y * z5_r2;
    B[12] = T(0.5) * z * (T(5) * z2 - T(3) * r2);
    B[13] = c_s38 * x * z5_r2;
    B[14] = c_hs15 * z * (x2 - y2);
    B[15] = c_s58 * x * (x2 - T(3) * y2);
  }
  if constexpr (LMAX >= 4) {
    constexpr T c_h35 = T(2.95803989154980802344);  // 0.5*sqrt(35)
    constexpr T c_q70 = T(2.09165006633518891867);  // 0.25*sqrt(70)
    constexpr T c_h5 = T(1.11803398874989484820);   // 0.5*sqrt(5)
    constexpr T c_q10 = T(0.79056941504209483300);  // 0.25*sqrt(10)
    constexpr T c_q5 = T(0.55901699437494742410);   // 0.25*sqrt(5)
    constexpr T c_e35 = T(0.73950997288745200586);  // 0.125*sqrt(35)
    const T x2my2 = x2 - y2;
    const T z7_r2 = T(7) * z2 - r2;
    const T z7_3r2 = T(7) * z2 - T(3) * r2;
    B[16] = c_h35 * x * y * x2my2;
    B[17] = c_q70 * y * z * (T(3) * x2 - y2);
    B[18] = c_h5 * x * y * z7_r2;
    B[19] = c_q10 * y * z * z7_3r2;
    B[20] = T(0.125) * (T(35) * z2 * z2 - T(30) * z2 * r2 + T(3) * r2 * r2);
    B[21] = c_q10 * x * z * z7_3r2;
    B[22] = c_q5 * x2my2 * z7_r2;
    B[23] = c_q70 * x * z * (x2 - T(3) * y2);
    B[24] = c_e35 * (x2 * x2 - T(6) * x2 * y2 + y2 * y2);
  }
}

// Evaluate B_l(u) AND exact 1st-order directional tangent dB_l = dB_l/du . du
// (forward-mode JVP along (dx, dy, dz)).
template <typename T, int LMAX>
__device__ __forceinline__ void eval_basis_jvp(
    T x, T y, T z, T dx, T dy, T dz, T* B, T* dB) {
  const T x2 = x * x, y2 = y * y, z2 = z * z;
  const T r2 = x2 + y2 + z2;
  const T dx2 = T(2) * x * dx;
  const T dy2 = T(2) * y * dy;
  const T dz2 = T(2) * z * dz;
  const T dr2 = dx2 + dy2 + dz2;
  B[0] = T(1);
  dB[0] = T(0);
  if constexpr (LMAX >= 1) {
    B[1] = x;
    dB[1] = dx;
    B[2] = y;
    dB[2] = dy;
    B[3] = z;
    dB[3] = dz;
  }
  if constexpr (LMAX >= 2) {
    constexpr T c_s3 = T(1.73205080756887729353);
    constexpr T c_hs3 = T(0.86602540378443864676);
    B[4] = c_s3 * x * y;
    dB[4] = c_s3 * (dx * y + x * dy);
    B[5] = c_s3 * y * z;
    dB[5] = c_s3 * (dy * z + y * dz);
    B[6] = T(0.5) * (T(3) * z2 - r2);
    dB[6] = T(0.5) * (T(3) * dz2 - dr2);
    B[7] = c_s3 * x * z;
    dB[7] = c_s3 * (dx * z + x * dz);
    B[8] = c_hs3 * (x2 - y2);
    dB[8] = c_hs3 * (dx2 - dy2);
  }
  if constexpr (LMAX >= 3) {
    constexpr T c_s58 = T(0.79056941504209483300);
    constexpr T c_s15 = T(3.87298334620741688518);
    constexpr T c_s38 = T(0.61237243569579452455);
    constexpr T c_hs15 = T(1.93649167310370844259);
    const T a3 = T(3) * x2 - y2;
    const T da3 = T(3) * dx2 - dy2;
    const T b3 = x2 - T(3) * y2;
    const T db3 = dx2 - T(3) * dy2;
    const T z5_r2 = T(5) * z2 - r2;
    const T dz5_r2 = T(5) * dz2 - dr2;
    const T z5_3r2 = T(5) * z2 - T(3) * r2;
    const T dz5_3r2 = T(5) * dz2 - T(3) * dr2;
    const T x2my2 = x2 - y2;
    const T dx2my2 = dx2 - dy2;
    B[9] = c_s58 * y * a3;
    dB[9] = c_s58 * (dy * a3 + y * da3);
    B[10] = c_s15 * x * y * z;
    dB[10] = c_s15 * (dx * y * z + x * dy * z + x * y * dz);
    B[11] = c_s38 * y * z5_r2;
    dB[11] = c_s38 * (dy * z5_r2 + y * dz5_r2);
    B[12] = T(0.5) * z * z5_3r2;
    dB[12] = T(0.5) * (dz * z5_3r2 + z * dz5_3r2);
    B[13] = c_s38 * x * z5_r2;
    dB[13] = c_s38 * (dx * z5_r2 + x * dz5_r2);
    B[14] = c_hs15 * z * x2my2;
    dB[14] = c_hs15 * (dz * x2my2 + z * dx2my2);
    B[15] = c_s58 * x * b3;
    dB[15] = c_s58 * (dx * b3 + x * db3);
  }
  if constexpr (LMAX >= 4) {
    constexpr T c_h35 = T(2.95803989154980802344);
    constexpr T c_q70 = T(2.09165006633518891867);
    constexpr T c_h5 = T(1.11803398874989484820);
    constexpr T c_q10 = T(0.79056941504209483300);
    constexpr T c_q5 = T(0.55901699437494742410);
    constexpr T c_e35 = T(0.73950997288745200586);
    const T x2my2 = x2 - y2;
    const T dx2my2 = dx2 - dy2;
    const T a3 = T(3) * x2 - y2;
    const T da3 = T(3) * dx2 - dy2;
    const T b3 = x2 - T(3) * y2;
    const T db3 = dx2 - T(3) * dy2;
    const T z7_r2 = T(7) * z2 - r2;
    const T dz7_r2 = T(7) * dz2 - dr2;
    const T z7_3r2 = T(7) * z2 - T(3) * r2;
    const T dz7_3r2 = T(7) * dz2 - T(3) * dr2;
    const T xy = x * y;
    const T dxy = dx * y + x * dy;
    const T yz = y * z;
    const T dyz = dy * z + y * dz;
    const T xz = x * z;
    const T dxz = dx * z + x * dz;
    B[16] = c_h35 * xy * x2my2;
    dB[16] = c_h35 * (dxy * x2my2 + xy * dx2my2);
    B[17] = c_q70 * yz * a3;
    dB[17] = c_q70 * (dyz * a3 + yz * da3);
    B[18] = c_h5 * xy * z7_r2;
    dB[18] = c_h5 * (dxy * z7_r2 + xy * dz7_r2);
    B[19] = c_q10 * yz * z7_3r2;
    dB[19] = c_q10 * (dyz * z7_3r2 + yz * dz7_3r2);
    B[20] = T(0.125) * (T(35) * z2 * z2 - T(30) * z2 * r2 + T(3) * r2 * r2);
    dB[20] = T(0.125) * (T(70) * z2 * dz2 - T(30) * (dz2 * r2 + z2 * dr2) +
                         T(6) * r2 * dr2);
    B[21] = c_q10 * xz * z7_3r2;
    dB[21] = c_q10 * (dxz * z7_3r2 + xz * dz7_3r2);
    B[22] = c_q5 * x2my2 * z7_r2;
    dB[22] = c_q5 * (dx2my2 * z7_r2 + x2my2 * dz7_r2);
    B[23] = c_q70 * xz * b3;
    dB[23] = c_q70 * (dxz * b3 + xz * db3);
    B[24] = c_e35 * (x2 * x2 - T(6) * x2 * y2 + y2 * y2);
    dB[24] = c_e35 *
             (T(2) * x2 * dx2 - T(6) * (dx2 * y2 + x2 * dy2) + T(2) * y2 * dy2);
  }
}

// Exact 1st-order VJP: accumulate g_u += sum_{m=1}^{(LMAX+1)^2-1} gB[m] *
// dB[m]/du. Uses exact Cartesian polynomial derivatives (differentiating r2 =
// x^2+y^2+z^2).
template <typename T, int LMAX>
__device__ __forceinline__ void basis_vjp(
    T x, T y, T z, const T* gB, T& gx, T& gy, T& gz) {
  const T x2 = x * x, y2 = y * y, z2 = z * z;
  const T r2 = x2 + y2 + z2;
  T vx = T(0), vy = T(0), vz = T(0);
  T gr2 = T(0);  // accumulate d/d(r2), then add 2*gr2*(x,y,z) at the end

  if constexpr (LMAX >= 1) {
    vx += gB[1];
    vy += gB[2];
    vz += gB[3];
  }
  if constexpr (LMAX >= 2) {
    constexpr T c_s3 = T(1.73205080756887729353);
    constexpr T c_hs3 = T(0.86602540378443864676);
    vx += c_s3 * (gB[4] * y + gB[7] * z) + T(2) * c_hs3 * gB[8] * x;
    vy += c_s3 * (gB[4] * x + gB[5] * z) - T(2) * c_hs3 * gB[8] * y;
    vz += c_s3 * (gB[5] * y + gB[7] * x) + T(3) * gB[6] * z;
    gr2 += T(-0.5) * gB[6];
  }
  if constexpr (LMAX >= 3) {
    constexpr T c_s58 = T(0.79056941504209483300);
    constexpr T c_s15 = T(3.87298334620741688518);
    constexpr T c_s38 = T(0.61237243569579452455);
    constexpr T c_hs15 = T(1.93649167310370844259);
    const T z5_r2 = T(5) * z2 - r2;
    const T z5_3r2 = T(5) * z2 - T(3) * r2;
    // B[9] = c_s58 * (3 x^2 y - y^3)
    vx += c_s58 * gB[9] * (T(6) * x * y);
    vy += c_s58 * gB[9] * (T(3) * x2 - T(3) * y2);
    // B[10] = c_s15 * x y z
    vx += c_s15 * gB[10] * y * z;
    vy += c_s15 * gB[10] * x * z;
    vz += c_s15 * gB[10] * x * y;
    // B[11] = c_s38 * y * (5 z^2 - r2)
    vy += c_s38 * gB[11] * z5_r2;
    vz += c_s38 * gB[11] * (T(10) * y * z);
    gr2 += -c_s38 * gB[11] * y;
    // B[12] = 0.5 * z * (5 z^2 - 3 r2)
    vz += T(0.5) * gB[12] * (z5_3r2 + T(10) * z2);
    gr2 += T(-1.5) * gB[12] * z;
    // B[13] = c_s38 * x * (5 z^2 - r2)
    vx += c_s38 * gB[13] * z5_r2;
    vz += c_s38 * gB[13] * (T(10) * x * z);
    gr2 += -c_s38 * gB[13] * x;
    // B[14] = c_hs15 * z * (x^2 - y^2)
    vx += c_hs15 * gB[14] * (T(2) * x * z);
    vy += c_hs15 * gB[14] * (T(-2) * y * z);
    vz += c_hs15 * gB[14] * (x2 - y2);
    // B[15] = c_s58 * (x^3 - 3 x y^2)
    vx += c_s58 * gB[15] * (T(3) * x2 - T(3) * y2);
    vy += c_s58 * gB[15] * (T(-6) * x * y);
  }
  if constexpr (LMAX >= 4) {
    constexpr T c_h35 = T(2.95803989154980802344);
    constexpr T c_q70 = T(2.09165006633518891867);
    constexpr T c_h5 = T(1.11803398874989484820);
    constexpr T c_q10 = T(0.79056941504209483300);
    constexpr T c_q5 = T(0.55901699437494742410);
    constexpr T c_e35 = T(0.73950997288745200586);
    const T x2my2 = x2 - y2;
    const T z7_r2 = T(7) * z2 - r2;
    const T z7_3r2 = T(7) * z2 - T(3) * r2;
    // B[16] = c_h35 * (x^3 y - x y^3)
    vx += c_h35 * gB[16] * y * (T(3) * x2 - y2);
    vy += c_h35 * gB[16] * x * (x2 - T(3) * y2);
    // B[17] = c_q70 * z * (3 x^2 y - y^3)
    vx += c_q70 * gB[17] * (T(6) * x * y * z);
    vy += c_q70 * gB[17] * z * (T(3) * x2 - T(3) * y2);
    vz += c_q70 * gB[17] * y * (T(3) * x2 - y2);
    // B[18] = c_h5 * x y * (7 z^2 - r2)
    vx += c_h5 * gB[18] * y * z7_r2;
    vy += c_h5 * gB[18] * x * z7_r2;
    vz += c_h5 * gB[18] * (T(14) * x * y * z);
    gr2 += -c_h5 * gB[18] * x * y;
    // B[19] = c_q10 * y z * (7 z^2 - 3 r2)
    vy += c_q10 * gB[19] * z * z7_3r2;
    vz += c_q10 * gB[19] * y * (z7_3r2 + T(14) * z2);
    gr2 += T(-3) * c_q10 * gB[19] * y * z;
    // B[20] = 0.125 * (35 z^4 - 30 z^2 r2 + 3 r2^2)
    vz += T(0.125) * gB[20] * (T(140) * z2 * z - T(60) * z * r2);
    gr2 += T(0.125) * gB[20] * (T(-30) * z2 + T(6) * r2);
    // B[21] = c_q10 * x z * (7 z^2 - 3 r2)
    vx += c_q10 * gB[21] * z * z7_3r2;
    vz += c_q10 * gB[21] * x * (z7_3r2 + T(14) * z2);
    gr2 += T(-3) * c_q10 * gB[21] * x * z;
    // B[22] = c_q5 * (x^2 - y^2) * (7 z^2 - r2)
    vx += c_q5 * gB[22] * (T(2) * x * z7_r2);
    vy += c_q5 * gB[22] * (T(-2) * y * z7_r2);
    vz += c_q5 * gB[22] * (T(14) * z * x2my2);
    gr2 += -c_q5 * gB[22] * x2my2;
    // B[23] = c_q70 * z * (x^3 - 3 x y^2)
    vx += c_q70 * gB[23] * z * (T(3) * x2 - T(3) * y2);
    vy += c_q70 * gB[23] * (T(-6) * x * y * z);
    vz += c_q70 * gB[23] * x * (x2 - T(3) * y2);
    // B[24] = c_e35 * (x^4 - 6 x^2 y^2 + y^4)
    vx += c_e35 * gB[24] * (T(4) * x * (x2 - T(3) * y2));
    vy += c_e35 * gB[24] * (T(4) * y * (y2 - T(3) * x2));
  }

  gx = vx + T(2) * gr2 * x;
  gy = vy + T(2) * gr2 * y;
  gz = vz + T(2) * gr2 * z;
}

// === Packed float4 vector SwiGLU & persistent CTA grid helpers ===

__device__ __forceinline__ float4 mul4(float4 a, float4 b) {
  return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
}

__device__ __forceinline__ float4 fma4(float4 a, float4 b, float4 c, float4 d) {
  return make_float4(a.x * b.x + c.x * d.x, a.y * b.y + c.y * d.y,
                     a.z * b.z + c.z * d.z, a.w * b.w + c.w * d.w);
}

// Evaluate SwiGLU primal h = SiLU(g) * v and 1st-order reverse multipliers
// (dgm = SiLU'(g) * v, dvm = SiLU(g)) across 4 packed entries.
__device__ __forceinline__ float4 swiglu_d01_f4(float4 g,
                                                float4 v,
                                                float4& dgm,
                                                float4& dvm) {
  float4 h;
  float s, ds;
  silu_d01(g.x, s, ds);
  h.x = s * v.x;
  dgm.x = ds * v.x;
  dvm.x = s;
  silu_d01(g.y, s, ds);
  h.y = s * v.y;
  dgm.y = ds * v.y;
  dvm.y = s;
  silu_d01(g.z, s, ds);
  h.z = s * v.z;
  dgm.z = ds * v.z;
  dvm.z = s;
  silu_d01(g.w, s, ds);
  h.w = s * v.w;
  dgm.w = ds * v.w;
  dvm.w = s;
  return h;
}

// Evaluate dual SwiGLU (h, dh) and overwrite (g, v, dg, dv) in-place with the
// four exact 2nd-order reverse multipliers (m_gh, m_vh, m_gt, m_vt) across
// 4 packed entries.
__device__ __forceinline__ void swiglu_d012_cache_f4(float4& g,
                                                     float4& v,
                                                     float4& dg,
                                                     float4& dv,
                                                     float4& h_out,
                                                     float4& dh_out) {
  auto one = [](float& gx, float& vx, float& dgx, float& dvx, float& hx,
                float& dhx) __attribute__((always_inline)) {
    float s, ds, d2s;
    silu_d012(gx, s, ds, d2s);
    const float vv = vx;
    const float dgg = dgx;
    const float dvv = dvx;
    hx = s * vv;
    dhx = ds * dgg * vv + s * dvv;
    gx = ds * vv;
    vx = s;
    dgx = d2s * dgg * vv + ds * dvv;
    dvx = ds * dgg;
  };
  one(g.x, v.x, dg.x, dv.x, h_out.x, dh_out.x);
  one(g.y, v.y, dg.y, dv.y, h_out.y, dh_out.y);
  one(g.z, v.z, dg.z, dv.z, h_out.z, dh_out.z);
  one(g.w, v.w, dg.w, dv.w, h_out.w, dh_out.w);
}

// Compute persistent CTA count per branch for a `dim3(grid_x, n_branches)`
// launch. Floor division guarantees `grid_x * n_branches <= sm_count * active
// * waves_cap`, preventing stray CTAs from spilling into an extra wave.
inline int persistent_grid_per_branch(int active_blocks,
                                      int64_t work_tiles,
                                      int n_branches = 1,
                                      int waves_cap = 1) {
  if (work_tiles <= 0) {
    return 0;
  }
  const DeviceCaps& caps = current_device_caps();
  const int active = std::max(active_blocks, 1);
  const int64_t total_slots =
      static_cast<int64_t>(caps.sm_count) * active * std::max(waves_cap, 1);
  const int64_t per_br =
      std::max<int64_t>(total_slots / std::max(n_branches, 1), 1);
  return static_cast<int>(std::min<int64_t>(work_tiles, per_br));
}

}  // namespace deepmd::training::math
