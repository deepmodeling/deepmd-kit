// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cuda_runtime.h>

namespace deepmd::training::math {

// Normalization follows dpmodel/math/cartesian_harmonics.py for degrees 0–4.
template <class T>
struct HarmonicNormalization {
  static constexpr T s3 = T(1.73205080756887729353);
  static constexpr T hs3 = T(0.86602540378443864676);
  static constexpr T s58 = T(0.79056941504209483300);
  static constexpr T s15 = T(3.87298334620741688518);
  static constexpr T s38 = T(0.61237243569579452455);
  static constexpr T hs15 = T(1.93649167310370844259);
  static constexpr T h35 = T(2.95803989154980802344);
  static constexpr T q70 = T(2.09165006633518891867);
  static constexpr T h5 = T(1.11803398874989484820);
  static constexpr T q10 = T(0.79056941504209483300);
  static constexpr T q5 = T(0.55901699437494742410);
  static constexpr T e35 = T(0.73950997288745200586);
};

// Regularized directions have squared norm 1 - eps² / r². Both derivatives
// differentiate x² + y² + z² in the homogeneous Cartesian polynomials.
template <typename T, int LMAX>
__device__ __forceinline__ void eval_basis(T x, T y, T z, T* B) {
  using Norm = HarmonicNormalization<T>;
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
    B[4] = Norm::s3 * x * y;
    B[5] = Norm::s3 * y * z;
    B[6] = T(0.5) * (T(3) * z2 - r2);
    B[7] = Norm::s3 * x * z;
    B[8] = Norm::hs3 * (x2 - y2);
  }
  if constexpr (LMAX >= 3) {
    const T z5_r2 = T(5) * z2 - r2;
    B[9] = Norm::s58 * y * (T(3) * x2 - y2);
    B[10] = Norm::s15 * x * y * z;
    B[11] = Norm::s38 * y * z5_r2;
    B[12] = T(0.5) * z * (T(5) * z2 - T(3) * r2);
    B[13] = Norm::s38 * x * z5_r2;
    B[14] = Norm::hs15 * z * (x2 - y2);
    B[15] = Norm::s58 * x * (x2 - T(3) * y2);
  }
  if constexpr (LMAX >= 4) {
    const T x2my2 = x2 - y2;
    const T z7_r2 = T(7) * z2 - r2;
    const T z7_3r2 = T(7) * z2 - T(3) * r2;
    B[16] = Norm::h35 * x * y * x2my2;
    B[17] = Norm::q70 * y * z * (T(3) * x2 - y2);
    B[18] = Norm::h5 * x * y * z7_r2;
    B[19] = Norm::q10 * y * z * z7_3r2;
    B[20] = T(0.125) * (T(35) * z2 * z2 - T(30) * z2 * r2 + T(3) * r2 * r2);
    B[21] = Norm::q10 * x * z * z7_3r2;
    B[22] = Norm::q5 * x2my2 * z7_r2;
    B[23] = Norm::q70 * x * z * (x2 - T(3) * y2);
    B[24] = Norm::e35 * (x2 * x2 - T(6) * x2 * y2 + y2 * y2);
  }
}

// Evaluate the basis and its directional derivative along (dx, dy, dz).
template <typename T, int LMAX>
__device__ __forceinline__ void eval_basis_jvp(
    T x, T y, T z, T dx, T dy, T dz, T* B, T* dB) {
  using Norm = HarmonicNormalization<T>;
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
    B[4] = Norm::s3 * x * y;
    dB[4] = Norm::s3 * (dx * y + x * dy);
    B[5] = Norm::s3 * y * z;
    dB[5] = Norm::s3 * (dy * z + y * dz);
    B[6] = T(0.5) * (T(3) * z2 - r2);
    dB[6] = T(0.5) * (T(3) * dz2 - dr2);
    B[7] = Norm::s3 * x * z;
    dB[7] = Norm::s3 * (dx * z + x * dz);
    B[8] = Norm::hs3 * (x2 - y2);
    dB[8] = Norm::hs3 * (dx2 - dy2);
  }
  if constexpr (LMAX >= 3) {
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
    B[9] = Norm::s58 * y * a3;
    dB[9] = Norm::s58 * (dy * a3 + y * da3);
    B[10] = Norm::s15 * x * y * z;
    dB[10] = Norm::s15 * (dx * y * z + x * dy * z + x * y * dz);
    B[11] = Norm::s38 * y * z5_r2;
    dB[11] = Norm::s38 * (dy * z5_r2 + y * dz5_r2);
    B[12] = T(0.5) * z * z5_3r2;
    dB[12] = T(0.5) * (dz * z5_3r2 + z * dz5_3r2);
    B[13] = Norm::s38 * x * z5_r2;
    dB[13] = Norm::s38 * (dx * z5_r2 + x * dz5_r2);
    B[14] = Norm::hs15 * z * x2my2;
    dB[14] = Norm::hs15 * (dz * x2my2 + z * dx2my2);
    B[15] = Norm::s58 * x * b3;
    dB[15] = Norm::s58 * (dx * b3 + x * db3);
  }
  if constexpr (LMAX >= 4) {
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
    B[16] = Norm::h35 * xy * x2my2;
    dB[16] = Norm::h35 * (dxy * x2my2 + xy * dx2my2);
    B[17] = Norm::q70 * yz * a3;
    dB[17] = Norm::q70 * (dyz * a3 + yz * da3);
    B[18] = Norm::h5 * xy * z7_r2;
    dB[18] = Norm::h5 * (dxy * z7_r2 + xy * dz7_r2);
    B[19] = Norm::q10 * yz * z7_3r2;
    dB[19] = Norm::q10 * (dyz * z7_3r2 + yz * dz7_3r2);
    B[20] = T(0.125) * (T(35) * z2 * z2 - T(30) * z2 * r2 + T(3) * r2 * r2);
    dB[20] = T(0.125) * (T(70) * z2 * dz2 - T(30) * (dz2 * r2 + z2 * dr2) +
                         T(6) * r2 * dr2);
    B[21] = Norm::q10 * xz * z7_3r2;
    dB[21] = Norm::q10 * (dxz * z7_3r2 + xz * dz7_3r2);
    B[22] = Norm::q5 * x2my2 * z7_r2;
    dB[22] = Norm::q5 * (dx2my2 * z7_r2 + x2my2 * dz7_r2);
    B[23] = Norm::q70 * xz * b3;
    dB[23] = Norm::q70 * (dxz * b3 + xz * db3);
    B[24] = Norm::e35 * (x2 * x2 - T(6) * x2 * y2 + y2 * y2);
    dB[24] = Norm::e35 *
             (T(2) * x2 * dx2 - T(6) * (dx2 * y2 + x2 * dy2) + T(2) * y2 * dy2);
  }
}

// Exact 1st-order VJP: accumulate g_u += sum_{m=1}^{(LMAX+1)^2-1} gB[m] *
// dB[m]/du. Uses exact Cartesian polynomial derivatives (differentiating r2 =
// x^2+y^2+z^2).
template <typename T, int LMAX>
__device__ __forceinline__ void basis_vjp(
    T x, T y, T z, const T* gB, T& gx, T& gy, T& gz) {
  using Norm = HarmonicNormalization<T>;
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
    vx += Norm::s3 * (gB[4] * y + gB[7] * z) + T(2) * Norm::hs3 * gB[8] * x;
    vy += Norm::s3 * (gB[4] * x + gB[5] * z) - T(2) * Norm::hs3 * gB[8] * y;
    vz += Norm::s3 * (gB[5] * y + gB[7] * x) + T(3) * gB[6] * z;
    gr2 += T(-0.5) * gB[6];
  }
  if constexpr (LMAX >= 3) {
    const T z5_r2 = T(5) * z2 - r2;
    const T z5_3r2 = T(5) * z2 - T(3) * r2;
    // B[9] = Norm::s58 * (3 x^2 y - y^3)
    vx += Norm::s58 * gB[9] * (T(6) * x * y);
    vy += Norm::s58 * gB[9] * (T(3) * x2 - T(3) * y2);
    // B[10] = Norm::s15 * x y z
    vx += Norm::s15 * gB[10] * y * z;
    vy += Norm::s15 * gB[10] * x * z;
    vz += Norm::s15 * gB[10] * x * y;
    // B[11] = Norm::s38 * y * (5 z^2 - r2)
    vy += Norm::s38 * gB[11] * z5_r2;
    vz += Norm::s38 * gB[11] * (T(10) * y * z);
    gr2 += -Norm::s38 * gB[11] * y;
    // B[12] = 0.5 * z * (5 z^2 - 3 r2)
    vz += T(0.5) * gB[12] * (z5_3r2 + T(10) * z2);
    gr2 += T(-1.5) * gB[12] * z;
    // B[13] = Norm::s38 * x * (5 z^2 - r2)
    vx += Norm::s38 * gB[13] * z5_r2;
    vz += Norm::s38 * gB[13] * (T(10) * x * z);
    gr2 += -Norm::s38 * gB[13] * x;
    // B[14] = Norm::hs15 * z * (x^2 - y^2)
    vx += Norm::hs15 * gB[14] * (T(2) * x * z);
    vy += Norm::hs15 * gB[14] * (T(-2) * y * z);
    vz += Norm::hs15 * gB[14] * (x2 - y2);
    // B[15] = Norm::s58 * (x^3 - 3 x y^2)
    vx += Norm::s58 * gB[15] * (T(3) * x2 - T(3) * y2);
    vy += Norm::s58 * gB[15] * (T(-6) * x * y);
  }
  if constexpr (LMAX >= 4) {
    const T x2my2 = x2 - y2;
    const T z7_r2 = T(7) * z2 - r2;
    const T z7_3r2 = T(7) * z2 - T(3) * r2;
    // B[16] = Norm::h35 * (x^3 y - x y^3)
    vx += Norm::h35 * gB[16] * y * (T(3) * x2 - y2);
    vy += Norm::h35 * gB[16] * x * (x2 - T(3) * y2);
    // B[17] = Norm::q70 * z * (3 x^2 y - y^3)
    vx += Norm::q70 * gB[17] * (T(6) * x * y * z);
    vy += Norm::q70 * gB[17] * z * (T(3) * x2 - T(3) * y2);
    vz += Norm::q70 * gB[17] * y * (T(3) * x2 - y2);
    // B[18] = Norm::h5 * x y * (7 z^2 - r2)
    vx += Norm::h5 * gB[18] * y * z7_r2;
    vy += Norm::h5 * gB[18] * x * z7_r2;
    vz += Norm::h5 * gB[18] * (T(14) * x * y * z);
    gr2 += -Norm::h5 * gB[18] * x * y;
    // B[19] = Norm::q10 * y z * (7 z^2 - 3 r2)
    vy += Norm::q10 * gB[19] * z * z7_3r2;
    vz += Norm::q10 * gB[19] * y * (z7_3r2 + T(14) * z2);
    gr2 += T(-3) * Norm::q10 * gB[19] * y * z;
    // B[20] = 0.125 * (35 z^4 - 30 z^2 r2 + 3 r2^2)
    vz += T(0.125) * gB[20] * (T(140) * z2 * z - T(60) * z * r2);
    gr2 += T(0.125) * gB[20] * (T(-30) * z2 + T(6) * r2);
    // B[21] = Norm::q10 * x z * (7 z^2 - 3 r2)
    vx += Norm::q10 * gB[21] * z * z7_3r2;
    vz += Norm::q10 * gB[21] * x * (z7_3r2 + T(14) * z2);
    gr2 += T(-3) * Norm::q10 * gB[21] * x * z;
    // B[22] = Norm::q5 * (x^2 - y^2) * (7 z^2 - r2)
    vx += Norm::q5 * gB[22] * (T(2) * x * z7_r2);
    vy += Norm::q5 * gB[22] * (T(-2) * y * z7_r2);
    vz += Norm::q5 * gB[22] * (T(14) * z * x2my2);
    gr2 += -Norm::q5 * gB[22] * x2my2;
    // B[23] = Norm::q70 * z * (x^3 - 3 x y^2)
    vx += Norm::q70 * gB[23] * z * (T(3) * x2 - T(3) * y2);
    vy += Norm::q70 * gB[23] * (T(-6) * x * y * z);
    vz += Norm::q70 * gB[23] * x * (x2 - T(3) * y2);
    // B[24] = Norm::e35 * (x^4 - 6 x^2 y^2 + y^4)
    vx += Norm::e35 * gB[24] * (T(4) * x * (x2 - T(3) * y2));
    vy += Norm::e35 * gB[24] * (T(4) * y * (y2 - T(3) * x2));
  }

  gx = vx + T(2) * gr2 * x;
  gy = vy + T(2) * gr2 * y;
  gz = vz + T(2) * gr2 * z;
}

}  // namespace deepmd::training::math
