// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include <algorithm>
#include <type_traits>

#include "dispatch/gpu/nv/device_profile.h"
#include "math/gpu/nv/reduction.cuh"
#include "math/gpu/nv/training_scalar.cuh"

namespace deepmd::training::math {

template <typename T>
__device__ __forceinline__ T t_min(T a, T b) {
  return a < b ? a : b;
}

template <typename T>
__device__ __forceinline__ void silu_d012(T g, T& y, T& dy, T& d2y) {
  const T s = sigmoid_s(g);
  const T om = T(1) - s;
  y = g * s;
  dy = s * (T(1) + g * om);
  d2y = s * om * (T(2) + g * (T(1) - T(2) * s));
}

template <typename T>
__device__ __forceinline__ void silu_d01(T g, T& y, T& dy) {
  const T s = sigmoid_s(g);
  y = g * s;
  dy = s * (T(1) + g * (T(1) - s));
}

template <typename T>
__device__ __forceinline__ void tanh_d012(T z, T& y, T& dy, T& d2y) {
  const T th = tanh_s(z);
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
    const T inv_q = rsqrt_s(T(1) + q * q);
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
  const T inv = rsqrt_s(T(1) + r * r);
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

// === Packed float4 vector SwiGLU & persistent CTA grid helpers ===

__device__ __forceinline__ void accumulate_scaled(float4& target,
                                                  float4 value,
                                                  float scale) {
  target.x += value.x * scale;
  target.y += value.y * scale;
  target.z += value.z * scale;
  target.w += value.w * scale;
}

__device__ __forceinline__ float4 mul4(float4 a, float4 b) {
  return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
}

__device__ __forceinline__ float4 sum_products4(float4 a,
                                                float4 b,
                                                float4 c,
                                                float4 d) {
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

// Each branch receives at least one block for nonempty work. The launch
// stays within the wave budget when it can accommodate every branch.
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
