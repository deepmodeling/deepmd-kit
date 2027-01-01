// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cuda_runtime.h>

#include "graph/contact_clamp.h"

namespace deepmd {

/// Return the normalized position of radius in [inner * edge, edge],
/// clipped to [0, 1].
__device__ __forceinline__ float clamp_parameter(float radius,
                                                 float edge,
                                                 float inner) {
  return fminf(
      fmaxf(__fdividef(radius - inner * edge, (1.0f - inner) * edge), 0.0f),
      1.0f);
}

__device__ __forceinline__ float clamped_separation(float t,
                                                    float edge,
                                                    float inner) {
  // The plateau rounds before the ramp is added. Contracting the other
  // product changes the last bit for some separations inside the window.
  return fmaf((1.f - inner) * edge, clamp_rise(t), clamp_plateau(edge, inner));
}

// === ContactClamp C^4 ramp ===
// For r < edge:
//   t = clip((r - inner * edge) / width, 0, 1), width = (1 - inner) * edge
//   S(t) = t^5 * (7 - 14t + 10t^2 - 2.5t^3)
//   r_seen = 0.5 * (1 + inner) * edge + width * S(t)
//   dr_seen / dr = h(t) = t^4 * (35 - 84t + 70t^2 - 20t^3)
//   d2r_seen / dr^2 = 140 * t^3 * (1 - t)^3 / width

template <typename T>
__device__ __forceinline__ void contact_clamp_d012(
    T r, T edge, T inner, T& r_seen, T& d1, T& d2) {
  if (r >= edge) {
    r_seen = r;
    d1 = T(1);
    d2 = T(0);
    return;
  }
  const T lo = inner * edge;
  const T width = (T(1) - inner) * edge;
  if (r <= lo) {
    r_seen = clamp_plateau(edge, inner);
    d1 = T(0);
    d2 = T(0);
    return;
  }
  const T inv_w = T(1) / width;
  const T t = (r - lo) * inv_w;
  const T t2 = t * t;
  const T t3 = t2 * t;
  r_seen = clamp_plateau(edge, inner) + width * clamp_rise(t);
  d1 = clamp_slope(t);
  const T omt = T(1) - t;
  d2 = T(140) * t3 * (omt * omt * omt) * inv_w;
}

// The vector read is scale(r) times the physical bond. Its Jacobian
// has eigenvalues slope in the radial direction and scale in the
// tangent plane. A coincident pair has no direction.
template <typename T>
struct ContactVector {
  T length, slope, scale, scale_slope;
};

template <typename T>
__device__ __forceinline__ ContactVector<T> contact_clamp_vector(T r,
                                                                 T edge,
                                                                 T inner) {
  if (r > clamp_plateau(edge, inner) && r < edge) {
    // The upper half uses h(1-u) = 1-h(u) and S(1-u) = 1/2-u+S(u).
    // This retains the small derivative of the scale near the outer
    // endpoint without subtracting two values rounded close to one.
    const T width = (T(1) - inner) * edge;
    const T u = (edge - r) / width;
    const T rise = width * clamp_rise(u);
    const T slope = clamp_slope(u);
    const T correction = rise / r;
    return {r + rise, T(1) - slope, T(1) + correction,
            -(slope + correction) / r};
  }
  T length, slope, curvature;
  contact_clamp_d012(r, edge, inner, length, slope, curvature);
  const T scale = r > T(0) ? length / r : T(0);
  return {length, slope, scale, r > T(0) ? (slope - scale) / r : T(0)};
}

}  // namespace deepmd
