// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#ifdef __CUDACC__
#define DEEPMD_CLAMP_INLINE __host__ __device__ __forceinline__
#else
#define DEEPMD_CLAMP_INLINE inline
#endif

namespace deepmd {

template <typename T>
DEEPMD_CLAMP_INLINE T clamp_rise(T t) {
  const T t2 = t * t;
  return t2 * t2 * t * (T(7) + t * (T(-14) + t * (T(10) - T(2.5) * t)));
}

template <typename T>
DEEPMD_CLAMP_INLINE T clamp_plateau(T edge, T inner) {
  return T(0.5) * (T(1) + inner) * edge;
}

template <typename T>
DEEPMD_CLAMP_INLINE T clamp_slope(T t) {
  const T t2 = t * t;
  return t2 * t2 * (T(35) + t * (T(-84) + t * (T(70) - T(20) * t)));
}

}  // namespace deepmd

#undef DEEPMD_CLAMP_INLINE
