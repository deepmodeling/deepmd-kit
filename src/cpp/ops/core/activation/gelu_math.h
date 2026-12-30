// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cmath>

#include "device.h"

#if defined(__CUDACC__) || defined(__HIPCC__)
#define DEEPMD_GELU_INLINE __device__ __forceinline__
#else
#define DEEPMD_GELU_INLINE inline
#endif

namespace deepmd {
namespace activation {

// GELU(x) = x (1 + tanh(sqrt(2/pi) (x + a x^3))) / 2.
constexpr double cubic = 0.044715;
constexpr double derivative = 3 * cubic;

template <typename T>
DEEPMD_GELU_INLINE auto gate(T x) {
  const T argument = T(SQRT_2_PI) * (x + T(cubic) * x * x * x);
  return ::tanh(argument);
}

template <typename T>
DEEPMD_GELU_INLINE T gelu(T x) {
  return x * T(0.5) * (T(1) + gate(x));
}

template <typename T>
DEEPMD_GELU_INLINE T gelu_grad(T x, T dy) {
  const T t = gate(x);
  // The device first derivative uses a double-precision prefactor.
#if defined(__CUDACC__) || defined(__HIPCC__)
  constexpr double scale = SQRT_2_PI;
#else
  constexpr T scale = T(SQRT_2_PI);
#endif
  return dy *
         (T(0.5) * scale * x * (T(1) - t * t) * (T(derivative) * x * x + T(1)) +
          T(0.5) * t + T(0.5));
}

template <typename T>
DEEPMD_GELU_INLINE T gelu_grad_grad(T x, T dy, T dy_2) {
  const T t = gate(x);
  const T factor = T(derivative) * x * x + T(1);
  const T slope = T(SQRT_2_PI) * (T(1) - t * t) * factor;
  return dy * dy_2 *
         (T(derivative) * T(SQRT_2_PI) * x * x * (T(1) - t * t) -
          T(SQRT_2_PI) * x * slope * factor * t + slope);
}

}  // namespace activation
}  // namespace deepmd

#undef DEEPMD_GELU_INLINE
