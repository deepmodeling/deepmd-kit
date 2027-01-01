// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace deepmd {

// These Cephes float32 approximations use arithmetic expressions suitable
// for vectorized fitting loops.

namespace detail {

/// Reinterpret an integer bit pattern as a float.
inline float bits_to_float(std::int32_t bits) {
  float value = 0.0F;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

}  // namespace detail

/// Reduce x to m ln(2) + r with |r| <= ln(2) / 2 using the Cody-Waite
/// split of ln(2). Approximate exp(r) by 1 + r + r^2 P_5(r) and construct
/// the factor 2^m directly from its float32 exponent field.
inline float fast_exp(float x) {
  // Clamp the argument to bound the exponent before integer conversion.
  constexpr float kRange = 88.3762626647950F;
  constexpr float kLog2E = 1.44269504088896341F;
  constexpr float kLn2High = 0.693145751953125F;
  constexpr float kLn2Low = 1.428606765330187e-06F;

  // fmin and fmax also keep quiet NaNs out of the integer conversion.
  const float clamped = std::fmin(std::fmax(x, -kRange), kRange);
  const float scaled = std::floor(clamped * kLog2E + 0.5F);
  const float remainder = clamped - scaled * kLn2High - scaled * kLn2Low;
  const float square = remainder * remainder;
  float series = 1.9875691500e-4F;
  series = series * remainder + 1.3981999507e-3F;
  series = series * remainder + 8.3334519073e-3F;
  series = series * remainder + 4.1665795894e-2F;
  series = series * remainder + 1.6666665459e-1F;
  series = series * remainder + 5.0000001201e-1F;
  const float polynomial = 1.0F + remainder + square * series;
  const auto exponent = static_cast<std::int32_t>(scaled);
  return polynomial * detail::bits_to_float((exponent + 127) << 23);
}

/// Logistic function built on ``fast_exp``.
inline float fast_sigmoid(float x) { return 1.0F / (1.0F + fast_exp(-x)); }

/// Evaluate tanh with an odd degree-11 polynomial near zero and
/// sign(x) * (1 - 2 / (exp(2 |x|) + 1)) outside the central interval.
inline float fast_tanh(float x) {
  constexpr float kCrossover = 0.625F;
  constexpr float kP0 = -5.70498872745e-03F;
  constexpr float kP1 = 2.06390887954e-02F;
  constexpr float kP2 = -5.37397155531e-02F;
  constexpr float kP3 = 1.33314422036e-01F;
  constexpr float kP4 = -3.33332819422e-01F;

  const float magnitude = std::abs(x);
  const float scaled = fast_exp(magnitude + magnitude);
  const float saturating = 1.0F - 2.0F / (scaled + 1.0F);
  // Bound the unselected polynomial branch so its degree-11 term stays finite.
  // Multiplying an overflowing branch by a zero selector would produce NaN.
  const float bounded = std::copysign(std::fmin(magnitude, kCrossover), x);
  const float square = bounded * bounded;
  float series = kP0;
  series = series * square + kP1;
  series = series * square + kP2;
  series = series * square + kP3;
  series = series * square + kP4;
  const float central = series * square * bounded + bounded;
  // Both clamps map NaN to a finite limit. Preserve the original NaN in
  // the output and in the saved state used for differentiation.
  const float pick =
      0.5F * (1.0F + std::copysign(1.0F, magnitude - kCrossover));
  const float value =
      pick * std::copysign(saturating, x) + (1.0F - pick) * central;
  return std::isnan(x) ? x : value;
}

}  // namespace deepmd
