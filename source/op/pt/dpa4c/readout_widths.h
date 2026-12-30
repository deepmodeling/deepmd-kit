// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

// Shared by the host-side projection and CUDA descriptor profiles.
namespace deepmd_dpa4c {
constexpr int triangular(int width) { return width * (width + 1) / 2; }

constexpr int degree_one_width(int channels) {
  int exponent = 0;
  for (int value = channels; value > 1; value >>= 1) {
    ++exponent;
  }
  const int width = 1 << ((exponent + 1) / 2);
  return width < 4 ? 4 : width;
}

constexpr int degree_two_width(int channels) {
  const int width = degree_one_width(channels) >> 1;
  return width < 4 ? 4 : width;
}
}  // namespace deepmd_dpa4c
