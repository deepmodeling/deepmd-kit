// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

namespace deepmd_dpa4c {

constexpr int kWarpSize = 32;

constexpr int aligned4(int count) { return (count + 3) / 4 * 4; }
constexpr int aligned8(int count) { return (count + 7) / 8 * 8; }

constexpr int triangular(int width) { return width * (width + 1) / 2; }

}  // namespace deepmd_dpa4c
