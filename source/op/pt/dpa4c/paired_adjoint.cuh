// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
#include "graph_compress.cuh"

namespace deepmd_dpa4c {

// Three float4 segments hold two scalar, three vector and five tensor
// components per channel, then the two normalization derivatives.
template <class P>
constexpr bool paired_layout =
    P::C0 == 2 * P::C1 && P::C1 == P::C2 && P::C1 == 4 && !P::SpinMomentWidth &&
    !P::HighCount && P::StateStride == 12 * P::C1;

// Reverse only odd-degree channels. Keep tensor coefficients unscaled
// so opposite finite endpoints can cancel before the Cartesian projection.
__device__ __forceinline__ void store_paired(
    float4* row, int c, const float* moments, float mass, float angular) {
  const float* p = moments + c;
  row[c] = make_float4(p[0], p[4], -p[8], -p[12]);
  row[4 + c] = make_float4(-p[16], p[20], p[24], p[28]);
  row[8 + c] = make_float4(p[32], p[36], c ? 0.f : mass, c ? 0.f : angular);
}

}  // namespace deepmd_dpa4c
