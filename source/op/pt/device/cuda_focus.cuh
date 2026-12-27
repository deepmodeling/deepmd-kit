// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cuda_runtime.h>

namespace deepmd {

// A common shift cancels in the probability and its directional derivative.
template <class S, int F, class Exp>
__device__ __forceinline__ void focus_softmax(S (&logits)[F],
                                              float maximum,
                                              Exp exponential) {
  S mass{};
#pragma unroll
  for (int f = 0; f < F; ++f) {
    logits[f] = exponential(logits[f] - maximum);
    mass += logits[f];
  }
#pragma unroll
  for (int f = 0; f < F; ++f) {
    logits[f] /= mass;
  }
}

// Pairwise differences preserve the exact null direction for identical
// cotangents even when one focus carries nearly all the probability.
template <class S, int F>
__device__ __forceinline__ void focus_pullback(const S (&prob)[F],
                                               const S (&grad)[F],
                                               float smooth,
                                               float tau,
                                               S (&slope)[F]) {
#pragma unroll
  for (int f = 0; f < F; ++f) {
#pragma unroll
    for (int h = f + 1; h < F; ++h) {
      const S pair =
          (grad[f] - grad[h]) * (1.f - smooth) * prob[f] * prob[h] / tau;
      slope[f] += pair;
      slope[h] -= pair;
    }
  }
}

}  // namespace deepmd
