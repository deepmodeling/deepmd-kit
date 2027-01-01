// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cuda_runtime.h>

namespace deepmd::long_range {

// For a fixed target Q the projection is q' = q - w s, where
// s = (sum(q) - Q) / sum(w). Its transpose maps g to
// dq = g - sum(w g) / sum(w) and dw = -s dq. Only active rows
// reach the division. Their positive weights may sum to less than
// one. Dual arithmetic differentiates both maps along the seed.
template <class Scalar>
struct WeightedCharge {
  Scalar mass, shift;

  __device__ WeightedCharge(Scalar total, double target, Scalar weight_sum)
      : mass(weight_sum), shift((total - target) / mass) {}

  __device__ Scalar project(Scalar q, Scalar weight) const {
    return q - weight * shift;
  }

  __device__ Scalar pullback(Scalar& gradient, Scalar weighted_sum) const {
    gradient -= weighted_sum / mass;
    return -shift * gradient;
  }
};

}  // namespace deepmd::long_range
