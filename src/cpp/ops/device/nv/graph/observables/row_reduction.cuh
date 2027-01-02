// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "graph/edge_response.h"

namespace deepmd::canonical {

struct Row {
  std::int64_t node, first, end;
};

// Gradients, spin cotangents and energies are local to the edge window.
// The mask follows the global gradient layout. Displacements always use
// physical edge indices, even when a panel contains padding.
template <class Gradient, class Vector>
struct EdgeValues {
  const Gradient* gradient;
  const Vector* vector;
  const bool* mask = nullptr;
  const Gradient* energy = nullptr;
  const Gradient* spin = nullptr;
};

enum class Endpoint { Destination, Source };

template <class T>
struct RowSum {
  T force[3] = {};
  T virial[9] = {};
  T spin[3] = {};

  template <Endpoint Side, bool Spin, class Gradient, class Vector>
  __device__ __forceinline__ void add(EdgeValues<Gradient, Vector> in,
                                      std::int64_t edge,
                                      std::int64_t physical,
                                      bool with_virial,
                                      bool positional = true) {
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      const T gradient = in.gradient[3 * edge + j];
      if (positional) {
        force[j] += gradient;
      }
      if constexpr (Side == Endpoint::Source) {
        if (with_virial) {
#pragma unroll
          for (int r = 0; r < 3; ++r) {
            const T x = in.vector[3 * physical + r];
            T& v = virial[3 * j + r];
            v = fma(-gradient, x, v);
          }
        }
        if constexpr (Spin) {
          spin[j] += in.spin[3 * edge + j];
        }
      }
    }
  }

  template <Endpoint Side, bool Spin>
  __device__ __forceinline__ void reduce() {
#pragma unroll
    for (int step = 16; step; step >>= 1) {
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        force[j] += __shfl_down_sync(0xffffffff, force[j], step);
        if constexpr (Side == Endpoint::Source && Spin) {
          spin[j] += __shfl_down_sync(0xffffffff, spin[j], step);
        }
      }
      if constexpr (Side == Endpoint::Source) {
#pragma unroll
        for (int j = 0; j < 9; ++j) {
          virial[j] += __shfl_down_sync(0xffffffff, virial[j], step);
        }
      }
    }
  }
};

// One warp reduces an incidence list. The destination and source force
// sums remain separate through the final shuffle. Source edges carry the
// full virial -gradient (x) displacement and the magnetic cotangent.
template <Endpoint Side,
          class T,
          bool Spin = false,
          class Order,
          class Gradient,
          class Vector>
__device__ __forceinline__ RowSum<T> sum_row(
    Row row,
    const Order* order,
    EdgeValues<Gradient, Vector> in,
    deepmd::graph::ForceEdges positional) {
  RowSum<T> sum;
  for (auto pos = row.first + threadIdx.x % 32; pos < row.end; pos += 32) {
    const std::int64_t edge =
        (Side == Endpoint::Source || order) ? order[pos] : pos;
    if (!in.mask || in.mask[edge]) {
      const bool contributes =
          positional.data &&
          (Side == Endpoint::Source ? positional.outgoing(row.node, edge)
                                    : positional.incoming(row.node, edge));
      sum.template add<Side, Spin>(in, edge, edge, true, contributes);
    }
  }
  sum.template reduce<Side, Spin>();
  return sum;
}

}  // namespace deepmd::canonical
