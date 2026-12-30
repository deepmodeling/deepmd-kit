// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "canonical_rows.cuh"

namespace deepmd::canonical {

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

template <class T>
struct NodeValues {
  T* force;
  T* virial;
  T* energy = nullptr;
};

template <class T>
struct RowSum {
  T force[3] = {};
  T virial[9] = {};
  T spin[3] = {};
  T energy = 0;
};

enum class Endpoint { Destination, Source };

// One warp reduces an incidence list. The destination and source force
// sums remain separate through the final shuffle. Source edges carry the
// full virial -gradient (x) displacement and the magnetic cotangent.
template <Endpoint Side,
          bool Partial = false,
          bool Spin = false,
          class Order,
          class Gradient,
          class Vector,
          class T>
__device__ __forceinline__ RowSum<T> sum_row(
    Row row,
    const Order* order,
    EdgeRange range,
    EdgeValues<Gradient, Vector> in,
    NodeValues<T> out,
    const Index* vector_order = nullptr) {
  constexpr bool source = Side == Endpoint::Source;
  RowSum<T> sum;
  const int lane = threadIdx.x % 32;
  for (Index position = row.first + lane; position < row.end; position += 32) {
    const Index edge =
        (source || order != nullptr) ? Index(order[position]) : position;
    if (Partial && source && !range.contains(edge)) {
      continue;
    }
    if (in.mask && !in.mask[edge]) {
      continue;
    }
    const Index local = Partial ? edge - range.first : edge;
    if constexpr (Partial && !source) {
      if (out.energy) {
        sum.energy += in.energy[local];
      }
      if (!out.force) {
        continue;
      }
    }
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      const T gradient = in.gradient[3 * local + j];
      sum.force[j] += gradient;
      if constexpr (source) {
        if (!Partial || out.virial) {
#pragma unroll
          for (int r = 0; r < 3; ++r) {
            const Index physical = vector_order ? vector_order[position] : edge;
            const T x = in.vector[3 * physical + r];
            T& v = sum.virial[3 * j + r];
            v = fma(-gradient, x, v);
          }
        }
        if constexpr (Spin) {
          sum.spin[j] += in.spin[3 * local + j];
        }
      }
    }
  }

#pragma unroll
  for (int step = 16; step; step >>= 1) {
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      sum.force[j] += __shfl_down_sync(0xffffffff, sum.force[j], step);
      if constexpr (source && Spin) {
        sum.spin[j] += __shfl_down_sync(0xffffffff, sum.spin[j], step);
      }
    }
    if constexpr (source) {
#pragma unroll
      for (int j = 0; j < 9; ++j) {
        sum.virial[j] += __shfl_down_sync(0xffffffff, sum.virial[j], step);
      }
    } else if constexpr (Partial) {
      sum.energy += __shfl_down_sync(0xffffffff, sum.energy, step);
    }
  }
  return sum;
}

template <Endpoint Side, class Gradient, class Vector, class T, class Order>
__global__ void add_rows(Rows rows,
                         EdgeWindow window,
                         const Index* order,
                         EdgeValues<Gradient, Vector> in,
                         NodeValues<T> out,
                         Order vector_order) {
  constexpr bool source = Side == Endpoint::Source;
  const EdgeRange range = window.range();
  const Index n = rows.size();
  for (Index i = (Index(blockIdx.x) * blockDim.x + threadIdx.x) / 32; i < n;
       i += Index(gridDim.x) * (blockDim.x / 32)) {
    const Row row = source ? rows[i] : rows.destination(i, range);
    const auto sum =
        sum_row<Side, true>(row, order, range, in, out, vector_order);
    if (threadIdx.x % 32) {
      continue;
    }
    if (out.force) {
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        out.force[3 * row.node + j] += source ? -sum.force[j] : sum.force[j];
      }
    }
    if constexpr (source) {
      if (out.virial) {
#pragma unroll
        for (int j = 0; j < 9; ++j) {
          out.virial[9 * row.node + j] += sum.virial[j];
        }
      }
    } else if (out.energy) {
      out.energy[row.node] += sum.energy;
    }
  }
}

// Independent endpoint lists can write the same node, including for a
// self edge. The stream orders both additions into caller-owned totals.
// Energy needs only destination rows, virial only source rows.
template <class Gradient, class Vector, class T>
void add_edge_partials(cudaStream_t stream,
                       EdgeWindow window,
                       Rows destination,
                       Rows source,
                       const Index* order,
                       EdgeValues<Gradient, Vector> in,
                       NodeValues<T> out,
                       EdgeOrigin origin = {}) {
  if (window.first == window.end) {
    return;
  }
  constexpr int threads = 128;
  if (destination.limit && (out.force || out.energy)) {
    add_rows<Endpoint::Destination>
        <<<grid_blocks(destination.limit, threads / 32), threads, 0, stream>>>(
            destination, window, nullptr, in, out, nullptr);
    workspace::check_cuda(cudaGetLastError());
  }
  if (source.limit && (out.force || out.virial)) {
    const auto launch = [&](auto vector_order) {
      add_rows<Endpoint::Source>
          <<<grid_blocks(source.limit, threads / 32), threads, 0, stream>>>(
              source, window, order, in, out, vector_order);
    };
    if (origin.order) {
      launch(origin.order);
    } else {
      launch(nullptr);
    }
    workspace::check_cuda(cudaGetLastError());
  }
}

}  // namespace deepmd::canonical
