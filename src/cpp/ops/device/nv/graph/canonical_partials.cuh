// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "canonical_rows.cuh"

namespace deepmd::canonical {

template <class T>
struct NodeValues {
  T* force;
  T* virial;
  T* energy = nullptr;
};

template <Endpoint Side, class Gradient, class Vector, class T>
__global__ void add_rows(Rows rows,
                         EdgeWindow window,
                         const Index* order,
                         EdgeValues<Gradient, Vector> in,
                         NodeValues<T> out,
                         const Index* vector_order) {
  constexpr bool source = Side == Endpoint::Source;
  const EdgeRange range = window.range();
  const Index n = rows.size();
  for (Index i = (Index(blockIdx.x) * blockDim.x + threadIdx.x) / 32; i < n;
       i += Index(gridDim.x) * (blockDim.x / 32)) {
    const Row row = source ? rows[i] : rows.destination(i, range);
    RowSum<T> sum;
    T energy = 0;
    for (Index pos = row.first + threadIdx.x % 32; pos < row.end; pos += 32) {
      const Index edge = source ? order[pos] : pos;
      if ((source && !range.contains(edge)) || (in.mask && !in.mask[edge])) {
        continue;
      }
      const Index local = edge - range.first;
      if constexpr (!source) {
        if (out.energy) {
          energy += in.energy[local];
        }
        if (!out.force) {
          continue;
        }
      }
      const Index physical = vector_order ? vector_order[pos] : edge;
      sum.template add<Side, false>(in, local, physical, out.virial != nullptr);
    }
    sum.template reduce<Side, false>();
    if constexpr (!source) {
#pragma unroll
      for (int step = 16; step; step >>= 1) {
        energy += __shfl_down_sync(0xffffffff, energy, step);
      }
    }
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
      out.energy[row.node] += energy;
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
    add_rows<Endpoint::Source>
        <<<grid_blocks(source.limit, threads / 32), threads, 0, stream>>>(
            source, window, order, in, out, origin.order);
    workspace::check_cuda(cudaGetLastError());
  }
}

}  // namespace deepmd::canonical
