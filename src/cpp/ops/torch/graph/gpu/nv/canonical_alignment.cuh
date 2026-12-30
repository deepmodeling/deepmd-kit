// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cub/block/block_reduce.cuh>

#include "canonical_rows.cuh"
#include "graph/canonical_frame.h"

namespace deepmd::canonical {
namespace alignment {

// The caller reserves the maximum gap. Only the longest live row needs
// padding during this traversal. The output permutation holds the reduction
// result until all row offsets are translated.
template <int Grain>
__global__ void panel_padding(Index nodes,
                              Index bound,
                              const Index* ptr,
                              Index* padding) {
  using Maximum = cub::BlockReduce<Index, 256>;
  __shared__ Maximum::TempStorage storage;
  Index longest = 0;
  for (Index i = threadIdx.x; i < nodes; i += blockDim.x) {
    longest = max(longest, ptr[i + 1] - ptr[i]);
  }
  longest = Maximum(storage).Reduce(longest,
                                    [](Index a, Index b) { return max(a, b); });
  if (!threadIdx.x) {
    *padding = min(bound, (longest + Grain - 1) / Grain * Grain);
  }
}

// A row starts in payload j when its physical offset lies in [jP,(j+1)P).
// Translations by whole grains preserve the reduction phase. At a cut the
// first row of the next payload fixes the largest safe translation on the
// left and the smallest on the right. Interpolation distributes unused
// slots among the rows without changing the order of the physical edges.
template <int Grain>
__global__ void shift_rows(Index nodes,
                           Index width,
                           const Index* padding,
                           const Index* input,
                           Index* output) {
  const Index gap = *padding, tile = width - gap;
  for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i <= nodes;
       i += Index(gridDim.x) * blockDim.x) {
    const Index p = input[i], panel = p / tile;
    const Index lo = panel * tile, hi = lo + tile;
    const Index first = input[edge_lower_bound(input, 0, i, lo)];
    const Index last = input[edge_lower_bound(input, i, nodes, hi)];
    const Index left = min(gap, first - lo) / Grain;
    const Index right = last < hi ? 0 : max(Index(0), hi + gap - last) / Grain;
    // A repeated terminal pointer can occupy a payload on its own.
    const Index slots = left + right;
    const Index used =
        last > first ? min(slots, (p - first) * (slots + 1) / (last - first))
                     : 0;
    output[i] = p + panel * gap + (used - left) * Grain;
  }
}

static __global__ void shift_order(Index nodes,
                                   const Index* ptr,
                                   EdgeOrigin source,
                                   Index* order) {
  for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x;
       i < source.ptr[nodes]; i += Index(gridDim.x) * blockDim.x) {
    const Index e = source.order[i];
    const Index node = resolve_node_frame(e, nodes, source.ptr);
    order[i] = e + (ptr[node] - source.ptr[node]);
  }
}

}  // namespace alignment

template <int Grain>
void align_rows(cudaStream_t stream,
                Index nodes,
                Index edges,
                Index width,
                Index gap,
                EdgeOrigin source,
                Index* ptr,
                Index* order) {
  static_assert(Grain > 0);
  workspace::require(edges > 0 && gap > 0 && gap < width && gap % Grain == 0,
                     "Expected a nonempty CSR and an aligned panel gap");
  alignment::panel_padding<Grain>
      <<<1, 256, 0, stream>>>(nodes, gap, source.ptr, order);
  alignment::shift_rows<Grain><<<grid_blocks(nodes + 1, 256), 256, 0, stream>>>(
      nodes, width, order, source.ptr, ptr);
  alignment::shift_order<<<grid_blocks(edges, 256), 256, 0, stream>>>(
      nodes, ptr, source, order);
  workspace::check_cuda(cudaGetLastError());
}

}  // namespace deepmd::canonical
