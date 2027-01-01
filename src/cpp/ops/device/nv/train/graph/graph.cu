// SPDX-License-Identifier: LGPL-3.0-or-later
#include <cub/device/device_radix_sort.cuh>

#include "graph.h"

namespace deepmd::training {
using workspace::check_cuda;
using workspace::WorkspaceArena;

namespace {

constexpr int threads = 256;
int blocks(Index count) {
  return std::min<Index>((count + threads - 1) / threads, 65535);
}

// The inactive suffix has a sentinel key after every physical node. Sorting
// retains original edge order inside a row, including repeated image pairs.
__global__ void make_keys(Index edges,
                          Index nodes,
                          const bool* mask,
                          const Index* endpoint,
                          Index* keys,
                          Index* order) {
  for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < edges;
       i += Index(gridDim.x) * blockDim.x) {
    keys[i] = mask[i] ? endpoint[i] : nodes;
    order[i] = i;
  }
}

__global__ void pointers(Index nodes,
                         Index edges,
                         const Index* keys,
                         Index* offsets) {
  for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i <= nodes;
       i += Index(gridDim.x) * blockDim.x) {
    Index lo = 0, hi = edges;
    while (lo < hi) {
      Index mid = lo + (hi - lo) / 2;
      if (keys[mid] < i) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    offsets[i] = lo;
  }
}

// The destination permutation defines the internal edge axis. Its inverse
// is unnecessary: only displacements and random frame rolls retain input order.
__global__ void endpoints(Csr<Index> g,
                          const bool* mask,
                          const Index* index,
                          Index* keys,
                          Index* order) {
  for (Index e = Index(blockIdx.x) * blockDim.x + threadIdx.x; e < g.edges;
       e += Index(gridDim.x) * blockDim.x) {
    const Index i = g.original[e];
    const bool live = mask[i];
    const Index src = live ? index[i] : 0;
    g.src[e] = src;
    g.dst[e] = live ? index[g.edges + i] : 0;
    keys[e] = live ? src : g.nodes;
    order[e] = e;
  }
}

}  // namespace

Index build_csr(Csr<Index> g,
                const Index* index,
                const bool* mask,
                void* scratch,
                cudaStream_t stream) {
  const Index n = g.nodes, e = g.edges;
  if (!e) {
    if (scratch) {
      check_cuda(
          cudaMemsetAsync(g.src_ptr, 0, 2 * (n + 1) * sizeof(Index), stream));
    }
    return 0;
  }
  int bits = 1;
  for (Index i = n; i > 1; i >>= 1) {
    ++bits;
  }
  WorkspaceArena layout(scratch, std::numeric_limits<Index>::max());
  auto keys = layout.take<Index>(e);
  auto sorted = layout.take<Index>(e);
  auto order = layout.take<Index>(e);
  size_t bytes = 0;
  auto sort = [&](void* tmp, Index* output) {
    check_cuda(cub::DeviceRadixSort::SortPairs(tmp, bytes, keys, sorted, order,
                                               output, e, 0, bits, stream));
  };
  sort(nullptr, g.src_order);
  auto tmp = layout.take<char>(bytes);
  if (!scratch) {
    return layout.peak();
  }
  make_keys<<<blocks(e), threads, 0, stream>>>(e, n, mask, index + e, keys,
                                               order);
  sort(tmp, g.original);
  pointers<<<blocks(n + 1), threads, 0, stream>>>(n, e, sorted, g.dst_ptr);
  endpoints<<<blocks(e), threads, 0, stream>>>(g, mask, index, keys, order);
  sort(tmp, g.src_order);
  pointers<<<blocks(n + 1), threads, 0, stream>>>(n, e, sorted, g.src_ptr);
  return 0;
}

}  // namespace deepmd::training
