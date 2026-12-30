// SPDX-License-Identifier: LGPL-3.0-or-later
#include <type_traits>

#include "canonical_rows.cuh"
#include "graph/canonical_frame.h"

namespace deepmd::canonical {
namespace {

using workspace::check_cuda;
using workspace::require;

constexpr int kThreads = 128;
constexpr int kWarps = kThreads / 32;

struct Table {
  Index *counts, *data;
  Index pitch;
  int words;

  // Only independent rows compete for slots. Within a row the lane
  // assignment and the order of its edges remain those of the producer.
  __device__ Index* reserve(Index tile, Index offset) const {
    Index* count = counts + 2 * tile;
    const Index slot =
        atomicAdd(reinterpret_cast<unsigned long long*>(count), 1ULL);
    if (slot == 0) {
      count[1] = offset;
    }
    return data + words * (offset + slot);
  }

  __device__ void emit(Index tile, Index begin, Row row) const {
    Index* record = reserve(tile, pitch ? tile * pitch : begin);
    if (words == 2) {
      record[0] = row.first;
      record[1] = ((row.end - row.first) << 32) | row.node;
    } else {
      record[0] = row.node;
      record[1] = row.first;
      record[2] = row.end;
    }
  }
};

// The first row of a panel can also be the last row of the preceding
// panel. One extra slot per cut suffices, even for a row spanning many
// cuts. Both offsets advance by at least the number of emitted rows.
__global__ void partition_destinations(Index nodes,
                                       const Index* ptr,
                                       Index width,
                                       Table table) {
  for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < nodes;
       i += Index(gridDim.x) * blockDim.x) {
    for (Index edge = ptr[i]; edge < ptr[i + 1];) {
      const Index tile = edge / width, begin = tile * width;
      const Index first = resolve_node_frame(begin, i + 1, ptr);
      *table.reserve(tile, min(first + tile, begin)) = i;
      edge = begin + width;
    }
  }
}

__device__ Index tile_of(EdgeTiles tiles, Index edge) {
  const Index position =
      tiles.destination
          ? resolve_node_frame(edge, tiles.rows, tiles.destination)
          : edge;
  return position / tiles.width;
}

// Sorted source positions intersect each window in one contiguous run.
__device__ void sorted_spans(EdgeTiles tiles,
                             Table table,
                             const Index* order,
                             Row row) {
  while (row.first < row.end) {
    const Index tile = tile_of(tiles, order[row.first]);
    const EdgeRange range = tiles[tile].range();
    const Index end =
        edge_lower_bound(order, row.first + 1, row.end, range.end);
    table.emit(tile, range.first, {row.node, row.first, end});
    row.first = end;
  }
}

// Each warp finds the first and last occurrence of a window and the
// smallest edge in a later window. Skipping empty windows avoids a scan
// proportional to the number of tiles for a sparse row.
__device__ void unordered_spans(EdgeTiles tiles,
                                Table table,
                                const Index* order,
                                Row row) {
  const int lane = threadIdx.x % 32;
  Index edge = 0;
  while (edge < tiles.edges) {
    const Index tile = tile_of(tiles, edge);
    const EdgeRange range = tiles[tile].range();
    Index first = row.end, end = row.first, next = tiles.edges;
    for (Index i = row.first; i < row.end; i += 32) {
      const Index e = i + lane < row.end ? order[i + lane] : -1;
      const unsigned mask = __ballot_sync(0xffffffff, range.contains(e));
      if (mask) {
        first = min(first, i + __ffs(mask) - 1);
        end = i + 32 - __clz(mask);
      }
      if (e >= range.end) {
        next = min(next, e);
      }
    }
    if (!lane && first < end) {
      table.emit(tile, range.first, {row.node, first, end});
    }
#pragma unroll
    for (int delta = 16; delta; delta >>= 1) {
      next = min(next, __shfl_xor_sync(0xffffffff, next, delta));
    }
    edge = next;
  }
}

__global__ void partition_sources(Index nodes,
                                  const Index* ptr,
                                  const Index* order,
                                  EdgeTiles tiles,
                                  Table table) {
  const int lane = threadIdx.x % 32;
  for (Index i = Index(blockIdx.x) * kWarps + threadIdx.x / 32; i < nodes;
       i += Index(gridDim.x) * kWarps) {
    const Row row{i, ptr[i], ptr[i + 1]};
    bool sorted = true;
    for (Index k = row.first + lane + 1; k < row.end; k += 32) {
      sorted &= order[k - 1] < order[k];
    }
    if (!__all_sync(0xffffffff, sorted)) {
      unordered_spans(tiles, table, order, row);
    } else if (!lane) {
      sorted_spans(tiles, table, order, row);
    }
  }
}

template <class Word, bool Padded>
__global__ void expand(Rows rows,
                       EdgeWindow window,
                       const Word* source,
                       Index stride,
                       Index* src,
                       Index* dst,
                       EdgeOrigin origin) {
  const auto range = window.range();
  const Index n = rows.size();
  for (Index j = Index(blockIdx.x) * kWarps + threadIdx.x / 32; j < n;
       j += Index(gridDim.x) * kWarps) {
    const Row row = rows.destination(j, range);
    for (Index e = row.first + threadIdx.x % 32; e < row.end; e += 32) {
      if constexpr (Padded) {
        const Index p = origin.position(rows.ptr, row.node, e);
        src[e - range.first] =
            p < origin.ptr[row.node + 1] ? source[p * stride] : row.node;
      } else {
        src[e - range.first] = source[e * stride];
      }
      dst[e - range.first] = row.node;
    }
  }
}

RowTiles partition(workspace::WorkspaceArena& arena,
                   cudaStream_t stream,
                   EdgeTiles tiles,
                   Index nodes,
                   const Index* ptr,
                   const Index* order,
                   bool source) {
  const Index groups = tiles.size();
  constexpr Index max_slots = INT64_MAX / sizeof(Index);
  require(tiles.edges <= max_slots && tiles.rows <= max_slots && nodes >= 0 &&
              nodes <= max_slots,
          "Canonical CSR exceeds the addressable index range");
  if (!nodes || !tiles.edges) {
    return {};
  }
  Rows rows{ptr, nodes};
  if (!source && tiles.destination) {
    require(ptr == tiles.destination && tiles.rows == nodes,
            "Destination bands require the partitioned destination CSR");
    return {rows, tiles.width};
  }
  if (groups <= 1) {
    return {rows};
  }
  // A source contributes at most once per tile and at most once per
  // physical edge. In a band the latter bound uses the live CSR offset.
  const Index pitch = nodes <= tiles.edges / groups ? nodes : 0;
  const Index slots = source ? (pitch ? pitch * groups : tiles.edges)
                             : std::min(tiles.edges, nodes + groups - 1);
  const bool compact = nodes - 1 <= UINT32_MAX && tiles.edges <= INT32_MAX;
  const int words = source ? (compact ? 2 : 3) : 1;
  Table table{arena.take<Index>(2 * groups), arena.take<Index>(words * slots),
              pitch, words};
  if (arena.live()) {
    check_cuda(
        cudaMemsetAsync(table.counts, 0, 2 * groups * sizeof(Index), stream));
    if (source) {
      partition_sources<<<grid_blocks(nodes, kWarps), kThreads, 0, stream>>>(
          nodes, ptr, order, tiles, table);
    } else {
      partition_destinations<<<grid_blocks(nodes, kThreads), kThreads, 0,
                               stream>>>(nodes, ptr, tiles.width, table);
    }
    check_cuda(cudaGetLastError());
  }
  rows.limit = tiles.destination ? nodes : std::min(nodes, tiles.width);
  rows.counts = table.counts;
  rows.data = table.data;
  rows.words = words;
  return {rows};
}

}  // namespace

RowTiles destination_tiles(workspace::WorkspaceArena& arena,
                           cudaStream_t stream,
                           EdgeTiles tiles,
                           Index nodes,
                           const Index* ptr) {
  return partition(arena, stream, tiles, nodes, ptr, nullptr, false);
}

RowTiles source_tiles(workspace::WorkspaceArena& arena,
                      cudaStream_t stream,
                      EdgeTiles tiles,
                      Index nodes,
                      const Index* ptr,
                      const Index* order) {
  return partition(arena, stream, tiles, nodes, ptr, order, true);
}

void expand_endpoints(cudaStream_t stream,
                      Rows destination,
                      EdgeWindow window,
                      const void* source,
                      bool compact,
                      Index stride,
                      Index* src,
                      Index* dst,
                      EdgeOrigin origin) {
  if (!destination.limit || window.first == window.end) {
    return;
  }
  require(stride > 0, "Canonical source stride must be positive");
  const auto launch = [&](auto words) {
    using Word = std::remove_pointer_t<decltype(words)>;
    const auto kernel = origin.ptr ? expand<Word, true> : expand<Word, false>;
    kernel<<<grid_blocks(destination.limit, kWarps), kThreads, 0, stream>>>(
        destination, window, words, stride, src, dst, origin);
  };
  if (compact) {
    launch(static_cast<const std::uint32_t*>(source));
  } else {
    launch(static_cast<const Index*>(source));
  }
  check_cuda(cudaGetLastError());
}

}  // namespace deepmd::canonical
