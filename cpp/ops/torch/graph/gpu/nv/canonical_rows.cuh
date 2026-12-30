// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <cstdint>

#include "comm/border_exchange.h"
#include "workspace/gpu/nv/workspace.h"

namespace deepmd::canonical {

using workspace::Index;

inline int grid_blocks(Index count, int items_per_block) {
  const Index blocks = count ? 1 + (count - 1) / items_per_block : 0;
  return std::min<Index>(blocks, INT32_MAX);
}

#ifdef __CUDACC__
// CSR offsets and sorted source permutations both delimit a panel at
// the first entry greater than or equal to its edge boundary.
__device__ __forceinline__ Index edge_lower_bound(const Index* offsets,
                                                  Index first,
                                                  Index end,
                                                  Index edge) {
  while (first < end) {
    const Index mid = first + (end - first) / 2;
    if (offsets[mid] < edge) {
      first = mid + 1;
    } else {
      end = mid;
    }
  }
  return first;
}
#endif

struct EdgeRange {
  Index first, end;

  __host__ __device__ bool contains(Index edge) const {
    return first <= edge && edge < end;
  }
};

// The bounds are edge positions for a fixed panel, or row numbers for
// a band of complete destination rows. The CSR clips a fixed panel to
// its live prefix. Replay may change both ends of a band on the device.
struct EdgeWindow {
  Index first, end;
  const Index* destination = nullptr;

#ifdef __CUDACC__
  __device__ EdgeRange range() const {
    return destination ? EdgeRange{destination[first], destination[end]}
                       : EdgeRange{first, end};
  }
#endif
};

// Width counts edge slots for panels and destination rows for bands.
struct EdgeTiles {
  Index edges, width;
  const Index* destination = nullptr;
  Index rows = 0;

  __host__ __device__ Index extent() const {
    return destination ? rows : edges;
  }

  Index size() const {
    workspace::require(width > 0 && edges >= 0 && rows >= 0,
                       "Invalid canonical tile dimensions");
    return extent() ? 1 + (extent() - 1) / width : 0;
  }

  __host__ __device__ EdgeWindow operator[](Index tile) const {
    const Index first = tile * width;
    const Index end = extent() - first < width ? extent() : first + width;
    return {first, end, destination};
  }
};

struct Row {
  Index node, first, end;
};

// A contiguous range of CSR rows, a halo permutation, or a list of the
// nonempty intersections with one tile. The launch uses the host bound.
// The device count and the row pointers determine all live reads.
struct Rows {
  const Index* ptr = nullptr;
  Index limit = 0;
  Index first = 0;
  const int* permutation = nullptr;
  Index owned = 0;
  const Index* counts = nullptr;
  const Index* data = nullptr;
  int words = 0;

#ifdef __CUDACC__
  __device__ Index size() const { return counts ? counts[0] : limit; }

  // Source positions index the original permutation. For an unordered
  // source row the span can contain edges of other tiles, so the caller
  // tests range.contains(order[position]) before reading a local payload.
  __device__ Row operator[](Index slot) const {
    Index node = first + slot;
    if (counts) {
      const Index* record = data + words * (counts[1] + slot);
      if (words == 3) {
        return {record[0], record[1], record[2]};
      }
      if (words == 2) {
        return {std::uint32_t(record[1]), record[0],
                record[0] + (record[1] >> 32)};
      }
      node = record[0];
    } else if (permutation && node < owned) {
      node = permutation[node];
    }
    return {node, ptr[node], ptr[node + 1]};
  }

  __device__ Row destination(Index slot, EdgeRange range) const {
    const Row row = (*this)[slot];
    return {row.node, max(row.first, range.first), min(row.end, range.end)};
  }
#endif
};

// Destination bands are contiguous views. A single tile in either
// orientation borrows the original CSR without a table or a kernel launch.
struct RowTiles {
  Rows rows;
  Index height = 0;

  Rows operator[](Index tile) const {
    Rows result = rows;
    if (height) {
      result.first = tile * height;
      result.limit = std::min(height, rows.limit - result.first);
    } else if (rows.counts) {
      result.counts = workspace::offset(rows.counts, 2 * tile);
    }
    return result;
  }
};

RowTiles destination_tiles(workspace::WorkspaceArena& arena,
                           cudaStream_t stream,
                           EdgeTiles tiles,
                           Index nodes,
                           const Index* ptr);

RowTiles source_tiles(workspace::WorkspaceArena& arena,
                      cudaStream_t stream,
                      EdgeTiles tiles,
                      Index nodes,
                      const Index* ptr,
                      const Index* order);

// The prepared permutation covers the owned prefix. Ghosts follow the
// border sources in natural order and have no destination rows.
struct HaloRows {
  Rows inner, border, local_sources, remote_sources;
};

inline HaloRows halo_rows(RowSplit split,
                          Index nodes,
                          const Index* destination,
                          const Index* source) {
  const Index owned = Index(split.inner) + split.border;
  if (!split.rows) {
    return {};
  }
  workspace::require(split.inner >= 0 && split.border >= 0 && owned <= nodes,
                     "Expected an owned halo permutation within the node set");
  const auto rows = [&](const Index* ptr, Index first, Index count) {
    return ptr ? Rows{ptr, count, first, split.rows, owned} : Rows{};
  };
  return {rows(destination, 0, split.inner),
          rows(destination, split.inner, split.border),
          rows(source, 0, split.inner),
          rows(source, split.inner, nodes - split.inner)};
}

// In a padded destination CSR each real row keeps its physical prefix.
// The source permutation contains only physical edges. Its slots match
// the corresponding positions in the original permutation.
struct EdgeOrigin {
  const Index *ptr = nullptr, *order = nullptr;

#ifdef __CUDACC__
  __device__ __forceinline__ Index position(const Index* rows,
                                            Index node,
                                            Index e) const {
    return ptr ? e - (rows[node] - ptr[node]) : e;
  }

  __device__ __forceinline__ Index end(const Index* rows, Index node) const {
    return (ptr ? ptr : rows)[node + 1];
  }
#endif
};

// Insert virtual edges between CSR rows and translate the source permutation.
// The panel width includes a positive gap smaller than the width and divisible
// by Grain. Each physical edge keeps its offset modulo Grain. The output
// buffers hold nodes + 1 row pointers and edges permutation entries.
template <int Grain>
void align_rows(cudaStream_t stream,
                Index nodes,
                Index edges,
                Index width,
                Index gap,
                EdgeOrigin source,
                Index* ptr,
                Index* order);

// Source words are strided in units of their own type. The outputs are
// local to the window. Padding inside a row points back to its center.
// Slots outside the live CSR prefix remain untouched.
void expand_endpoints(cudaStream_t stream,
                      Rows destination,
                      EdgeWindow window,
                      const void* source,
                      bool compact,
                      Index stride,
                      Index* src,
                      Index* dst,
                      EdgeOrigin origin = {});

}  // namespace deepmd::canonical
