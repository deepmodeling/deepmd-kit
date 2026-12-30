// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Work partitioning for CSR-grouped edge reductions.
//
// Split complete CSR rows into tasks with roughly equal edge counts.
// A high-degree row or repeated offsets can leave a task empty.

#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace deepmd_cpu {

/// Contiguous half-open node range of one task.
struct NodeRange {
  int64_t begin;
  int64_t end;
};

/// Split the node axis into ranges of roughly equal edge count.
///
/// The row pointers are non-decreasing, so the node that owns edge `k` is
/// found by one binary search. Ranges are emitted in node order and cover
/// `[0, node_count)` exactly.
///
/// \param row_ptr CSR offsets with `node_count + 1` entries.
/// \param node_count Number of nodes.
/// \param parts Requested number of ranges, clamped to at least one.
/// \return Node ranges in ascending order.
inline std::vector<NodeRange> balanced_ranges(const int64_t* row_ptr,
                                              int64_t node_count,
                                              int parts) {
  parts = std::max(parts, 1);
  std::vector<NodeRange> ranges;
  ranges.reserve(static_cast<size_t>(parts));
  const int64_t edge_count = node_count > 0 ? row_ptr[node_count] : 0;
  int64_t begin = 0;
  for (int part = 0; part < parts; ++part) {
    int64_t end = node_count;
    if (part + 1 < parts) {
      const int64_t target = edge_count * (part + 1) / parts;
      end =
          std::lower_bound(row_ptr, row_ptr + node_count + 1, target) - row_ptr;
      end = std::min(std::max(end, begin), node_count);
    }
    ranges.push_back({begin, end});
    begin = end;
  }
  return ranges;
}

}  // namespace deepmd_cpu
