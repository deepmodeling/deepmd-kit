// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Work partitioning for CSR-grouped edge reductions.
//
// Split complete CSR rows into tasks with roughly equal work.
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

/// Split the node axis into ranges of roughly equal work.
///
/// The work preceding row `i` is `row_ptr[i] + i * row_cost`. Binary search
/// locates each boundary without materializing a second prefix array.
///
/// \param row_ptr CSR offsets with `node_count + 1` entries.
/// \param node_count Number of nodes.
/// \param parts Requested number of ranges, clamped to at least one.
/// \param row_cost Fixed cost of each node in units of one edge.
/// \return Node ranges in ascending order.
inline std::vector<NodeRange> balanced_ranges(const int64_t* row_ptr,
                                              int64_t node_count,
                                              int parts,
                                              int64_t row_cost = 0) {
  parts = std::max(parts, 1);
  std::vector<NodeRange> ranges;
  ranges.reserve(static_cast<size_t>(parts));
  const auto work = [&](int64_t row) { return row_ptr[row] + row * row_cost; };
  const int64_t total = node_count > 0 ? work(node_count) : 0;
  int64_t begin = 0;
  for (int part = 0; part < parts; ++part) {
    int64_t end = node_count;
    if (part + 1 < parts) {
      const int64_t target = total * (part + 1) / parts;
      int64_t low = begin;
      while (low < end) {
        const int64_t mid = low + (end - low) / 2;
        if (work(mid) < target) {
          low = mid + 1;
        } else {
          end = mid;
        }
      }
    }
    ranges.push_back({begin, end});
    begin = end;
  }
  return ranges;
}

}  // namespace deepmd_cpu
