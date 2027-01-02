// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/ATen.h>
#include <ATen/Parallel.h>

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>

namespace deepmd {

/**
 * @brief Group an edge axis by a node-valued key with a threaded counting sort.
 *
 * Each chunk owns a contiguous histogram so both edge passes update a
 * single column. Prefixes across chunks fix the order of equal keys
 * independently of scheduling. The entry budget limits the number of
 * chunks, with at least one chunk.
 *
 * @param key Node index of each edge, length ``edge_count``, values in
 *   ``[0, node_count)``.
 * @param edge_count Number of edges to group.
 * @param capacity Number of slots including the inactive suffix.
 * @param node_count Number of nodes.
 * @param row_ptr Receives the CSR offsets, length ``node_count + 1``.
 * @param order Receives the permutation and identity suffix, length
 * ``capacity``.
 */
template <class Index>
inline void group_by_node(const Index* key,
                          const std::int64_t edge_count,
                          const std::int64_t capacity,
                          const std::int64_t node_count,
                          std::int64_t* row_ptr,
                          std::int64_t* order) {
  // Limit per-chunk overhead on short edge lists.
  constexpr std::int64_t kMinChunkEdges = 1 << 15;
  // Budget for all histogram columns.
  constexpr std::int64_t kMaxHistogram = 1 << 23;
  const std::int64_t by_threads = std::max<std::int64_t>(
      std::min<std::int64_t>(at::get_num_threads(),
                             edge_count / kMinChunkEdges),
      1);
  const std::int64_t chunks = std::max<std::int64_t>(
      std::min(by_threads, kMaxHistogram / (node_count + 1)), 1);
  const std::int64_t span = (edge_count + chunks - 1) / chunks;
  // The last chunk ends at the CSR row boundaries. Its cursor doubles
  // as the output offset of the next row. A single chunk needs no scratch.
  row_ptr[0] = 0;
  auto* last_column = row_ptr + 1;
  std::fill_n(last_column, node_count, 0);
  std::vector<std::int64_t> counts((chunks - 1) * node_count);
  const auto column = [&](std::int64_t chunk) {
    return chunk == chunks - 1 ? last_column
                               : counts.data() + chunk * node_count;
  };

  // Counting and filling walk the same chunk boundaries; the cursor a chunk
  // reads in the second pass is the running offset the prefix left behind.
  const auto walk = [&](std::int64_t begin, std::int64_t end, const bool fill) {
    for (std::int64_t chunk = begin; chunk < end; ++chunk) {
      auto* bins = column(chunk);
      const std::int64_t first = chunk * span;
      const std::int64_t last = std::min(first + span, edge_count);
      for (std::int64_t edge = first; edge < last; ++edge) {
        const auto node = key[edge];
        if (fill) {
          order[bins[node]++] = edge;
        } else {
          TORCH_CHECK(node >= 0 && node < node_count, "Expected source in [0, ",
                      node_count, "), got ", node, " at edge ", edge);
          ++bins[node];
        }
      }
    }
  };
  at::parallel_for(0, chunks, 1, [&](std::int64_t begin, std::int64_t end) {
    walk(begin, end, /*fill=*/false);
  });
  // Combine the chunk counts into the last column and convert the
  // totals into row starts. Each preceding chunk advances the cursor by
  // its own count before the next chunk can write to the same row.
  const auto visit_columns = [&](auto update) {
    if (chunks == 1) {
      return;
    }
    at::parallel_for(
        0, node_count, 64, [&](std::int64_t begin, std::int64_t end) {
          for (std::int64_t chunk = 0; chunk < chunks - 1; ++chunk) {
            auto* bins = column(chunk);
            for (std::int64_t node = begin; node < end; ++node) {
              update(last_column[node], bins[node]);
            }
          }
        });
  };
  visit_columns([](auto& sum, auto count) { sum += count; });
  std::exclusive_scan(last_column, last_column + node_count, last_column,
                      std::int64_t{0});
  visit_columns([](auto& cursor, auto& count) {
    const auto n = count;
    count = cursor;
    cursor += n;
  });
  at::parallel_for(0, chunks, 1, [&](std::int64_t begin, std::int64_t end) {
    walk(begin, end, /*fill=*/true);
  });
  for (std::int64_t slot = edge_count; slot < capacity; ++slot) {
    order[slot] = slot;
  }
}

/// Source indices occupy a contiguous vector or the first row of a
/// (2, E) array. CSR offsets and the permutation use 64-bit edge indices.
template <typename Index = std::int64_t>
inline std::pair<at::Tensor, at::Tensor> build_source_csr(
    const at::Tensor& edge_index,
    std::int64_t node_count,
    std::int64_t valid_edges) {
  const auto capacity = edge_index.size(-1);
  const auto options = edge_index.options().dtype(at::kLong);
  auto order = at::empty({capacity}, options);
  auto rows = at::empty({node_count + 1}, options);
  group_by_node(edge_index.const_data_ptr<Index>(), valid_edges, capacity,
                node_count, rows.data_ptr<std::int64_t>(),
                order.data_ptr<std::int64_t>());
  return {std::move(order), std::move(rows)};
}

}  // namespace deepmd
