// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <limits>
#include <vector>

#include "device_buffer.h"
#include "fmt_nlist.h"
#include "neighbor_list.h"
#include "periodic_images.h"

namespace deepmd_test {

// The lists borrow the row storage. Each frame indexes its own local atoms.
struct BatchedNeighborRows {
  std::vector<std::vector<int>> neighbors = image_neighbors;
  std::vector<int> centers, counts;
  std::vector<int*> rows;
  deepmd::InputNlist list;

  explicit BatchedNeighborRows(int frames = 1)
      : centers(frames * neighbors.size()),
        counts(centers.size()),
        rows(centers.size()),
        list(centers.size(), centers.data(), counts.data(), rows.data()) {
    for (auto& row : neighbors) {
      row.push_back(-1);
    }
    for (size_t i = 0; i < rows.size(); ++i) {
      const int center = i % neighbors.size();
      centers[i] = center;
      counts[i] = neighbors[center].size();
      rows[i] = neighbors[center].data();
    }
  }

  void add_neighbor_flags() {
    list.set_mask(0x3fffffff);
    for (auto& row : neighbors) {
      row.front() |= std::numeric_limits<int>::min();
      row[1] |= 1 << 30;
    }
  }

  BatchedNeighborRows(const BatchedNeighborRows&) = delete;
  BatchedNeighborRows& operator=(const BatchedNeighborRows&) = delete;
};

#if DEEPMD_USE_CUDA || DEEPMD_USE_ROCM
constexpr int kRowCapacity = 256;

struct DeviceNeighbors {
  deepmd::InputNlist list;
  DeviceBuffer<int> neighbors, scratch;
  DeviceBuffer<uint_64> keys;

  DeviceNeighbors(deepmd::InputNlist& source,
                  int capacity,
                  const deepmd::NeighborSortWorkspace& layout)
      : neighbors(source.inum * capacity),
        scratch(layout.int_count),
        keys(layout.key_count) {
    auto* storage = neighbors.data();
    deepmd::convert_nlist_gpu_device(list, source, storage, capacity);
  }

  ~DeviceNeighbors() { EXPECT_NO_THROW(deepmd::free_nlist_gpu_device(list)); }
};
#endif

}  // namespace deepmd_test
