// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/core/Tensor.h>

#include <vector>

namespace deepmd::graph {

// Destination-major edges over a complete batch. The last destination offset
// counts physical edges. Source rows are needed only for site virials.
struct FrameGraph {
  at::Tensor vectors;
  at::Tensor source;
  at::Tensor destination_row_ptr;
  at::Tensor source_row_ptr;
  at::Tensor source_order;
  at::Tensor n_node;
};

FrameGraph neighbors(const std::vector<at::Tensor>& inputs,
                     double cutoff,
                     int64_t type_count,
                     bool atomic_virial);

// Recompute displacements and both row partitions at the current geometry.
// The candidate count bounds the live edge count without a host read.
FrameGraph candidates(const std::vector<at::Tensor>& inputs,
                      double cutoff,
                      bool atomic_virial);

}  // namespace deepmd::graph
