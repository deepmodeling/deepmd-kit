// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/core/Tensor.h>

#include <optional>
#include <vector>

#include "border_exchange.h"

namespace deepmd::border {

using Tensor = at::Tensor;
using Count = std::int64_t;

/// Columns of a row of the swap table of a border plan.
enum BorderSwapColumn : int {
  kBorderSendRank = 0,
  kBorderReceiveRank = 1,
  kBorderSendCount = 2,
  kBorderReceiveCount = 3,
  kBorderFirstReceive = 4,
  kBorderSwapColumns = 5,
};

/// Sources and destinations are disjoint. An undefined destination vector
/// denotes the contiguous range starting at first. Sparse destinations
/// preserve the positions of images omitted by demand propagation.
struct Swap {
  int first;
  Tensor sources;
  Tensor destinations;
  Tensor reverse_order;
};

/// The CPU swap tensor owns this snapshot through its storage context.
/// A full alias retains the schedule. Cloning the table drops pruning and
/// makes the operator read the supplied send list again.
struct Plan {
  Tensor table;
  Count nodes;
  Count owned;
  at::Device device;
  Tensor overwritten;
  std::vector<Swap> swaps;
};

const Plan* prepared(const Tensor& swaps);

Tensor prepare_border_exchange(const Tensor& send_nodes,
                               const Tensor& swaps,
                               const Tensor& communicator,
                               Count node_count,
                               const std::optional<Tensor>& required);

Tensor reverse_order(const Tensor& sources);

}  // namespace deepmd::border
