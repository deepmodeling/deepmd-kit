// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <utility>

#include "comm/border_exchange.h"
#include "workspace/gpu/nv/branch.h"

namespace deepmd {

// The prepared partition owns the channel. An unprepared tensor call
// runs in the submitting stream and borrows no shared stream resources.
c10::cuda::CUDAStream border_stream(const at::Tensor& swaps);

/// Exchange inputs and number of owned rows evaluated by the descriptor.
struct HaloPlan {
  HaloPlan(at::Tensor send_nodes,
           at::Tensor swaps,
           at::Tensor communicator,
           long owned)
      : send_nodes(std::move(send_nodes)),
        swaps(std::move(swaps)),
        communicator(std::move(communicator)),
        owned(owned) {}

  at::Tensor send_nodes;
  at::Tensor swaps;
  at::Tensor communicator;
  long owned = 0;

  RowSplit row_split() const {
    return swaps.defined() ? border_row_split(swaps) : RowSplit{};
  }

  /// Overlap the exchange with independent work on the caller's stream.
  /// MPI waits for packing on the host, so the caller submits its work first.
  template <class Local>
  void exchange(BorderRows<float> rows, const Local& local) const {
    if (!swaps.defined() || !swaps.numel()) {
      local();
      return;
    }
    const auto order = border_waits_on_host(swaps, communicator)
                           ? BranchOrder::CallerFirst
                           : BranchOrder::SideFirst;
    const auto submit = [&] {
      border_exchange(rows, send_nodes, swaps, communicator, false);
    };
    enqueue_branch(border_stream(swaps), ready, completed, submit, local,
                   order);
  }

  /// Refresh the halo rows of a node feature from the ranks that own them.
  void exchange(const at::Tensor& rows) const {
    if (swaps.defined()) {
      deepmd::border_exchange(rows, send_nodes, swaps, communicator);
    }
  }

  /// An unprepared swap shares the caller's stream.
  bool can_overlap() const {
    return swaps.defined() && border_can_overlap(swaps);
  }

 private:
  mutable at::cuda::CUDAEvent ready, completed;
};

}  // namespace deepmd
