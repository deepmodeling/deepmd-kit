// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <utility>

#include "comm/border_exchange.h"
#include "comm/communicator.h"
#include "workspace/gpu/nv/branch.h"

namespace deepmd {

// The prepared partition owns the channel. An unprepared tensor call
// runs in the submitting stream and borrows no shared stream resources.
c10::cuda::CUDAStream border_stream(const at::Tensor& swaps);

/// The border plan of a node set whose halo rows the further blocks of a
/// descriptor read (border_exchange.h), and the rows the operator evaluates;
/// a node set without a plan evaluates every row.
struct HaloPlan {
  HaloPlan(torch::Tensor send_nodes,
           torch::Tensor swaps,
           torch::Tensor communicator,
           long owned)
      : send_nodes(std::move(send_nodes)),
        swaps(std::move(swaps)),
        communicator(std::move(communicator)),
        owned(owned) {}

  torch::Tensor send_nodes;
  torch::Tensor swaps;
  torch::Tensor communicator;
  long owned = 0;

  RowSplit row_split() const {
    return swaps.defined() ? border_row_split(swaps) : RowSplit{};
  }

  int local_ranks() const {
    return swaps.defined() ? border_local_ranks(swaps, communicator) : 1;
  }

  void reserve(std::int64_t width) const {
    if (swaps.defined()) {
      reserve_border_exchange(swaps, width);
    }
  }

  /// Overlap the exchange with independent work on the caller's stream.
  /// MPI waits for packing on the host, so the caller submits its work first.
  template <class Local>
  void exchange(BorderFields rows, bool reverse, const Local& local) const {
    if (!swaps.defined() || !swaps.numel()) {
      local();
      return;
    }
    const auto order = border_waits_on_host(swaps, communicator)
                           ? BranchOrder::CallerFirst
                           : BranchOrder::SideFirst;
    const auto submit = [&] {
      border_exchange(rows, send_nodes, swaps, communicator, reverse);
    };
    enqueue_branch(border_stream(swaps), ready, completed, submit, local,
                   order);
  }

  /// Refresh the halo rows of a node feature from the ranks that own them.
  void exchange(const torch::Tensor& rows) const {
    if (swaps.defined()) {
      deepmd::border_exchange(rows, send_nodes, swaps, communicator);
    }
  }

  /// Whether the caller supplies a communicator for interprocess transfers.
  bool crosses_processes() const {
    return swaps.defined() &&
           deepmd::communicator_address(communicator, "border_exchange") != 0;
  }

  /// Add the halo rows of a node quantity onto the rows of the atoms they
  /// image, on the ranks that own them.
  void accumulate(const torch::Tensor& rows) const {
    if (swaps.defined()) {
      deepmd::border_accumulate(rows, send_nodes, swaps, communicator);
    }
  }

 private:
  mutable at::cuda::CUDAEvent ready, completed;
};

}  // namespace deepmd
