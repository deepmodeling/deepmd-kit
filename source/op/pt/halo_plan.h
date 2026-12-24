// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAGuard.h>

#include <map>
#include <mutex>
#include <utility>

#include "border_exchange.h"
#include "communicator.h"

namespace deepmd {

/// Compute branches and halo transfers have independent dependencies. Each
/// device keeps a stable stream for each role so the CUDA caching allocator
/// can reuse storage across evaluations and plan generations.
struct SideStreams {
  c10::cuda::CUDAStream compute, halo;

  explicit SideStreams(c10::DeviceIndex device)
      : compute(at::cuda::getStreamFromPool(true, device)),
        halo(at::cuda::getStreamFromPool(true, device)) {
    if (halo == compute) {
      halo = at::cuda::getStreamFromPool(false, device);
    }
  }
};

inline SideStreams side_streams(c10::DeviceIndex device) {
  static std::mutex mutex;
  static std::map<c10::DeviceIndex, SideStreams> streams;
  const std::lock_guard<std::mutex> lock(mutex);
  return streams.try_emplace(device, device).first->second;
}

inline c10::cuda::CUDAStream side_stream(c10::DeviceIndex device) {
  return side_streams(device).compute;
}

inline c10::cuda::CUDAStream halo_comm_stream(c10::DeviceIndex device) {
  return side_streams(device).halo;
}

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

  /// The caller keeps all fields live until end(). Device transports can
  /// start immediately. MPI waits for packing on the host, so its submission
  /// follows the launch of the independent work between begin() and end().
  void begin(BorderFields rows, bool reverse) const {
    if (!swaps.defined() || !swaps.numel()) {
      return;
    }
    ready.record(at::cuda::getCurrentCUDAStream(send_nodes.get_device()));
    deferred = border_waits_on_host(swaps, communicator);
    if (deferred) {
      pending = rows;
      accumulate_pending = reverse;
    } else {
      submit(rows, reverse);
    }
  }

  void end() const {
    if (!swaps.defined() || !swaps.numel()) {
      return;
    }
    if (deferred) {
      submit(pending, accumulate_pending);
    }
    completed.block(at::cuda::getCurrentCUDAStream(send_nodes.get_device()));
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
  mutable BorderFields pending{};
  mutable bool deferred = false;
  mutable bool accumulate_pending = false;

  void submit(BorderFields rows, bool reverse) const {
    const auto stream = halo_comm_stream(send_nodes.get_device());
    ready.block(stream);
    const c10::cuda::CUDAStreamGuard guard(stream);
    border_exchange(rows, send_nodes, swaps, communicator, reverse);
    completed.record(stream);
  }
};

}  // namespace deepmd
