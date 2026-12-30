// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

#include "border_exchange.h"
#include "canonical_profile.h"
#include "communicator.h"
#ifdef DEEPMD_TORCH_HAS_CUDA
#include "workspace/gpu/nv/branch.h"
#endif
#ifdef DEEPMD_HAS_NCCL
#include "gpu/nv/border_transport.h"
#endif

namespace deepmd {
#ifdef DEEPMD_TORCH_HAS_CUDA
template <typename T>
void exchange_rows_cuda(BorderRows<T> source,
                        const int* gather,
                        BorderRows<T> target,
                        const int* scatter,
                        const int* order,
                        int count,
                        bool add,
                        cudaStream_t stream);
#endif

namespace border {

using Tensor = at::Tensor;
using Count = std::int64_t;

struct Partition {
  int rank = 0;
  int size = 1;
#ifdef USE_MPI
  MPI_Comm comm = MPI_COMM_NULL;
#endif

  explicit Partition(const Tensor& communicator) {
#ifdef USE_MPI
    const auto address = communicator_address(communicator, "border_exchange");
    if (address != 0) {
      comm = communicator_from_address(address, "border_exchange");
      if (comm != MPI_COMM_NULL) {
        MPI_Comm_rank(comm, &rank);
        MPI_Comm_size(comm, &size);
      }
    }
#else
    // A single-process program can still supply a communicator for self
    // swaps. The partner check rejects any nonlocal messages.
    communicator_address(communicator, "border_exchange");
#endif
  }
};

// CUDA-aware MPI can import a local allocation through a CUDA device
// ordinal. A rank-specific visibility mask can hide that device, even
// when an explicit virtual memory mapping between the same GPUs works.
struct Placement {
  int local_ranks = 1;
  bool distinct = false;
  bool visible = true;

#ifdef USE_MPI
  void discover(const Partition& partition, const at::Device& device) {
    using Id = std::array<char, 16>;
    std::vector<Id> visible_devices;
    Id mine{};
    prepare_collectively(partition, [&] {
#ifdef DEEPMD_TORCH_HAS_CUDA
      if (device.is_cuda()) {
        int n = 0;
        C10_CUDA_CHECK(cudaGetDeviceCount(&n));
        visible_devices.resize(n);
        for (int i = 0; i < n; ++i) {
          cudaDeviceProp properties{};
          C10_CUDA_CHECK(cudaGetDeviceProperties(&properties, i));
          static_assert(sizeof(properties.uuid) == sizeof(Id));
          std::memcpy(visible_devices[i].data(), &properties.uuid, sizeof(Id));
        }
        mine = visible_devices.at(device.index());
      }
#endif
    });
    MPI_Comm local;
    MPI_Comm_split_type(partition.comm, MPI_COMM_TYPE_SHARED, partition.rank,
                        MPI_INFO_NULL, &local);
    MPI_Comm_size(local, &local_ranks);
    std::vector<Id> ids(local_ranks);
    MPI_Allgather(mine.data(), sizeof(Id), MPI_BYTE, ids.data(), sizeof(Id),
                  MPI_BYTE, local);
    MPI_Comm_free(&local);
    std::sort(ids.begin(), ids.end());
    std::sort(visible_devices.begin(), visible_devices.end());
    const bool unique = std::adjacent_find(ids.begin(), ids.end()) == ids.end();
    int status[] = {
        unique, std::includes(visible_devices.begin(), visible_devices.end(),
                              ids.begin(), ids.end())};
    MPI_Allreduce(MPI_IN_PLACE, status, 2, MPI_INT, MPI_LAND, partition.comm);
    distinct = status[0];
    visible = status[1];
  }
#endif
};

/// One side of a swap. Omitted indices denote a contiguous range of rows.
struct Side {
  int peer;
  int count;
  int first;
  Tensor indices;
  Count slot = 0;
#ifdef DEEPMD_NCCL_REGISTRATION
  Count remote_slot = 0;
  std::uintptr_t peer_receive = 0;
  std::uintptr_t peer_signals = 0;
#endif

  // A small packet can use the gather kernel itself for the peer write.
  // Bulk traffic uses the copy engine so packing can precede the credit.
  bool pack_at_peer(Count stride) const {
#ifdef DEEPMD_NCCL_REGISTRATION
    constexpr Count limit = 512 * 1024;
    return stride && peer_receive && count * stride <= limit;
#else
    return false;
#endif
  }
};

struct Swap {
  Side send, receive;
  bool self;
  Tensor reverse_order;

  const Side& outbound(bool reverse) const { return reverse ? receive : send; }
  const Side& inbound(bool reverse) const { return reverse ? send : receive; }
};

/// An interval of swaps that can run together in either direction.
struct Group {
  int begin;
  int end;
  Count sent = 0;
  Count received = 0;
#ifdef DEEPMD_NCCL_REGISTRATION
  bool local = false;
  bool remote = false;
#endif
};

struct Buffers {
  Tensor send, receive;
  Tensor staged_send, staged_receive;
  // Zero selects local packing for MPI and for unregistered packets.
  Count peer_stride = 0;
};

/// Eager CUDA-aware MPI can cache an IPC mapping for a whole CUDA allocation.
/// A suballocation from the Torch pool may return to a different physical
/// allocation after graph capture empties that pool. Keep a dedicated slab
/// across plan rebuilds, even when an intervening plan has no traffic.
struct PacketWorkspace {
  std::mutex mutex;
#if defined(USE_MPI) && defined(DEEPMD_TORCH_HAS_CUDA)
  bool direct = false;
  Tensor slab;

  bool bind(const at::Device& device, Count bytes, Buffers& storage) {
    if (!slab.defined() || slab.numel() / 2 < bytes) {
      // A tensor caller may capture NCCL on its first submission. Only
      // eager MPI needs a private allocation. A captured first use takes
      // its storage from the graph's allocator.
      cudaStreamCaptureStatus status;
      C10_CUDA_CHECK(
          cudaStreamIsCapturing(at::cuda::getCurrentCUDAStream(), &status));
      if (status == cudaStreamCaptureStatusActive) {
        return false;
      }
      // Round growth to whole MiB per half. The old allocation remains
      // live until the replacement has a distinct address and all graphs
      // holding the old storage have retired.
      constexpr Count quantum = 1 << 20;
      TORCH_CHECK(bytes <= std::numeric_limits<Count>::max() / 2 - quantum,
                  "border_exchange: MPI packet storage exceeds address space");
      const Count size = 2 * ((bytes + quantum - 1) / quantum) * quantum;
      void* data = nullptr;
      C10_CUDA_CHECK(cudaMalloc(&data, size));
      const auto options = at::TensorOptions().device(device).dtype(at::kByte);
      auto release = [device](void* ptr) noexcept {
        const CleanupDeviceGuard guard(device.index());
        cudaFree(ptr);
      };
      slab = at::from_blob(data, {size}, release, options);
      if (canonical_profiling()) {
        canonical_profile(device.index())
            << "event=mpi_buffer bytes=" << size << '\n';
      }
    }
    if (!storage.send.defined() || storage.send.data_ptr() != slab.data_ptr()) {
      const auto half = slab.numel() / 2;
      storage.send = slab.narrow(0, 0, half);
      storage.receive = slab.narrow(0, half, half);
    }
    return true;
  }
#endif
};

/// Each direction uses one allocation for all widths and both precisions.
/// A capture can outlive a later request for a larger packet, so keep each
/// captured address until the enclosing plan retires all of its graphs.
struct BufferPool {
  std::shared_ptr<PacketWorkspace> workspace;
  Buffers storage;
  Count peak = 0;
#ifdef DEEPMD_NCCL_REGISTRATION
  PacketRegistration registration;
#endif
#ifdef USE_MPI
  std::vector<MPI_Request> requests;
#endif
#ifdef DEEPMD_TORCH_HAS_CUDA
  std::vector<Tensor> captured;
  at::cuda::CUDAEvent ready, completed;
#endif

  void reserve(const at::Device& device,
               Count capacity,
               Count row_bytes,
               bool staged) {
    TORCH_CHECK(row_bytes > 0 &&
                    capacity <= std::numeric_limits<Count>::max() / row_bytes,
                "border_exchange: packet exceeds the addressable extent");
    peak = std::max(peak, row_bytes);
    if (!capacity) {
      return;
    }
    const Count bytes = capacity * row_bytes;
    const auto options = at::TensorOptions().device(device).dtype(at::kByte);
    if (staged && (!storage.staged_send.defined() ||
                   storage.staged_send.numel() < bytes)) {
      auto pinned = options.device(at::kCPU).pinned_memory(true);
      auto send = at::empty({bytes}, pinned);
      storage.staged_receive = at::empty({bytes}, pinned);
      storage.staged_send = std::move(send);
    }
#ifdef DEEPMD_NCCL_REGISTRATION
    if (registration.accepts(row_bytes)) {
      return;
    }
#endif
#if defined(USE_MPI) && defined(DEEPMD_TORCH_HAS_CUDA)
    if (workspace && workspace->direct &&
        workspace->bind(device, bytes, storage)) {
      return;
    }
#endif
    if (!storage.send.defined() || storage.send.numel() < bytes) {
      auto send = at::empty({bytes}, options);
      storage.receive = at::empty({bytes}, options);
      storage.send = std::move(send);
    }
  }

  Buffers view(const at::Device& device,
               at::ScalarType dtype,
               Count capacity,
               Count width,
               bool staged) {
    const Count row_bytes = width * c10::elementSize(dtype);
    reserve(device, capacity, row_bytes, staged);
    const Count bytes = capacity * row_bytes;
    auto rows = [&](const Tensor& buffer) {
      return buffer.narrow(0, 0, bytes).view(dtype).view({capacity, width});
    };
    Buffers result;
    if (staged) {
      result.staged_send = rows(storage.staged_send);
      result.staged_receive = rows(storage.staged_receive);
    }
#ifdef DEEPMD_NCCL_REGISTRATION
    if (registration.accepts(row_bytes)) {
      result.send = rows(registration.send);
      result.receive = rows(registration.receive);
      return result;
    }
#endif
#ifdef DEEPMD_TORCH_HAS_CUDA
    if (device.is_cuda() &&
        (captured.empty() || !captured.back().is_same(storage.receive))) {
      cudaStreamCaptureStatus status;
      C10_CUDA_CHECK(
          cudaStreamIsCapturing(at::cuda::getCurrentCUDAStream(), &status));
      if (status == cudaStreamCaptureStatusActive) {
        captured.push_back(storage.send);
        captured.push_back(storage.receive);
      }
    }
#endif
    result.send = rows(storage.send);
    result.receive = rows(storage.receive);
    return result;
  }
};

/// The CPU swap tensor owns the compiled schedule via its storage context.
/// Thus a tensor alias passed through AOTInductor keeps the plan alive, and
/// an unrelated table at a recycled address cannot inherit its state.
struct Plan {
  // Only a collective plan can prove mutual device visibility and retain
  // the MPI allocation across submissions. Other ranks may skip this call.
  Plan(const Tensor& communicator, const at::Device& device)
      : partition(communicator),
        device(device),
        staged(partition.size > 1 && device.is_cuda()) {}

  Partition partition;
  at::Device device;
  Tensor table;
  Tensor overwritten;
  Tensor row_order;
  int inner_rows = -1;
  Count nodes = 0;
  Count owned = 0;
  std::vector<Swap> swaps;
  std::vector<Group> groups;
  Count max_sent = 0;
  Count max_received = 0;
  Count capacity() const { return std::max(max_sent, max_received); }
  bool staged = false;
  bool fixed_domain = false;
  Placement placement;
#ifdef DEEPMD_TORCH_HAS_CUDA
  // The channel outlives both the packets and their peer signals.
  std::shared_ptr<ExecutionStream> channel;
#endif
#ifdef DEEPMD_HAS_NCCL
  std::shared_ptr<Transport> transport;
  bool can_activate = false;
  std::atomic<bool> use_nccl{false};
#endif
#ifdef DEEPMD_NCCL_REGISTRATION
  std::set<PacketFormat> requested;
  Warmup warmup;
#endif
  BufferPool pool;
};

template <class T>
struct RowSpan {
  BorderRows<T> rows;
  const int* indices;
};

template <class T>
RowSpan<T> nodes(BorderRows<T> rows, const Side& side) {
  if (side.indices.defined()) {
    return {rows, side.indices.data_ptr<int>()};
  }
  for (auto& field : rows.fields) {
    if (field.width) {
      field.data += side.first * field.width;
    }
  }
  return {rows, nullptr};
}

/// A swap transmits a single contiguous packet. Laying out complete fields
/// consecutively retains their native row strides and needs no wire padding.
template <class T>
RowSpan<T> packet(BorderRows<T> rows, T* data, int count) {
  for (auto& field : rows.fields) {
    field.data = data;
    data += count * field.width;
  }
  return {rows, nullptr};
}

template <class T>
RowSpan<T> packet(BorderRows<T> rows, const Tensor& buffer, const Side& side) {
  auto* data = buffer.data_ptr<T>() + side.slot * buffer.size(1);
  return packet(rows, data, side.count);
}

/// Source and target rows are disjoint, including in-place self swaps.
template <class T>
void transfer(const Plan& plan,
              RowSpan<T> source,
              RowSpan<T> target,
              const Swap& swap,
              int count,
              bool add) {
#ifdef DEEPMD_TORCH_HAS_CUDA
  if (plan.device.is_cuda()) {
    const auto* order = add && swap.reverse_order.defined()
                            ? swap.reverse_order.data_ptr<int>()
                            : nullptr;
    exchange_rows_cuda(source.rows, source.indices, target.rows, target.indices,
                       order, count, add, at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
#endif
  for (int i = 0; i < count; ++i) {
    const int src = source.indices ? source.indices[i] : i;
    const int dst = target.indices ? target.indices[i] : i;
    for (int f = 0; f < kBorderFieldCount; ++f) {
      const Count width = source.rows.fields[f].width;
      if (!width) {
        continue;
      }
      const auto* from = source.rows.fields[f].data + src * width;
      auto* to = target.rows.fields[f].data + dst * width;
      if (add) {
        for (Count k = 0; k < width; ++k) {
          to[k] += from[k];
        }
      } else {
        std::copy_n(from, width, to);
      }
    }
  }
}

}  // namespace border
}  // namespace deepmd
