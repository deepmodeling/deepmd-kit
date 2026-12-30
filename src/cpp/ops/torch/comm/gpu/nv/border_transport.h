// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/cuda/CUDAContext.h>
#include <nccl.h>

#include <algorithm>
#include <array>
#include <memory>
#include <optional>
#include <set>
#include <tuple>
#include <vector>

#include "comm/border_exchange.h"
#include "workspace/gpu/nv/branch.h"

#if NCCL_VERSION_CODE >= 22300 && defined(__linux__) && CUDART_VERSION >= 12050
#define DEEPMD_NCCL_REGISTRATION
#if defined(__GNUC__)
#pragma weak ncclMemAlloc
#pragma weak ncclMemFree
#pragma weak ncclCommRegister
#pragma weak ncclCommDeregister
#endif
#endif
#ifdef DEEPMD_NCCL_REGISTRATION
#include "comm/gpu/nv/border_ipc.h"
#endif

namespace deepmd::border {

using Count = std::int64_t;
using Tensor = at::Tensor;

struct Plan;
struct Partition;
struct Group;
struct Buffers;

#ifdef DEEPMD_NCCL_REGISTRATION
// Opposite directions can use different peers at the same swap index.
// Each direction owns two 32-bit signals for the credit and completion.
constexpr Count kSignalBytes = 4 * sizeof(std::uint32_t);

// Local registration and graph registration can both cache a peer mapping
// by virtual address. The mapping must name the same physical allocation
// for the lifetime of the communicator, across all of its captured graphs.
struct RegisteredPackets {
  void* data = nullptr;
  void* registration = nullptr;
  Count bytes = 0;
  Count row_bytes = 0;
  Count slots = 0;
  Count extent = 0;

  bool allocate(int device, Count rows, Count width, Count swaps) {
    if (!ncclMemAlloc || !ncclMemFree) {
      return false;
    }
    slots = std::max<Count>(16, swaps);
    if (!rows) {
      return true;
    }
    // Both signal arrays and packet halves fit under the registration
    // allowance. Preserve the same amount of free memory for graph setup.
    const Count unit = border_ipc::allocation_granularity(device);
    constexpr Count alignment = 256;
    const Count control = kSignalBytes * slots;
    std::size_t free, total;
    if (!unit || cudaMemGetInfo(&free, &total) != cudaSuccess ||
        free <= total / 20) {
      return false;
    }
    const Count budget = std::min(free - total / 20, total / 20);
    const Count usable = budget / unit * unit - control;
    const Count max_rows = usable / (2 * alignment) * alignment / width;
    if (rows > max_rows) {
      return false;
    }
    // Provide 25% headroom for changes in border population whenever the
    // allowance admits it. Otherwise reserve only the required rows.
    const Count extra = (rows + 3) / 4;
    if (extra <= max_rows - rows) {
      rows += extra;
    }
    const Count slab = (rows * width + alignment - 1) / alignment * alignment;
    extent = (2 * slab + control + unit - 1) / unit * unit;
    bytes = (extent - control) / (2 * alignment) * alignment;
    void* address = nullptr;
    if (ncclMemAlloc(&address, extent) != ncclSuccess) {
      return false;
    }
    if (!border_ipc::supports_registration(address)) {
      ncclMemFree(address);
      return false;
    }
    data = address;
    return true;
  }
};

// Independent peers use disjoint packet ranges. A dedicated stream lets
// NCCL progress while the halo stream processes the local copy handshakes.
struct NetworkBranch {
  explicit NetworkBranch(c10::DeviceIndex device) : stream(device) {
    // Allocate both events during collective preparation, before any traffic.
    packed.record(stream.get());
    complete.record(stream.get());
  }

  ExecutionStream stream;
  at::cuda::CUDAEvent packed, complete;
};
#endif

/// A collective generation may share its transport with the next generation.
/// Only the enclosing model owns these references, including during replay.
struct Transport {
  explicit Transport(int device) : device(device) {}

  ncclComm_t handle = nullptr;
  const int device;

  void exchange_rows(const Partition& partition,
                     const double* send,
                     double* receive,
                     const Count* offsets,
                     Count width,
                     RowExchange direction) const;
  void sum(const double* local, double* total, Count count) const;

#ifdef DEEPMD_NCCL_REGISTRATION
  RegisteredPackets packets;
  border_ipc::Links links;
  std::optional<NetworkBranch> network;

  bool activate(Plan& plan);
  void prepare_links(Plan& plan, bool fresh);
  bool prepare_routes(Plan& plan);
#endif
  ~Transport() {
    if (handle) {
#ifdef DEEPMD_NCCL_REGISTRATION
      const CleanupDeviceGuard guard(device);
      if (!links.peers.empty()) {
        cudaStreamSynchronize(links.stream);
        links.peers.clear();
      }
      if (packets.registration) {
        ncclCommDeregister(handle, packets.registration);
      }
#endif
      ncclCommDestroy(handle);
#ifdef DEEPMD_NCCL_REGISTRATION
      if (packets.data) {
        ncclMemFree(packets.data);
      }
#endif
    }
  }
};

#ifdef DEEPMD_NCCL_REGISTRATION
// A generation borrows the registered packet halves from its transport.
// The minimum row capacity is negotiated across the entire partition.
struct PacketRegistration {
  Tensor send, receive;
  Count limit = 0;
  bool enabled = false;

  void bind(const RegisteredPackets& packets,
            const at::Device& device,
            Count capacity) {
    limit = capacity;
    if (!packets.data) {
      return;
    }
    auto options = at::TensorOptions().device(device).dtype(at::kByte);
    auto* data = static_cast<char*>(packets.data);
    send = at::from_blob(data, {packets.bytes}, options);
    receive = at::from_blob(data + packets.bytes, {packets.bytes}, options);
    enabled = true;
  }

  bool accepts(Count width) const { return enabled && width <= limit; }
};
#endif

#ifdef DEEPMD_NCCL_REGISTRATION
// The same endpoint may occur in several swaps. Keep its direction and
// group position, including the exact NCCL count since it can affect the
// selected channels. Local copies support arbitrary in-capacity lengths.
struct Route {
  int group;
  int swap;
  int peer;
  int network_rows;
  bool receive;

  bool operator==(const Route& other) const {
    return group == other.group && swap == other.swap && peer == other.peer &&
           network_rows == other.network_rows && receive == other.receive;
  }
};

using PacketFormat =
    std::tuple<at::ScalarType, bool, std::array<Count, kBorderFieldCount>>;

struct Warmup {
  std::optional<Count> gathered_rows;
  std::vector<Route> routes;
  std::set<PacketFormat> completed;
};
#endif

std::shared_ptr<Transport> create_transport(const Partition& partition,
                                            int device);
void reuse_transport(Plan& plan, const Plan* prior);

template <class T>
void nccl_exchange(const Plan& plan,
                   const Group& group,
                   BorderRows<T> rows,
                   const Buffers& buffers,
                   bool reverse);

#ifdef DEEPMD_NCCL_REGISTRATION
template <class T>
void record_packet(Plan& plan, BorderRows<T> rows, Count width, bool reverse);
#endif

}  // namespace deepmd::border
