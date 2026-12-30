// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Border exchange of a domain-decomposed system (contract in
// border_exchange.h).

#include "border_exchange.h"

#ifdef DEEPMD_TORCH_HAS_CUDA
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include "comm/gpu/nv/halo_plan.h"
#include "cuda_execution_stream.h"
#endif
#ifdef DEEPMD_HAS_NCCL
#include <nccl.h>
#if NCCL_VERSION_CODE >= 22300 && defined(__linux__) && CUDART_VERSION >= 12050
#define DEEPMD_NCCL_REGISTRATION
#if defined(__GNUC__)
#pragma weak ncclMemAlloc
#pragma weak ncclMemFree
#pragma weak ncclCommRegister
#pragma weak ncclCommDeregister
#endif
#endif
#endif
#include <ATen/ops/_assert_async.h>
#include <c10/util/Exception.h>
#include <torch/library.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <tuple>
#include <vector>

#include "canonical_binding.h"
#include "canonical_profile.h"
#include "communicator.h"

#ifdef DEEPMD_NCCL_REGISTRATION
#include "comm/gpu/nv/border_ipc.h"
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

namespace {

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
    if (communicator_address(communicator, "border_exchange") != 0) {
      comm = communicator_handle(communicator, "border_exchange");
      MPI_Comm_rank(comm, &rank);
      MPI_Comm_size(comm, &size);
    }
#else
    // A single-process program can still supply a communicator for self
    // swaps. The partner check rejects any nonlocal messages.
    communicator_address(communicator, "border_exchange");
#endif
  }
};

/// Every participant must finish local work before any peer starts a
/// matching communication. Propagate a local failure to the whole partition
/// and preserve its diagnostic on the rank where it originated.
template <class Local>
void prepare_collectively(const Partition& partition, Local local) {
#ifdef USE_MPI
  if (partition.size > 1) {
    std::exception_ptr failure;
    try {
      local();
    } catch (const std::exception&) {
      failure = std::current_exception();
    }
    int failed = failure ? partition.rank : partition.size;
    MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MIN, partition.comm);
    if (failure) {
      std::rethrow_exception(failure);
    }
    TORCH_CHECK(failed == partition.size,
                "prepare_border_exchange failed on partition rank ", failed);
    return;
  }
#endif
  local();
}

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

#ifdef DEEPMD_HAS_NCCL
void check_nccl(ncclResult_t result) {
  TORCH_CHECK(result == ncclSuccess,
              "border_exchange: ", ncclGetErrorString(result));
}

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
  ncclComm_t handle = nullptr;
#ifdef DEEPMD_NCCL_REGISTRATION
  RegisteredPackets packets;
  int device = -1;
  border_ipc::Links links;
  std::optional<NetworkBranch> network;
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

std::shared_ptr<Transport> create_transport(const Partition& partition,
                                            int device) {
  std::shared_ptr<Transport> transport;
  prepare_collectively(partition, [&] {
    transport = std::make_shared<Transport>();
#ifdef DEEPMD_NCCL_REGISTRATION
    transport->device = device;
#endif
  });
  ncclUniqueId id{};
  int status = partition.rank == 0 ? ncclGetUniqueId(&id) : ncclSuccess;
  MPI_Bcast(&status, 1, MPI_INT, 0, partition.comm);
  if (status == ncclSuccess) {
    MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, partition.comm);
    status = ncclCommInitRank(&transport->handle, partition.size, id,
                              partition.rank);
    MPI_Allreduce(MPI_IN_PLACE, &status, 1, MPI_INT, MPI_MAX, partition.comm);
  }
  if (status != ncclSuccess) {
    if (transport->handle) {
      ncclCommAbort(transport->handle);
      transport->handle = nullptr;
    }
    if (partition.rank == 0) {
      TORCH_WARN_ONCE("NCCL border initialization failed: ",
                      ncclGetErrorString(static_cast<ncclResult_t>(status)),
                      ". The partition uses MPI. Check NCCL_NET and the "
                      "available network adapters with NCCL_DEBUG=INFO.");
    }
    return nullptr;
  }
  return transport;
}
#endif

/// One side of a swap. Omitted indices denote a contiguous range of rows.
struct Side {
  int peer;
  int count;
  int first;
  Tensor indices;
  Count slot = 0;
  Count remote_slot = 0;
  std::uintptr_t peer_receive = 0;
  std::uintptr_t peer_signals = 0;

  // A small packet can use the gather kernel itself for the peer write.
  // Bulk traffic uses the copy engine so packing can precede the credit.
  bool pack_at_peer(Count stride) const {
    constexpr Count limit = 512 * 1024;
    return stride && peer_receive && count * stride <= limit;
  }
};

struct Swap {
  Side send, receive;
  bool self;
  Tensor reverse_order;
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
  Tensor registered_send, registered_receive;
  Count registered_width = 0;
  bool use_registration = false;

  void bind(const RegisteredPackets& packets, const at::Device& device) {
    if (!packets.data) {
      return;
    }
    auto options = at::TensorOptions().device(device).dtype(at::kByte);
    auto* data = static_cast<char*>(packets.data);
    registered_send = at::from_blob(data, {packets.bytes}, options);
    registered_receive =
        at::from_blob(data + packets.bytes, {packets.bytes}, options);
    registered_width = packets.row_bytes;
    use_registration = true;
  }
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
    if (use_registration && row_bytes <= registered_width) {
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
    if (use_registration && row_bytes <= registered_width) {
      result.send = rows(registered_send);
      result.receive = rows(registered_receive);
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

void delete_plan(void* plan) { delete static_cast<Plan*>(plan); }

Plan* prepared(const Tensor& swaps) {
  auto* plan = swaps.storage().data_ptr().cast_context<Plan>(delete_plan);
  TORCH_CHECK(!plan || (plan->table.sizes() == swaps.sizes() &&
                        plan->table.data_ptr() == swaps.data_ptr()),
              "border_exchange: a prepared table must be used in full");
  return plan;
}

#ifdef DEEPMD_NCCL_REGISTRATION
void prepare_links(Plan& plan, bool fresh) {
  auto& transport = *plan.transport;
  auto& links = transport.links;
  auto& packets = transport.packets;
  const auto& partition = plan.partition;
  if (fresh) {
    std::vector<border_ipc::Endpoint> hosts;
    prepare_collectively(partition, [&] {
      hosts.resize(plan.placement.local_ranks);
      for (const auto& swap : plan.swaps) {
        for (const auto* side : {&swap.send, &swap.receive}) {
          if (!swap.self && side->peer >= 0 && side->peer < partition.size &&
              side->peer != partition.rank) {
            links.peers.try_emplace(side->peer);
          }
        }
      }
      if (packets.data) {
        auto* flags = static_cast<char*>(packets.data) + 2 * packets.bytes;
        auto stream = plan.channel->get();
        links.stream = stream;
        C10_CUDA_CHECK(
            cudaMemsetAsync(flags, 0, kSignalBytes * packets.slots, stream));
        stream.synchronize();
      }
    });
    links.prepare(partition.comm, partition.rank, plan.device.index(),
                  packets.data, packets.bytes, packets.extent, hosts);
  }
  if (links.peers.empty()) {
    return;
  }
  // Each side's receive offset belongs to the peer's group layout, which
  // can have different preceding messages even for a symmetric swap.
  auto attach = [&](Side& side) {
    const auto peer = links.peers.find(side.peer);
    if (side.count && peer != links.peers.end()) {
      side.peer_receive = peer->second.receive;
      side.peer_signals = peer->second.signals;
    }
    return side.peer_receive ? side.peer : MPI_PROC_NULL;
  };
  for (auto& swap : plan.swaps) {
    auto& send = swap.send;
    auto& recv = swap.receive;
    const int dst = attach(send);
    const int src = attach(recv);
    if (dst == MPI_PROC_NULL && src == MPI_PROC_NULL) {
      continue;
    }
    MPI_Sendrecv(&recv.slot, 1, MPI_INT64_T, src, 0x4452, &send.remote_slot, 1,
                 MPI_INT64_T, dst, 0x4452, partition.comm, MPI_STATUS_IGNORE);
    MPI_Sendrecv(&send.slot, 1, MPI_INT64_T, dst, 0x4453, &recv.remote_slot, 1,
                 MPI_INT64_T, src, 0x4453, partition.comm, MPI_STATUS_IGNORE);
  }
}

// A plan imports warmup evidence only from its own transport. Changing a
// peer, direction, group or network packet size invalidates that evidence.
bool prepare_routes(Plan& plan) {
  std::vector<Route> routes;
  for (auto& group : plan.groups) {
    group.local = group.remote = false;
    for (int i = group.begin; i < group.end; ++i) {
      const auto& swap = plan.swaps[i];
      if (swap.self) {
        continue;
      }
      for (bool receive : {false, true}) {
        const auto& side = receive ? swap.receive : swap.send;
        if (!side.count) {
          continue;
        }
        const bool mapped = side.peer_signals != 0;
        group.local |= mapped;
        group.remote |= !mapped;
        routes.push_back(
            {group.begin, i, side.peer, mapped ? 0 : side.count, receive});
      }
    }
    if (group.local && group.remote && !plan.transport->network) {
      plan.transport->network.emplace(plan.device.index());
    }
  }
  auto& warm = plan.warmup;
  if (warm.routes != routes) {
    warm.routes = std::move(routes);
    warm.completed.clear();
  }
  return !plan.capacity() ||
         (!plan.requested.empty() &&
          std::includes(warm.completed.begin(), warm.completed.end(),
                        plan.requested.begin(), plan.requested.end()));
}

/// The first collective activation follows eager sizing. Use the same
/// registration decision for every peer, including ranks with zero traffic.
bool activate(Plan& plan) {
  auto& transport = *plan.transport;
  auto& packets = transport.packets;
  auto& pool = plan.pool;
  Count width = pool.peak;
  MPI_Allreduce(MPI_IN_PLACE, &width, 1, MPI_INT64_T, MPI_MAX,
                plan.partition.comm);
  if (!width) {
    return false;
  }
  const c10::cuda::CUDAGuard guard(plan.device);
  const auto rows = plan.capacity();
  const bool fresh = !packets.row_bytes;
  const bool available = !fresh || packets.allocate(transport.device, rows,
                                                    width, plan.swaps.size());
  Count limit = rows ? packets.bytes / rows : std::numeric_limits<Count>::max();
  if (!available) {
    limit = 0;
  }
  MPI_Allreduce(MPI_IN_PLACE, &limit, 1, MPI_INT64_T, MPI_MIN,
                plan.partition.comm);
  if (limit < width) {
    if (fresh && packets.data) {
      ncclMemFree(packets.data);
      packets = {};
    }
    return false;
  }
  if (fresh) {
    // Network registration is optional. A retained local allocation can
    // back peer copies even when a network adapter cannot register it.
    int registered =
        !packets.data ||
        (ncclCommRegister && ncclCommDeregister &&
         ncclCommRegister(transport.handle, packets.data, packets.extent,
                          &packets.registration) == ncclSuccess &&
         packets.registration);
    MPI_Allreduce(MPI_IN_PLACE, &registered, 1, MPI_INT, MPI_LAND,
                  plan.partition.comm);
    if (!registered && packets.registration) {
      ncclCommDeregister(transport.handle, packets.registration);
      packets.registration = nullptr;
    }
  }
  packets.row_bytes = width;
  prepare_collectively(plan.partition, [&] {
    pool.bind(packets, plan.device);
    pool.registered_width = limit;
    if (plan.staged) {
      pool.storage.send.reset();
      pool.storage.receive.reset();
    }
  });
  prepare_links(plan, fresh);
  bool warm = false;
  prepare_collectively(plan.partition, [&] { warm = prepare_routes(plan); });
  if (canonical_profiling()) {
    auto log = canonical_profile(plan.device.index());
    log << "event=transport registered_bytes="
        << (packets.registration ? packets.extent : 0)
        << " packet_bytes=" << packets.extent;
    const auto mixed = std::count_if(
        plan.groups.begin(), plan.groups.end(),
        [](const Group& group) { return group.local && group.remote; });
    // Each distinct swap, format and direction contributes once.
    Count direct = 0;
    for (const auto& [dtype, reverse, fields] : plan.requested) {
      const Count stride =
          (fields[0] + fields[1] + fields[2]) * c10::elementSize(dtype);
      for (const auto& swap : plan.swaps) {
        direct += (reverse ? swap.receive : swap.send).pack_at_peer(stride);
      }
    }
    log << " ipc_peers=" << transport.links.peers.size()
        << " mixed_groups=" << mixed << " direct_packs=" << direct;
    log << '\n';
  }
  // A change in any rank's owner count can switch the global exchange
  // between an equal gather and point-to-point packets. The activation
  // vote combines this local comparison over the whole partition.
  const auto gathered = plan.warmup.gathered_rows;
  return !fresh && warm && (!gathered || *gathered == plan.owned);
}
#endif

/// The execution epoch selects the same backend on all ranks after draining
/// the previous stream. Both transports share the validated swap schedule.
void select_border_transport(const Tensor& swaps, bool use_nccl, bool settled) {
  auto* plan = prepared(swaps);
  TORCH_CHECK(plan, "select_border_transport requires a prepared border plan");
  const std::lock_guard<std::mutex> lock(plan->pool.workspace->mutex);
#ifdef DEEPMD_HAS_NCCL
  TORCH_CHECK(!use_nccl || plan->transport,
              "the border plan has no NCCL communicator");
  plan->use_nccl = use_nccl;
  plan->staged = !use_nccl && plan->partition.size > 1 &&
                 plan->device.is_cuda() && !plan->pool.workspace->direct;
#ifdef DEEPMD_NCCL_REGISTRATION
  auto& pool = plan->pool;
  pool.use_registration = use_nccl || plan->staged;
#endif
  if (!settled || !plan->transport) {
    return;
  }
  if (use_nccl) {
#ifdef DEEPMD_NCCL_REGISTRATION
    if (pool.registered_width) {
      pool.storage = {};
    }
#endif
    return;
  }
  // The owner retires every graph before releasing the views, mappings
  // and communicator. A later probe acquires a new registration namespace.
#ifdef DEEPMD_NCCL_REGISTRATION
  pool.registered_send.reset();
  pool.registered_receive.reset();
  pool.registered_width = 0;
  plan->warmup = {};
  for (auto& swap : plan->swaps) {
    for (auto* side : {&swap.send, &swap.receive}) {
      side->peer_receive = side->peer_signals = 0;
    }
  }
#endif
  plan->transport.reset();
#else
  TORCH_CHECK(!use_nccl, "the border exchange was built without NCCL");
#endif
}

/// Only the collective replay owner performs this transition. Ordinary
/// point-to-point callers can change transports without a host collective.
Count activate_border_transport(const Tensor& swaps) {
#ifdef DEEPMD_HAS_NCCL
  auto* plan = prepared(swaps);
  TORCH_CHECK(plan && plan->can_activate,
              "activate_border_transport requires an eligible partition");
  const c10::cuda::CUDAGuard guard(plan->device);
  int warm = 0;
  {
    const std::lock_guard<std::mutex> lock(plan->pool.workspace->mutex);
    if (!plan->transport) {
      plan->transport = create_transport(plan->partition, plan->device.index());
      if (!plan->transport) {
        return 0;
      }
    }
#ifdef DEEPMD_NCCL_REGISTRATION
    warm = activate(*plan);
    MPI_Allreduce(MPI_IN_PLACE, &warm, 1, MPI_INT, MPI_LAND,
                  plan->partition.comm);
#endif
  }
  select_border_transport(swaps, true, false);
  return warm ? 2 : 1;
#else
  return 0;
#endif
}

const int* swap_at(const Tensor& swaps, int index) {
  return swaps.data_ptr<int>() + static_cast<Count>(index) * kBorderSwapColumns;
}

Count validate(const Tensor& send_nodes,
               const Tensor& swaps,
               Count node_count,
               const char* op) {
  TORCH_CHECK(swaps.device().is_cpu() && swaps.scalar_type() == at::kInt &&
                  swaps.dim() == 2 && swaps.size(1) == kBorderSwapColumns &&
                  swaps.is_contiguous() &&
                  swaps.size(0) <= std::numeric_limits<int>::max(),
              op, ": expected contiguous int32 CPU swaps of shape (nswap, ",
              static_cast<int>(kBorderSwapColumns), ")");
  TORCH_CHECK(send_nodes.dim() == 1 && send_nodes.scalar_type() == at::kInt &&
                  send_nodes.is_contiguous(),
              op, ": the border send list must be a contiguous int32 vector");
  TORCH_CHECK(node_count >= 0 && node_count <= std::numeric_limits<int>::max(),
              op, ": invalid node count for int32 indexing: ", node_count);
  const Count owned =
      swaps.size(0) == 0 ? node_count : swap_at(swaps, 0)[kBorderFirstReceive];
  Count next = owned;
  Count sent = 0;
  for (int s = 0; s < swaps.size(0); ++s) {
    const int* row = swap_at(swaps, s);
    TORCH_CHECK(row[kBorderSendCount] >= 0 && row[kBorderReceiveCount] >= 0, op,
                ": swap ", s, " has a negative row count");
    TORCH_CHECK(row[kBorderFirstReceive] == next, op, ": swap ", s,
                " must receive starting at row ", next, ", got ",
                row[kBorderFirstReceive]);
    next += row[kBorderReceiveCount];
    sent += row[kBorderSendCount];
  }
  TORCH_CHECK(owned >= 0 && next == node_count, op,
              ": border swaps fill rows [", owned, ", ", next, ") of ",
              node_count, " rows");
  TORCH_CHECK(send_nodes.numel() >= sent, op, ": expected ", sent,
              " send indices, got ", send_nodes.numel());
  return owned;
}

void read_table(Plan& plan, const Tensor& send_nodes, const Tensor& swaps) {
  Count offset = 0;
  for (int s = 0; s < swaps.size(0); ++s) {
    const int* row = swap_at(swaps, s);
    const int dst = row[kBorderSendRank];
    const int src = row[kBorderReceiveRank];
    const int sent = row[kBorderSendCount];
    const int received = row[kBorderReceiveCount];
    const bool self = dst == plan.partition.rank && src == plan.partition.rank;
    TORCH_CHECK((!sent || (dst >= 0 && dst < plan.partition.size)) &&
                    (!received || (src >= 0 && src < plan.partition.size)),
                "border_exchange: invalid partners of swap ", s, " (", dst,
                ", ", src, ") for ", plan.partition.size, " ranks");
    TORCH_CHECK(!self || sent == received, "border_exchange: self swap ", s,
                " sends ", sent, " rows but receives ", received);
    plan.swaps.push_back({{dst, sent, 0, send_nodes.narrow(0, offset, sent)},
                          {src, received, row[kBorderFirstReceive], {}},
                          self});
    offset += sent;
  }
}

/// Propagate demand through the transpose of the brick communication. Each
/// swap transmits the demand of the original receive interval back to the
/// sender. Marking a source before visiting its own incoming swap preserves
/// intermediate images even on ranks with no local edges.
void prune(Plan& plan, std::vector<unsigned char>& needed) {
  for (auto it = plan.swaps.rbegin(); it != plan.swaps.rend(); ++it) {
    auto& s = *it;
    auto& send = s.send;
    auto& recv = s.receive;
    const auto* demand = needed.data() + recv.first;
    std::vector<unsigned char> keep(send.count);
    if (s.self) {
      std::copy_n(demand, send.count, keep.data());
    } else {
#ifdef USE_MPI
      MPI_Sendrecv(demand, recv.count, MPI_UNSIGNED_CHAR,
                   recv.count ? recv.peer : MPI_PROC_NULL, 0x4451, keep.data(),
                   send.count, MPI_UNSIGNED_CHAR,
                   send.count ? send.peer : MPI_PROC_NULL, 0x4451,
                   plan.partition.comm, MPI_STATUS_IGNORE);
#endif
    }
    auto* indices = send.indices.data_ptr<int>();
    int count = 0;
    for (int k = 0; k < send.count; ++k) {
      if (keep[k]) {
        const int node = indices[k];
        indices[count++] = node;
        needed[node] = 1;
      }
    }
    send.count = count;
    send.indices = send.indices.narrow(0, 0, count);
    if (std::count(demand, demand + recv.count, 1) != recv.count) {
      recv.indices = at::empty({recv.count}, send.indices.options());
      auto* rows = recv.indices.data_ptr<int>();
      count = 0;
      for (int k = 0; k < recv.count; ++k) {
        if (demand[k]) {
          rows[count++] = recv.first + k;
        }
      }
      recv.count = count;
      recv.indices = recv.indices.narrow(0, 0, count);
    }
  }
}

void schedule(Plan& plan, const std::vector<int>& dependencies) {
  // Four rows place every packet on a 16-byte boundary for either scalar
  // type at any width. The gaps are local and never enter a message count.
  const auto place = [](Side& side, Count& used) {
    if (side.count) {
      side.slot = (used + 3) / 4 * 4;
      used = side.slot + side.count;
    }
  };
  for (int i = 0; i < static_cast<int>(plan.swaps.size()); ++i) {
    if (i == 0 || dependencies[i] >= plan.groups.back().begin) {
      plan.groups.push_back({i, i});
    }
    auto& group = plan.groups.back();
    ++group.end;
    auto& swap = plan.swaps[i];
    if (!swap.self) {
      place(swap.send, group.sent);
      place(swap.receive, group.received);
      plan.max_sent = std::max(plan.max_sent, group.sent);
      plan.max_received = std::max(plan.max_received, group.received);
    }
  }
}

/// A stable permutation groups all contributions to a row without changing
/// their order. It also applies to the matching sparse receive list.
Tensor reverse_order(const Side& send) {
  return at::argsort(send.indices, /*stable=*/true, /*dim=*/0,
                     /*descending=*/false)
      .to(at::kInt);
}

/// Demand propagation marks every source that receives a reverse addition,
/// including forwarded images. The unmarked owned rows therefore satisfy
/// both the forward and reverse independence conditions for the entire plan.
void prepare_rows(Plan& plan, const std::vector<unsigned char>& needed) {
  if (plan.inner_rows < 0) {
    return;
  }
  const int inner = std::count(needed.begin(), needed.begin() + plan.owned, 0);
  plan.inner_rows = inner;
  // A small interior exposes little work to hide the transfer.
  constexpr int kMinInteriorPercent = 12;
  if (100 * Count(inner) < kMinInteriorPercent * plan.owned) {
    return;
  }
  plan.row_order = at::empty({plan.owned + 2}, plan.table.options());
  auto* order = plan.row_order.data_ptr<int>();
  order[0] = inner;
  order[1] = static_cast<int>(plan.owned) - inner;
  Count next[] = {2, 2 + Count(inner)};
  for (int i = 0; i < plan.owned; ++i) {
    order[next[needed[i]]++] = i;
  }
}

/// Group independent transfers using the union of dependencies over ranks.
/// Multiple swaps may read one row together. Their reverse updates execute
/// in descending swap order on the same stream after the group completes.
void prepare_groups(Plan& plan) {
  std::vector<int> dependencies(plan.swaps.size(), -1);
  std::vector<int> last(plan.nodes, -1);
  for (int i = 0; i < static_cast<int>(plan.swaps.size()); ++i) {
    auto& s = plan.swaps[i];
    const auto* sent = s.send.indices.data_ptr<int>();
    bool repeated = false;
    for (int k = 0; k < s.send.count; ++k) {
      int& prior = last[sent[k]];
      // Only the first send of a ghost depends on its incoming swap.
      // Every later send is in the same group or a subsequent one.
      if (prior >= 0 && sent[k] >= plan.swaps[prior].receive.first) {
        dependencies[i] = std::max(dependencies[i], prior);
      }
      repeated |= prior == i;
      prior = i;
    }
    auto& recv = s.receive;
    const int* indices =
        recv.indices.defined() ? recv.indices.data_ptr<int>() : nullptr;
    for (int k = 0; k < recv.count; ++k) {
      last[indices ? indices[k] : recv.first + k] = i;
    }
    if (repeated && plan.device.is_cuda()) {
      s.reverse_order = reverse_order(s.send);
    }
  }
#ifdef USE_MPI
  if (plan.partition.size > 1) {
    MPI_Allreduce(MPI_IN_PLACE, dependencies.data(), dependencies.size(),
                  MPI_INT, MPI_MAX, plan.partition.comm);
  }
#endif
  schedule(plan, dependencies);
  if (plan.device.is_cuda() &&
      (!plan.swaps.empty() || plan.row_order.defined())) {
    // One host-to-device copy for all index vectors, including sparse
    // receive rows. The slices retain the shared allocation.
    std::vector<Tensor> lists;
    std::vector<Tensor*> targets;
    if (plan.row_order.defined()) {
      lists.push_back(plan.row_order);
      targets.push_back(&plan.row_order);
    }
    for (auto& s : plan.swaps) {
      for (auto* indices :
           {&s.send.indices, &s.receive.indices, &s.reverse_order}) {
        if (indices->defined()) {
          lists.push_back(*indices);
          targets.push_back(indices);
        }
      }
    }
    const auto packed = at::cat(lists).to(plan.device);
    Count offset = 0;
    for (auto* indices : targets) {
      *indices = packed.narrow(0, offset, indices->numel());
      offset += indices->numel();
    }
  }
}

std::tuple<Tensor, bool> prepare_border_exchange(
    const Tensor& send_nodes,
    const Tensor& swaps,
    const Tensor& communicator,
    Count node_count,
    const std::optional<Tensor>& required,
    const std::optional<Tensor>& previous,
    bool allow_nccl) {
  const c10::DeviceGuard guard(send_nodes.device());
  auto plan = std::make_unique<Plan>(communicator, send_nodes.device());
  std::vector<unsigned char> needed;
#ifdef USE_MPI
  const Plan* prior = nullptr;
#endif
  prepare_collectively(plan->partition, [&] {
    plan->owned =
        validate(send_nodes, swaps, node_count, "prepare_border_exchange");
    plan->nodes = node_count;
    plan->table = swaps.clone();
    // Take a private snapshot, including for host plans. Compaction must never
    // mutate the caller's list, which subsequent generations may reuse.
    const auto host = send_nodes.to(at::kCPU, at::kInt, false, true);
    read_table(*plan, host, swaps);
    for (const auto& s : plan->swaps) {
      const auto* indices = s.send.indices.data_ptr<int>();
      for (int k = 0; k < s.send.count; ++k) {
        TORCH_CHECK(
            indices[k] >= 0 && indices[k] < s.receive.first,
            "a border swap must send only owned or earlier-received rows");
      }
    }
    if (required) {
      needed.assign(node_count + 1, 1);
      TORCH_CHECK(required->numel() == node_count &&
                      required->scalar_type() == at::kInt &&
                      required->is_contiguous(),
                  "prepare_border_exchange: expected an int32 node mask of ",
                  node_count, " entries");
      const auto mask = required->cpu();
      const auto* data = mask.data_ptr<int>();
      // Only a producer bound to this exact mask supplies owned receiver
      // information. Other callers may put arbitrary data in that prefix.
      if (plan->owned > 0 &&
          CanonicalInterior::lookup(required->data_ptr()) == plan->owned) {
        plan->inner_rows = 0;
        for (Count i = 0; i < plan->owned; ++i) {
          needed[i] = data[i] != -1;
        }
      }
      for (Count i = plan->owned; i < node_count; ++i) {
        needed[i] = data[i] != 0;
      }
    }
#ifdef USE_MPI
    prior = previous ? prepared(*previous) : nullptr;
    if (prior && prior->partition.comm == plan->partition.comm &&
        prior->device == plan->device) {
      plan->pool.workspace = prior->pool.workspace;
#ifdef DEEPMD_TORCH_HAS_CUDA
      plan->channel = prior->channel;
#endif
    }
#endif
    if (!plan->pool.workspace) {
      plan->pool.workspace = std::make_shared<PacketWorkspace>();
    }
#ifdef DEEPMD_TORCH_HAS_CUDA
    if (!plan->channel && plan->device.is_cuda()) {
      plan->channel =
          std::make_shared<ExecutionStream>(plan->device.index(), true);
    }
#endif
  });
  bool prune_rows = required.has_value();
#ifdef USE_MPI
  const auto& partition = plan->partition;
  if (partition.size > 1) {
    // Registered and ordinary NCCL builds enter different activation
    // collectives. A partition with mixed capabilities uses MPI throughout.
#if defined(DEEPMD_NCCL_REGISTRATION)
    constexpr int protocol = 2;
#elif defined(DEEPMD_HAS_NCCL)
    constexpr int protocol = 1;
#else
    constexpr int protocol = 0;
#endif
    const int transport = allow_nccl && plan->device.is_cuda() ? protocol : 0;
    const int nswap = static_cast<int>(swaps.size(0));
    int vote[] = {nswap,
                  -nswap,
                  !prune_rows,
                  transport,
                  -transport,
                  prior && prior->partition.comm == partition.comm &&
                      prior->device == plan->device};
    MPI_Allreduce(MPI_IN_PLACE, vote, 6, MPI_INT, MPI_MIN, partition.comm);
    TORCH_CHECK(vote[0] == -vote[1],
                "prepare_border_exchange: ranks disagree on the swap count");
    // A rank that needs every ghost still propagates its peers' demand.
    prune_rows = !vote[2];
    allow_nccl = vote[3] && vote[3] == -vote[4];
    if (vote[5]) {
      plan->placement = prior->placement;
    } else {
      plan->placement.discover(partition, plan->device);
    }
#if defined(DEEPMD_TORCH_HAS_CUDA)
    plan->pool.workspace->direct = plan->device.is_cuda() &&
                                   plan->placement.visible &&
                                   mpi_reads_device_memory();
    plan->staged = plan->device.is_cuda() && !plan->pool.workspace->direct;
#endif
  }
#endif
  if (prune_rows) {
    if (!required) {
      needed.assign(node_count + 1, 1);
    }
    prune(*plan, needed);
    prepare_rows(*plan, needed);
    // Reverse demand includes intermediate images. Unrequested rows keep
    // their input values and therefore have the identity derivative.
    const Count ghosts = node_count - plan->owned;
    if (std::find(needed.begin() + plan->owned, needed.end(), 0) !=
        needed.end()) {
      plan->overwritten =
          at::from_blob(needed.data() + plan->owned, {ghosts, 1}, at::kByte)
              .to(plan->device, at::kBool, false, true);
    }
  }
  prepare_groups(*plan);
  if (plan->inner_rows >= 0 && canonical_profiling()) {
    canonical_profile(plan->device.index())
        << "event=rows owned=" << plan->owned << " inner=" << plan->inner_rows
        << " border=" << plan->owned - plan->inner_rows
        << " enabled=" << plan->row_order.defined() << '\n';
  }
  bool nccl = false;
#ifdef DEEPMD_HAS_NCCL
  nccl = allow_nccl && partition.size > 1 && plan->placement.distinct;
  plan->can_activate = nccl;
  if (nccl) {
    std::unique_lock<std::mutex> prior_lock;
    if (prior) {
      prior_lock = std::unique_lock<std::mutex>(prior->pool.workspace->mutex);
    }
    int reuse = prior && prior->partition.comm == partition.comm &&
                prior->device == plan->device && prior->transport;
#ifdef DEEPMD_NCCL_REGISTRATION
    if (reuse) {
      const auto& packets = prior->transport->packets;
      reuse = !packets.row_bytes ||
              (plan->capacity() <= packets.bytes / packets.row_bytes &&
               static_cast<Count>(plan->swaps.size()) <= packets.slots);
    }
#endif
    MPI_Allreduce(MPI_IN_PLACE, &reuse, 1, MPI_INT, MPI_MIN, partition.comm);
    if (reuse) {
      plan->transport = prior->transport;
#ifdef DEEPMD_NCCL_REGISTRATION
      plan->warmup = prior->warmup;
#endif
    }
  }
#endif
  auto* data = plan->table.data_ptr<int>();
  auto table = at::for_blob(data, swaps.sizes())
                   .context(plan.release(), delete_plan)
                   .options(swaps.options())
                   .make_tensor();
  return {table, nccl};
}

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

#ifdef USE_MPI
void complete(const Tensor& rows) {
#ifdef DEEPMD_TORCH_HAS_CUDA
  if (rows.is_cuda()) {
    at::cuda::getCurrentCUDAStream().synchronize();
  }
#endif
}

/// The scalar count is split only for messages larger than MPI's int count.
/// A single tag suffices since each peer pair visits swaps in the same order.
void post(const Tensor& buffer,
          const Side& side,
          bool receive,
          MPI_Comm comm,
          std::vector<MPI_Request>& requests) {
  constexpr int tag = 0x4450;
  const auto type = buffer.scalar_type() == at::kFloat ? MPI_FLOAT : MPI_DOUBLE;
  const Count width = buffer.size(1);
  Count left = side.count * width;
  Count offset = side.slot * width;
  while (left > 0) {
    const int count = std::min<Count>(left, std::numeric_limits<int>::max());
    auto* data =
        static_cast<char*>(buffer.data_ptr()) + offset * buffer.element_size();
    requests.emplace_back();
    if (receive) {
      MPI_Irecv(data, count, type, side.peer, tag, comm, &requests.back());
    } else {
      MPI_Isend(data, count, type, side.peer, tag, comm, &requests.back());
    }
    left -= count;
    offset += count;
  }
}

// Alignment gaps belong to neither peer. Adjacent packets share a DMA
// transfer, but a gap must never be read from either staging buffer.
void stage_packets(const Plan& plan,
                   const Group& group,
                   bool receive,
                   const Tensor& source,
                   const Tensor& target) {
  Count first = 0, end = 0;
  const auto copy = [&] {
    if (first < end) {
      target.narrow(0, first, end - first)
          .copy_(source.narrow(0, first, end - first), true);
    }
  };
  for (int i = group.begin; i < group.end; ++i) {
    const auto& swap = plan.swaps[i];
    const auto& side = receive ? swap.receive : swap.send;
    if (swap.self || !side.count) {
      continue;
    }
    if (side.slot != end) {
      copy();
      first = side.slot;
    }
    end = side.slot + side.count;
  }
  copy();
}

void mpi_exchange(Plan& plan,
                  const Group& group,
                  Buffers& buffers,
                  bool reverse) {
  auto& requests = plan.pool.requests;
  requests.clear();
  const auto& send = plan.staged ? buffers.staged_send : buffers.send;
  const auto& receive = plan.staged ? buffers.staged_receive : buffers.receive;
  if (plan.staged) {
    stage_packets(plan, group, reverse, buffers.send, send);
  }
  // The same wait covers all packs and any preceding use of receive storage.
  complete(buffers.send);
  for (int i = group.begin; i < group.end; ++i) {
    const auto& s = plan.swaps[i];
    if (!s.self) {
      post(receive, reverse ? s.send : s.receive, true, plan.partition.comm,
           requests);
    }
  }
  for (int i = group.begin; i < group.end; ++i) {
    const auto& s = plan.swaps[i];
    if (!s.self) {
      post(send, reverse ? s.receive : s.send, false, plan.partition.comm,
           requests);
    }
  }
  MPI_Waitall(requests.size(), requests.data(), MPI_STATUSES_IGNORE);
  if (plan.staged) {
    stage_packets(plan, group, !reverse, receive, buffers.receive);
  }
}
#endif

#ifdef DEEPMD_NCCL_REGISTRATION
// A receiver grants one credit only after its previous unpack. The sender
// consumes that credit, writes the complete packet, then signals completion.
// Each flag has one producer and one consumer. Reset precedes the opposite
// notification, so the same binary handshake is safe on every graph replay.
template <class T>
void exchange_local(const Plan& plan,
                    const Group& group,
                    BorderRows<T> rows,
                    const char* outbound,
                    Count stride,
                    bool reverse,
                    cudaStream_t stream) {
  const auto& api = border_ipc::driver();
  const auto local = plan.transport->links.signals;
  auto signal = [&](CUdeviceptr flag, unsigned value) {
    TORCH_CHECK(api.write(stream, flag, value, 0) == CUDA_SUCCESS,
                "border_exchange: failed to signal a peer");
  };
  auto consume = [&](CUdeviceptr flag) {
    TORCH_CHECK(
        api.wait(stream, flag, 1, CU_STREAM_WAIT_VALUE_EQ) == CUDA_SUCCESS,
        "border_exchange: failed to wait for a peer");
    signal(flag, 0);
  };
  const auto offset = [reverse](int i) {
    return kSignalBytes * i + (reverse ? kSignalBytes / 2 : 0);
  };
  for (int i = group.begin; i < group.end; ++i) {
    const auto& s = plan.swaps[i];
    const auto& recv = reverse ? s.send : s.receive;
    if (recv.peer_signals) {
      signal(recv.peer_signals + offset(i), 1);
    }
  }
  for (int i = group.begin; i < group.end; ++i) {
    const auto& s = plan.swaps[i];
    const auto& send = reverse ? s.receive : s.send;
    if (!send.peer_signals) {
      continue;
    }
    consume(local + offset(i));
    auto* dst =
        reinterpret_cast<T*>(send.peer_receive + send.remote_slot * stride);
    if (send.pack_at_peer(stride)) {
      transfer(plan, nodes(rows, send), packet(rows, dst, send.count), s,
               send.count, false);
    } else {
      C10_CUDA_CHECK(cudaMemcpyAsync(dst, outbound + send.slot * stride,
                                     send.count * stride,
                                     cudaMemcpyDeviceToDevice, stream));
    }
    // The stream signal fences both SM and copy-engine stores.
    signal(send.peer_signals + offset(i) + 4, 1);
  }
  for (int i = group.begin; i < group.end; ++i) {
    const auto& s = plan.swaps[i];
    if ((reverse ? s.send : s.receive).peer_signals) {
      consume(local + offset(i) + 4);
    }
  }
}
#endif

#ifdef DEEPMD_HAS_NCCL
void exchange_network(const Plan& plan,
                      const Group& group,
                      const Buffers& buffers,
                      bool reverse,
                      bool local,
                      cudaStream_t stream) {
  const auto comm = plan.transport->handle;
  const auto width = buffers.send.size(1);
  const auto stride = width * buffers.send.element_size();
  const auto type =
      buffers.send.scalar_type() == at::kFloat ? ncclFloat : ncclDouble;
  auto* outbound = static_cast<char*>(buffers.send.data_ptr());
  auto* inbound = static_cast<char*>(buffers.receive.data_ptr());
  check_nccl(ncclGroupStart());
  auto result = ncclSuccess;
  for (int i = group.begin; i < group.end && result == ncclSuccess; ++i) {
    const auto& s = plan.swaps[i];
    if (s.self) {
      continue;
    }
    const auto& send = reverse ? s.receive : s.send;
    const auto& recv = reverse ? s.send : s.receive;
    if (recv.count && !(local && recv.peer_signals)) {
      result = ncclRecv(inbound + recv.slot * stride, recv.count * width, type,
                        recv.peer, comm, stream);
    }
    if (send.count && !(local && send.peer_signals) && result == ncclSuccess) {
      result = ncclSend(outbound + send.slot * stride, send.count * width, type,
                        send.peer, comm, stream);
    }
  }
  const auto end = ncclGroupEnd();
  check_nccl(result);
  check_nccl(end);
}

template <class T>
void nccl_exchange(const Plan& plan,
                   const Group& group,
                   BorderRows<T> rows,
                   const Buffers& buffers,
                   bool reverse) {
  const auto stream = at::cuda::getCurrentCUDAStream();
#ifdef DEEPMD_NCCL_REGISTRATION
  if (group.local && buffers.peer_stride) {
    // The network stream consumes its packed ranges while the halo stream
    // handles the local peers. Unpacking follows completion of both.
    const auto local = [&] {
      const auto* outbound = static_cast<const char*>(buffers.send.data_ptr());
      exchange_local(plan, group, rows, outbound, buffers.peer_stride, reverse,
                     stream);
    };
    if (!group.remote) {
      local();
      return;
    }
    auto& branch = *plan.transport->network;
    const auto side = branch.stream.get();
    enqueue_branch(
        side, branch.packed, branch.complete,
        [&] { exchange_network(plan, group, buffers, reverse, true, side); },
        local);
    return;
  }
#endif
  exchange_network(plan, group, buffers, reverse, false, stream);
}
#endif

template <class T>
void exchange(Plan& plan, BorderRows<T> rows, Count width, bool reverse) {
  Buffers buffers;
  if (plan.capacity()) {
    buffers = plan.pool.view(plan.device, c10::CppTypeToScalarType<T>::value,
                             plan.capacity(), width, plan.staged);
#ifdef DEEPMD_NCCL_REGISTRATION
    const Count stride = width * sizeof(T);
    if (plan.use_nccl && stride <= plan.pool.registered_width) {
      buffers.peer_stride = stride;
    }
#endif
  }
  for (std::size_t g = 0; g < plan.groups.size(); ++g) {
    const auto& group = plan.groups[reverse ? plan.groups.size() - 1 - g : g];
    for (int i = group.begin; i < group.end; ++i) {
      const auto& s = plan.swaps[i];
      const auto& send = reverse ? s.receive : s.send;
      if (!s.self && send.count && !send.pack_at_peer(buffers.peer_stride)) {
        transfer(plan, nodes(rows, send), packet(rows, buffers.send, send), s,
                 send.count, false);
      }
    }
#ifdef USE_MPI
    if (group.sent || group.received) {
#ifdef DEEPMD_HAS_NCCL
      if (plan.use_nccl) {
        nccl_exchange(plan, group, rows, buffers, reverse);
      } else
#endif
      {
        mpi_exchange(plan, group, buffers, reverse);
      }
    }
#endif
    for (int k = 0; k < group.end - group.begin; ++k) {
      const auto& s = plan.swaps[reverse ? group.end - 1 - k : group.begin + k];
      const auto& recv = reverse ? s.send : s.receive;
      if (recv.count) {
        const auto source = s.self ? nodes(rows, reverse ? s.receive : s.send)
                                   : packet(rows, buffers.receive, recv);
        transfer(plan, source, nodes(rows, recv), s, recv.count, reverse);
      }
    }
  }
#ifdef DEEPMD_NCCL_REGISTRATION
  if (plan.can_activate && plan.capacity()) {
    const PacketFormat format{
        c10::CppTypeToScalarType<T>::value,
        reverse,
        {rows.fields[0].width, rows.fields[1].width, rows.fields[2].width}};
    if (!plan.use_nccl) {
      plan.requested.insert(format);
    } else if (width * Count(sizeof(T)) <= plan.pool.registered_width &&
               !plan.warmup.completed.count(format)) {
      // Only an eager launch can establish a connection. Capture records
      // commands without submitting a packet to a peer.
      cudaStreamCaptureStatus status;
      C10_CUDA_CHECK(
          cudaStreamIsCapturing(at::cuda::getCurrentCUDAStream(), &status));
      if (status == cudaStreamCaptureStatusNone) {
        plan.warmup.completed.insert(format);
      }
    }
  }
#endif
}

template <class T>
void execute(BorderRows<T> rows,
             const Tensor& send_nodes,
             const Tensor& swaps,
             const Tensor& communicator,
             bool reverse) {
  if (!swaps.numel()) {
    return;
  }
  Count width = 0;
  for (const auto& field : rows.fields) {
    TORCH_CHECK(field.width >= 0 &&
                    field.width <= std::numeric_limits<int>::max() - width,
                "border_exchange: invalid field width ", field.width);
    width += field.width;
  }
  if (!width) {
    return;
  }
  const auto device = send_nodes.device();
  const c10::DeviceGuard guard(device);
  if (auto* plan = prepared(swaps)) {
    TORCH_CHECK(device == plan->device,
                "border_exchange: send list and plan must share a device");
    // A model can submit different widths on different caller streams.
    // Serialize submission and keep all accesses to the shared packet
    // storage on its allocation stream, including the tensor interface.
    const std::lock_guard<std::mutex> lock(plan->pool.workspace->mutex);
#ifdef DEEPMD_TORCH_HAS_CUDA
    if (device.is_cuda() && plan->capacity()) {
      const auto caller = at::cuda::getCurrentCUDAStream();
      const auto stream = plan->channel->get();
      if (caller != stream) {
        auto& pool = plan->pool;
        enqueue_branch(
            stream, pool.ready, pool.completed,
            [&] { exchange(*plan, rows, width, reverse); }, [] {});
        return;
      }
    }
#endif
    exchange(*plan, rows, width, reverse);
    return;
  }
  // An unprepared plan has no collective rebuild. Only peers with messages
  // participate, and swaps run one at a time in the supplied order.
  Plan plan(communicator, device);
  read_table(plan, send_nodes, swaps);
  std::vector<int> dependencies(plan.swaps.size());
  for (int i = 0; i < static_cast<int>(dependencies.size()); ++i) {
    dependencies[i] = i - 1;
    auto& s = plan.swaps[i];
    if (reverse && device.is_cuda() && s.send.count > 1) {
      s.reverse_order = reverse_order(s.send);
    }
  }
  schedule(plan, dependencies);
  exchange(plan, rows, width, reverse);
}

void execute(const Tensor& rows,
             const Tensor& send_nodes,
             const Tensor& swaps,
             const Tensor& communicator,
             bool reverse) {
  TORCH_CHECK(rows.dim() == 2 && rows.is_contiguous() &&
                  rows.device() == send_nodes.device() &&
                  (rows.scalar_type() == at::kFloat ||
                   rows.scalar_type() == at::kDouble) &&
                  (rows.is_cuda() || rows.device().is_cpu()),
              "border_exchange: expected a contiguous float32 or float64 "
              "matrix on the device of the send list");
  if (rows.scalar_type() == at::kFloat) {
    execute(BorderFields{{{rows.data_ptr<float>(), rows.size(1)}}}, send_nodes,
            swaps, communicator, reverse);
  } else {
    execute(BorderRows<double>{{{rows.data_ptr<double>(), rows.size(1)}}},
            send_nodes, swaps, communicator, reverse);
  }
}

}  // namespace

RowSplit border_row_split(const Tensor& swaps) {
  const auto* plan = prepared(swaps);
  if (!plan || plan->inner_rows < 0) {
    return {};
  }
  const int* counts =
      plan->row_order.defined() ? plan->row_order.data_ptr<int>() : nullptr;
  return {counts ? counts + 2 : nullptr, counts, plan->inner_rows,
          static_cast<int>(plan->owned) - plan->inner_rows, true};
}

#ifdef DEEPMD_TORCH_HAS_CUDA
c10::cuda::CUDAStream border_stream(const Tensor& swaps) {
  if (const auto* plan = prepared(swaps)) {
    return plan->channel->get();
  }
  return at::cuda::getCurrentCUDAStream();
}
#endif

bool border_has_pruned_rows(const Tensor& swaps) {
  const auto* plan = prepared(swaps);
  return plan && plan->overwritten.defined();
}

void reserve_border_exchange(const Tensor& swaps, Count width) {
  auto* plan = prepared(swaps);
  if (!plan || !plan->capacity()) {
    return;
  }
  const std::lock_guard<std::mutex> lock(plan->pool.workspace->mutex);
#ifdef DEEPMD_TORCH_HAS_CUDA
  c10::cuda::OptionalCUDAStreamGuard guard;
  if (plan->device.is_cuda()) {
    cudaStreamCaptureStatus status;
    C10_CUDA_CHECK(cudaStreamIsCapturing(
        at::cuda::getCurrentCUDAStream(plan->device.index()), &status));
    if (status == cudaStreamCaptureStatusActive) {
      return;
    }
    guard.reset_stream(plan->channel->get());
  }
#endif
  plan->pool.reserve(plan->device, plan->capacity(), width * sizeof(float),
                     plan->staged);
}

bool border_waits_on_host(const Tensor& swaps, const Tensor& communicator) {
  if (auto* plan = prepared(swaps)) {
#ifdef DEEPMD_HAS_NCCL
    if (plan->use_nccl) {
      return false;
    }
#endif
    return plan->capacity() != 0;
  }
  return communicator_address(communicator, "border_exchange") != 0;
}

bool border_uses_nccl(const Tensor& swaps) {
#ifdef DEEPMD_HAS_NCCL
  const auto* plan = prepared(swaps);
  return plan && plan->use_nccl;
#else
  return false;
#endif
}

bool border_device_mpi(const Tensor& swaps) {
  const auto* plan = prepared(swaps);
  return plan && plan->device.is_cuda() && !plan->staged;
}

bool border_exchange_rows(const Tensor& swaps,
                          const double* send,
                          double* receive,
                          const Count* offsets,
                          Count width,
                          RowExchange direction) {
#ifdef DEEPMD_HAS_NCCL
  auto* plan = prepared(swaps);
  if (plan && plan->use_nccl) {
#ifdef DEEPMD_NCCL_REGISTRATION
    plan->warmup.gathered_rows = plan->owned;
#endif
    const auto& part = plan->partition;
    const auto stream = at::cuda::getCurrentCUDAStream(plan->device.index());
    const auto comm = plan->transport->handle;
    const bool transpose = direction == RowExchange::Transpose;
    const auto count = [&](int i) {
      return (offsets[i + 1] - offsets[i]) * width;
    };
    const Count size = count(part.rank);
    if (!transpose) {
      bool uniform = true;
      for (int r = 0; r < part.size; ++r) {
        uniform = uniform && count(r) == size;
      }
      if (uniform) {
        if (size) {
          check_nccl(
              ncclAllGather(send, receive, size, ncclDouble, comm, stream));
        }
        return true;
      }
    }
    const auto input = [&](int r) {
      return transpose ? offsets[r] * width : 0;
    };
    const auto output = [&](int r) {
      return transpose ? r * size : offsets[r] * width;
    };
    if (size) {
      C10_CUDA_CHECK(cudaMemcpyAsync(
          receive + output(part.rank), send + input(part.rank),
          size * sizeof(double), cudaMemcpyDeviceToDevice, stream));
    }
    check_nccl(ncclGroupStart());
    auto result = ncclSuccess;
    for (int r = 0; r < part.size && result == ncclSuccess; ++r) {
      if (r == part.rank) {
        continue;
      }
      const Count incoming = transpose ? size : count(r);
      const Count outgoing = transpose ? count(r) : size;
      if (incoming) {
        result = ncclRecv(receive + output(r), incoming, ncclDouble, r, comm,
                          stream);
      }
      if (outgoing && result == ncclSuccess) {
        result =
            ncclSend(send + input(r), outgoing, ncclDouble, r, comm, stream);
      }
    }
    const auto end = ncclGroupEnd();
    check_nccl(result);
    check_nccl(end);
    return true;
  }
#endif
  return false;
}

bool border_sum(const Tensor& swaps,
                const double* local,
                double* total,
                Count count) {
#ifdef DEEPMD_HAS_NCCL
  const auto* plan = prepared(swaps);
  if (plan && plan->use_nccl) {
    check_nccl(ncclAllReduce(
        local, total, count, ncclDouble, ncclSum, plan->transport->handle,
        at::cuda::getCurrentCUDAStream(plan->device.index())));
    return true;
  }
#endif
  return false;
}

int border_local_ranks(const Tensor& swaps, const Tensor& communicator) {
  if (const auto* plan = prepared(swaps)) {
    return plan->placement.local_ranks;
  }
  // Without a collective rebuild there may be peers that never call this
  // operator. The partition size bounds the number sharing local memory.
  return Partition(communicator).size;
}

void border_exchange(BorderFields rows,
                     const Tensor& send_nodes,
                     const Tensor& swaps,
                     const Tensor& communicator,
                     bool reverse) {
  execute(rows, send_nodes, swaps, communicator, reverse);
}

void border_exchange(BorderRows<double> rows,
                     const Tensor& send_nodes,
                     const Tensor& swaps,
                     const Tensor& communicator,
                     bool reverse) {
  execute(rows, send_nodes, swaps, communicator, reverse);
}

std::int64_t check_border_plan(const Tensor& send_nodes,
                               const Tensor& swaps,
                               const Tensor& communicator,
                               std::int64_t node_count,
                               const char* op) {
  if (auto* plan = prepared(swaps)) {
    TORCH_CHECK(plan->device == send_nodes.device(), op,
                ": prepared plan and send list must use the same device");
    TORCH_CHECK(plan->nodes == node_count, op, ": prepared plan expects ",
                plan->nodes, " rows, got ", node_count);
    return plan->owned;
  }
  communicator_address(communicator, op);
  const auto owned = validate(send_nodes, swaps, node_count, op);
  Count offset = 0;
  for (int s = 0; s < swaps.size(0); ++s) {
    const auto* row = swap_at(swaps, s);
    const auto indices = send_nodes.narrow(0, offset, row[kBorderSendCount]);
    at::_assert_async(
        ((indices >= 0) & (indices < row[kBorderFirstReceive])).all(),
        "a border swap must send only owned or earlier-received rows");
    offset += row[kBorderSendCount];
  }
  return owned;
}

void border_exchange(const Tensor& rows,
                     const Tensor& send_nodes,
                     const Tensor& swaps,
                     const Tensor& communicator) {
  execute(rows, send_nodes, swaps, communicator, false);
}

void border_accumulate(const Tensor& rows,
                       const Tensor& send_nodes,
                       const Tensor& swaps,
                       const Tensor& communicator) {
  execute(rows, send_nodes, swaps, communicator, true);
}

namespace {

/// Check a border plan of ``rows`` and return its owned row count.
std::int64_t plan_rows(const torch::Tensor& rows,
                       const torch::Tensor& send_nodes,
                       const torch::Tensor& swaps,
                       const torch::Tensor& communicator,
                       const char* op) {
  TORCH_CHECK(rows.dim() == 2, op, ": the rows must form a matrix");
  TORCH_CHECK(send_nodes.device() == rows.device(), op,
              ": the border send list must be on the device of the rows");
  return check_border_plan(send_nodes, swaps, communicator, rows.size(0), op);
}

/// Replace every requested halo row by the row of the atom it images.
torch::Tensor border_exchange_op(const torch::Tensor& rows,
                                 const torch::Tensor& send_nodes,
                                 const torch::Tensor& swaps,
                                 const torch::Tensor& communicator) {
  plan_rows(rows, send_nodes, swaps, communicator, "border_exchange");
  auto refreshed = rows.clone(at::MemoryFormat::Contiguous);
  border_exchange(refreshed, send_nodes, swaps, communicator);
  return refreshed;
}

/// Fold a physical quantity in place. The caller consumes only owned rows.
void border_accumulate_op(const Tensor& rows,
                          const Tensor& send_nodes,
                          const Tensor& swaps,
                          const Tensor& communicator) {
  plan_rows(rows, send_nodes, swaps, communicator, "border_accumulate_");
  border_accumulate(rows, send_nodes, swaps, communicator);
}

/// Two physical fields share one reverse packet and the same owner indices.
void border_accumulate_fields(const Tensor& force,
                              const Tensor& magnetic,
                              const Tensor& send_nodes,
                              const Tensor& swaps,
                              const Tensor& communicator) {
  plan_rows(force, send_nodes, swaps, communicator,
            "border_accumulate_.fields");
  TORCH_CHECK(magnetic.sizes() == force.sizes() && force.size(1) == 3 &&
                  magnetic.device() == force.device() &&
                  force.is_contiguous() && magnetic.is_contiguous() &&
                  force.scalar_type() == at::kDouble &&
                  magnetic.scalar_type() == at::kDouble,
              "Expected two contiguous FP64 force fields with shape (N, 3)");
  const BorderRows<double> rows{
      {{force.data_ptr<double>(), 3}, {magnetic.data_ptr<double>(), 3}}};
  border_exchange(rows, send_nodes, swaps, communicator, true);
}

/// Add cotangents of refreshed rows to their owners and clear only the
/// input rows that the exchange overwrites.
torch::Tensor border_exchange_backward_op(const torch::Tensor& gradient,
                                          const torch::Tensor& send_nodes,
                                          const torch::Tensor& swaps,
                                          const torch::Tensor& communicator) {
  const std::int64_t owned = plan_rows(
      gradient, send_nodes, swaps, communicator, "border_exchange_backward");
  auto accumulated = gradient.clone(at::MemoryFormat::Contiguous);
  border_accumulate(accumulated, send_nodes, swaps, communicator);
  auto halo = accumulated.narrow(0, owned, accumulated.size(0) - owned);
  const auto* plan = prepared(swaps);
  if (plan && plan->overwritten.defined()) {
    halo.masked_fill_(plan->overwritten, 0);
  } else {
    halo.zero_();
  }
  return accumulated;
}

}  // namespace
}  // namespace deepmd

TORCH_LIBRARY_FRAGMENT(deepmd, m) {
  m.def("activate_border_transport(Tensor swaps) -> int");
  m.def(
      "select_border_transport(Tensor swaps, bool use_nccl, "
      "bool settled=False) -> ()");
  m.def(
      "prepare_border_exchange(Tensor send_nodes, Tensor swaps, "
      "Tensor communicator, int node_count, Tensor? required, "
      "Tensor? previous, bool allow_nccl) -> (Tensor, bool)");
  m.def(
      "border_exchange(Tensor rows, Tensor send_nodes, Tensor swaps, "
      "Tensor communicator) -> Tensor");
  m.def(
      "border_accumulate_(Tensor(a!) rows, Tensor send_nodes, Tensor swaps, "
      "Tensor communicator) -> ()");
  m.def(
      "border_accumulate_.fields(Tensor(a!) force, Tensor(b!) magnetic, "
      "Tensor send_nodes, Tensor swaps, Tensor communicator) -> ()");
  m.def(
      "border_exchange_backward(Tensor gradient, Tensor send_nodes, "
      "Tensor swaps, Tensor communicator) -> Tensor");
}

TORCH_LIBRARY_IMPL(deepmd, CPU, m) {
  m.impl("activate_border_transport", &deepmd::activate_border_transport);
  m.impl("select_border_transport", &deepmd::select_border_transport);
  m.impl("prepare_border_exchange", &deepmd::prepare_border_exchange);
  m.impl("border_exchange", &deepmd::border_exchange_op);
  m.impl("border_accumulate_", &deepmd::border_accumulate_op);
  m.impl("border_accumulate_.fields", &deepmd::border_accumulate_fields);
  m.impl("border_exchange_backward", &deepmd::border_exchange_backward_op);
}

// Device rows are ordered through the CUDA stream before MPI reads them, so
// only a library built against a CUDA-enabled PyTorch serves them.
#ifdef DEEPMD_TORCH_HAS_CUDA
TORCH_LIBRARY_IMPL(deepmd, CUDA, m) {
  m.impl("prepare_border_exchange", &deepmd::prepare_border_exchange);
  m.impl("border_exchange", &deepmd::border_exchange_op);
  m.impl("border_accumulate_", &deepmd::border_accumulate_op);
  m.impl("border_accumulate_.fields", &deepmd::border_accumulate_fields);
  m.impl("border_exchange_backward", &deepmd::border_exchange_backward_op);
}
#endif
