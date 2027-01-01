// SPDX-License-Identifier: LGPL-3.0-or-later

#include <numeric>

#include "exchange/border_plan.h"

#ifdef DEEPMD_NCCL_REGISTRATION
#if defined(__GNUC__)
#pragma weak ncclMemAlloc
#pragma weak ncclMemFree
#pragma weak ncclCommRegister
#pragma weak ncclCommDeregister
#endif
#include "device/nv/exchange/border_ipc.h"
#endif

namespace deepmd::border {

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

  bool allocate(int device, Count rows, Count bytes_per_row, Count swaps) {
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
    const Count max_rows = usable / (2 * alignment) * alignment / bytes_per_row;
    if (rows > max_rows) {
      return false;
    }
    // Provide 25% headroom for changes in border population whenever the
    // allowance admits it. Otherwise reserve only the required rows.
    const Count extra = (rows + 3) / 4;
    if (extra <= max_rows - rows) {
      rows += extra;
    }
    const Count slab =
        (rows * bytes_per_row + alignment - 1) / alignment * alignment;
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

#ifdef DEEPMD_NCCL_REGISTRATION
  RegisteredPackets packets;
  std::optional<border_ipc::Links> links;
  std::optional<NetworkBranch> network;

  bool activate(Plan& plan);
  void prepare_links(Plan& plan);
  bool prepare_routes(Plan& plan);
#endif
  ~Transport() {
    if (handle) {
#ifdef DEEPMD_NCCL_REGISTRATION
      const CleanupDeviceGuard guard(device);
      if (links && !links->peers.empty()) {
        cudaStreamSynchronize(links->stream);
        links.reset();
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
void PacketRegistration::bind(const RegisteredPackets& packets,
                              const at::Device& device,
                              Count max_bytes) {
  max_row_bytes = max_bytes;
  if (!packets.data) {
    return;
  }
  auto options = at::TensorOptions().device(device).dtype(at::kByte);
  auto* data = static_cast<char*>(packets.data);
  send = at::from_blob(data, {packets.bytes}, options);
  receive = at::from_blob(data + packets.bytes, {packets.bytes}, options);
  enabled = true;
}

#endif

static void check_nccl(ncclResult_t result) {
  TORCH_CHECK(result == ncclSuccess,
              "border_exchange: ", ncclGetErrorString(result));
}

void nccl_exchange_rows(const Plan& plan,
                        const double* send,
                        double* receive,
                        const Count* offsets,
                        Count columns,
                        RowExchange direction) {
  const auto& part = plan.partition;
  const auto handle = plan.transport->handle;
  const auto stream = at::cuda::getCurrentCUDAStream(plan.device.index());
  const bool transpose = direction == RowExchange::Transpose;
  const auto count = [&](int i) {
    return (offsets[i + 1] - offsets[i]) * columns;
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
            ncclAllGather(send, receive, size, ncclDouble, handle, stream));
      }
      return;
    }
  }
  const auto input = [&](int r) {
    return transpose ? offsets[r] * columns : 0;
  };
  const auto output = [&](int r) {
    return transpose ? r * size : offsets[r] * columns;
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
      result = ncclRecv(receive + output(r), incoming, ncclDouble, r, handle,
                        stream);
    }
    if (outgoing && result == ncclSuccess) {
      result =
          ncclSend(send + input(r), outgoing, ncclDouble, r, handle, stream);
    }
  }
  const auto end = ncclGroupEnd();
  check_nccl(result);
  check_nccl(end);
}

void nccl_sum(const Plan& plan,
              const double* local,
              double* total,
              Count count) {
  check_nccl(ncclAllReduce(
      local, total, count, ncclDouble, ncclSum, plan.transport->handle,
      at::cuda::getCurrentCUDAStream(plan.device.index())));
}

std::shared_ptr<Transport> create_transport(const Partition& partition,
                                            int device) {
  std::shared_ptr<Transport> transport;
  prepare_collectively(
      partition, [&] { transport = std::make_shared<Transport>(device); });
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

BorderActivation activate_transport(Plan& plan) {
  int warm = 0;
  const std::lock_guard<std::mutex> lock(plan.pool.workspace->mutex);
  if (!plan.transport) {
    plan.transport = create_transport(plan.partition, plan.device.index());
    if (!plan.transport) {
      return BorderActivation::Mpi;
    }
  }
#ifdef DEEPMD_NCCL_REGISTRATION
  warm = plan.transport->activate(plan);
  MPI_Allreduce(MPI_IN_PLACE, &warm, 1, MPI_INT, MPI_LAND, plan.partition.comm);
#endif
  return warm ? BorderActivation::Warm : BorderActivation::Cold;
}

// Take a consistent snapshot inside the local preparation vote. A later
// partition decision can discard it without allocating or touching the source.
void stage_transport(Plan& plan, const Plan& prior) {
  const std::lock_guard<std::mutex> lock(prior.pool.workspace->mutex);
  if (!prior.transport) {
    return;
  }
#ifdef DEEPMD_NCCL_REGISTRATION
  const auto& packets = prior.transport->packets;
  if (packets.row_bytes &&
      (plan.capacity() > packets.bytes / packets.row_bytes ||
       static_cast<Count>(plan.swaps.size()) > packets.slots)) {
    return;
  }
  plan.warmup = prior.warmup;
#endif
  plan.transport = prior.transport;
}

#ifdef DEEPMD_NCCL_REGISTRATION
void Transport::prepare_links(Plan& plan) {
  const auto& partition = plan.partition;
  if (!links) {
    // A failed local allocation must leave every rank eligible to repeat
    // discovery. An empty, completed set of links selects network traffic.
    border_ipc::Links next;
    std::vector<border_ipc::Endpoint> hosts;
    prepare_collectively(partition, [&] {
      hosts.resize(plan.placement.local_ranks);
      for (const auto& swap : plan.swaps) {
        for (const auto* side : {&swap.send, &swap.receive}) {
          if (!swap.self && side->peer >= 0 && side->peer < partition.size &&
              side->peer != partition.rank) {
            next.peers.try_emplace(side->peer);
          }
        }
      }
      if (packets.data) {
        auto* flags = static_cast<char*>(packets.data) + 2 * packets.bytes;
        auto stream = plan.channel->get();
        next.stream = stream;
        C10_CUDA_CHECK(
            cudaMemsetAsync(flags, 0, kSignalBytes * packets.slots, stream));
        stream.synchronize();
      }
    });
    next.prepare(partition.comm, partition.rank, plan.device.index(),
                 packets.data, packets.bytes, packets.extent, hosts);
    links.emplace(std::move(next));
  }
  if (links->peers.empty()) {
    return;
  }
  // Each side's receive offset belongs to the peer's group layout, which
  // can have different preceding messages even for a symmetric swap.
  auto attach = [&](Side& side) {
    const auto peer = links->peers.find(side.peer);
    if (side.count && peer != links->peers.end()) {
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
bool Transport::prepare_routes(Plan& plan) {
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
    if (group.local && group.remote && !network) {
      network.emplace(plan.device.index());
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
bool Transport::activate(Plan& plan) {
  auto& pool = plan.pool;
  Count row_bytes = pool.peak_row_bytes;
  MPI_Allreduce(MPI_IN_PLACE, &row_bytes, 1, MPI_INT64_T, MPI_MAX,
                plan.partition.comm);
  if (!row_bytes) {
    return false;
  }
  const c10::cuda::CUDAGuard guard(plan.device);
  const auto rows = plan.capacity();
  const bool fresh = !packets.row_bytes;
  const bool available =
      !fresh || packets.allocate(device, rows, row_bytes, plan.swaps.size());
  Count limit = rows ? packets.bytes / rows : std::numeric_limits<Count>::max();
  if (!available) {
    limit = 0;
  }
  MPI_Allreduce(MPI_IN_PLACE, &limit, 1, MPI_INT64_T, MPI_MIN,
                plan.partition.comm);
  if (limit < row_bytes) {
    if (fresh && packets.data) {
      ncclMemFree(packets.data);
      packets = {};
    }
    return false;
  }
  if (fresh) {
    // Network registration is optional. A retained local allocation can
    // back peer copies even when a network adapter cannot register it.
    int registered = !packets.data ||
                     (ncclCommRegister && ncclCommDeregister &&
                      ncclCommRegister(handle, packets.data, packets.extent,
                                       &packets.registration) == ncclSuccess &&
                      packets.registration);
    MPI_Allreduce(MPI_IN_PLACE, &registered, 1, MPI_INT, MPI_LAND,
                  plan.partition.comm);
    if (!registered && packets.registration) {
      ncclCommDeregister(handle, packets.registration);
      packets.registration = nullptr;
    }
  }
  // The registered allocation belongs to the communicator. Preserve it
  // across retries, but publish the plan's views and release its staging
  // buffers only after every rank can use its routes.
  packets.row_bytes = row_bytes;
  prepare_links(plan);
  PacketRegistration registration;
  bool warm = false;
  prepare_collectively(plan.partition, [&] {
    registration.bind(packets, plan.device, limit);
    warm = prepare_routes(plan);
  });
  pool.registration = std::move(registration);
  if (plan.staged) {
    pool.storage.send.reset();
    pool.storage.receive.reset();
  }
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
          std::accumulate(fields.begin(), fields.end(), Count{0}) *
          c10::elementSize(dtype);
      for (const auto& swap : plan.swaps) {
        direct += swap.outbound(reverse).pack_at_peer(stride);
      }
    }
    log << " ipc_peers=" << links->peers.size() << " mixed_groups=" << mixed
        << " direct_packs=" << direct;
    log << '\n';
  }
  // A change in any rank's owner count can switch the global exchange
  // between an equal gather and point-to-point packets. The activation
  // vote combines this local comparison over the whole partition.
  const auto gathered = plan.warmup.gathered_rows;
  return !fresh && warm && (!gathered || *gathered == plan.owned);
}

template <class T>
void record_packet(Plan& plan,
                   BorderRows<T> rows,
                   Count columns,
                   bool reverse) {
  if (plan.can_activate && plan.capacity()) {
    std::array<Count, kBorderFieldCount> widths;
    std::transform(std::begin(rows.fields), std::end(rows.fields),
                   widths.begin(),
                   [](const auto& field) { return field.width; });
    const PacketFormat format{c10::CppTypeToScalarType<T>::value, reverse,
                              widths};
    if (!plan.use_nccl) {
      plan.requested.insert(format);
    } else if (columns * Count(sizeof(T)) <=
                   plan.pool.registration.max_row_bytes &&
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
}
template void record_packet<float>(Plan&, BorderRows<float>, Count, bool);
template void record_packet<double>(Plan&, BorderRows<double>, Count, bool);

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
  const auto local = plan.transport->links->signals;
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
    const auto& recv = s.inbound(reverse);
    if (recv.peer_signals) {
      signal(recv.peer_signals + offset(i), 1);
    }
  }
  for (int i = group.begin; i < group.end; ++i) {
    const auto& s = plan.swaps[i];
    const auto& send = s.outbound(reverse);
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
    signal(send.peer_signals + offset(i) + sizeof(std::uint32_t), 1);
  }
  for (int i = group.begin; i < group.end; ++i) {
    const auto& s = plan.swaps[i];
    if (s.inbound(reverse).peer_signals) {
      consume(local + offset(i) + sizeof(std::uint32_t));
    }
  }
}
#endif

void exchange_network(const Plan& plan,
                      const Group& group,
                      const Buffers& buffers,
                      bool reverse,
                      bool local,
                      cudaStream_t stream) {
  const auto comm = plan.transport->handle;
  const auto columns = buffers.send.size(1);
  const auto stride = columns * buffers.send.element_size();
  const auto type =
      buffers.send.scalar_type() == at::kFloat ? ncclFloat : ncclDouble;
  auto* outbound = static_cast<char*>(buffers.send.data_ptr());
  auto* inbound = static_cast<char*>(buffers.receive.data_ptr());
  const auto on_network = [local](const Side& side) {
#ifdef DEEPMD_NCCL_REGISTRATION
    if (local && side.peer_signals) {
      return false;
    }
#endif
    return side.count != 0;
  };
  check_nccl(ncclGroupStart());
  auto result = ncclSuccess;
  for (int i = group.begin; i < group.end && result == ncclSuccess; ++i) {
    const auto& s = plan.swaps[i];
    if (s.self) {
      continue;
    }
    const auto& send = s.outbound(reverse);
    const auto& recv = s.inbound(reverse);
    if (on_network(recv)) {
      result = ncclRecv(inbound + recv.slot * stride, recv.count * columns,
                        type, recv.peer, comm, stream);
    }
    if (on_network(send) && result == ncclSuccess) {
      result = ncclSend(outbound + send.slot * stride, send.count * columns,
                        type, send.peer, comm, stream);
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

template void nccl_exchange<float>(
    const Plan&, const Group&, BorderRows<float>, const Buffers&, bool);
template void nccl_exchange<double>(
    const Plan&, const Group&, BorderRows<double>, const Buffers&, bool);

}  // namespace deepmd::border
