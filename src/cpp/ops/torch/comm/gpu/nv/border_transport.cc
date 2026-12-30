// SPDX-License-Identifier: LGPL-3.0-or-later

#include <numeric>

#include "comm/border_plan.h"

namespace deepmd::border {

static void check_nccl(ncclResult_t result) {
  TORCH_CHECK(result == ncclSuccess,
              "border_exchange: ", ncclGetErrorString(result));
}

void Transport::exchange_rows(const Partition& part,
                              const double* send,
                              double* receive,
                              const Count* offsets,
                              Count width,
                              RowExchange direction) const {
  const auto stream = at::cuda::getCurrentCUDAStream(device);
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
            ncclAllGather(send, receive, size, ncclDouble, handle, stream));
      }
      return;
    }
  }
  const auto input = [&](int r) { return transpose ? offsets[r] * width : 0; };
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

void Transport::sum(const double* local, double* total, Count count) const {
  check_nccl(ncclAllReduce(local, total, count, ncclDouble, ncclSum, handle,
                           at::cuda::getCurrentCUDAStream(device)));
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

void reuse_transport(Plan& plan, const Plan* prior) {
  std::unique_lock<std::mutex> prior_lock;
  if (prior) {
    prior_lock = std::unique_lock<std::mutex>(prior->pool.workspace->mutex);
  }
  int reuse = prior && prior->transport;
#ifdef DEEPMD_NCCL_REGISTRATION
  if (reuse) {
    const auto& packets = prior->transport->packets;
    reuse = !packets.row_bytes ||
            (plan.capacity() <= packets.bytes / packets.row_bytes &&
             static_cast<Count>(plan.swaps.size()) <= packets.slots);
  }
#endif
  MPI_Allreduce(MPI_IN_PLACE, &reuse, 1, MPI_INT, MPI_MIN, plan.partition.comm);
  if (reuse) {
    plan.transport = prior->transport;
#ifdef DEEPMD_NCCL_REGISTRATION
    plan.warmup = prior->warmup;
#endif
  }
}

#ifdef DEEPMD_NCCL_REGISTRATION
void Transport::prepare_links(Plan& plan, bool fresh) {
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
  Count width = pool.peak;
  MPI_Allreduce(MPI_IN_PLACE, &width, 1, MPI_INT64_T, MPI_MAX,
                plan.partition.comm);
  if (!width) {
    return false;
  }
  const c10::cuda::CUDAGuard guard(plan.device);
  const auto rows = plan.capacity();
  const bool fresh = !packets.row_bytes;
  const bool available =
      !fresh || packets.allocate(device, rows, width, plan.swaps.size());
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
  packets.row_bytes = width;
  prepare_collectively(plan.partition, [&] {
    pool.registration.bind(packets, plan.device, limit);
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
          std::accumulate(fields.begin(), fields.end(), Count{0}) *
          c10::elementSize(dtype);
      for (const auto& swap : plan.swaps) {
        direct += swap.outbound(reverse).pack_at_peer(stride);
      }
    }
    log << " ipc_peers=" << links.peers.size() << " mixed_groups=" << mixed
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
void record_packet(Plan& plan, BorderRows<T> rows, Count width, bool reverse) {
  if (plan.can_activate && plan.capacity()) {
    std::array<Count, kBorderFieldCount> widths;
    std::transform(std::begin(rows.fields), std::end(rows.fields),
                   widths.begin(),
                   [](const auto& field) { return field.width; });
    const PacketFormat format{c10::CppTypeToScalarType<T>::value, reverse,
                              widths};
    if (!plan.use_nccl) {
      plan.requested.insert(format);
    } else if (width * Count(sizeof(T)) <= plan.pool.registration.limit &&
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
  const auto width = buffers.send.size(1);
  const auto stride = width * buffers.send.element_size();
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
      result = ncclRecv(inbound + recv.slot * stride, recv.count * width, type,
                        recv.peer, comm, stream);
    }
    if (on_network(send) && result == ncclSuccess) {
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

template void nccl_exchange<float>(
    const Plan&, const Group&, BorderRows<float>, const Buffers&, bool);
template void nccl_exchange<double>(
    const Plan&, const Group&, BorderRows<double>, const Buffers&, bool);

}  // namespace deepmd::border
