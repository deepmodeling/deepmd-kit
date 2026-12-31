// SPDX-License-Identifier: LGPL-3.0-or-later
// Build row schedules from host pointers or compact frame tables.

#include "border_plan.h"

#include <ATen/ops/_assert_async.h>

#include "canonical_binding.h"

namespace deepmd::border {
#ifdef USE_MPI
void Placement::discover(const Partition& partition, const at::Device& device) {
  using Id = std::array<char, 16>;
  std::vector<Id> visible_devices;
  Id mine{};
  std::vector<Id> ids;
  prepare_collectively(partition, [&] {
    ids.resize(partition.size);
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
  ids.resize(local_ranks);
  MPI_Allgather(mine.data(), sizeof(Id), MPI_BYTE, ids.data(), sizeof(Id),
                MPI_BYTE, local);
  MPI_Comm_free(&local);
  std::sort(ids.begin(), ids.end());
  std::sort(visible_devices.begin(), visible_devices.end());
  const bool unique = std::adjacent_find(ids.begin(), ids.end()) == ids.end();
  int status[] = {unique,
                  std::includes(visible_devices.begin(), visible_devices.end(),
                                ids.begin(), ids.end())};
  MPI_Allreduce(MPI_IN_PLACE, status, 2, MPI_INT, MPI_LAND, partition.comm);
  distinct = status[0];
  visible = status[1];
}
#endif

#if defined(USE_MPI) && defined(DEEPMD_TORCH_HAS_CUDA)
bool PacketWorkspace::bind(const at::Device& device,
                           Count bytes,
                           Buffers& storage) {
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

namespace {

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

void append_swap(Plan& plan,
                 int dst,
                 int src,
                 Tensor indices,
                 int received,
                 int first,
                 const char* op) {
  const int sent = static_cast<int>(indices.numel());
  const auto s = plan.swaps.size();
  const bool self_send = sent > 0 && dst == plan.partition.rank;
  const bool self_recv = received > 0 && src == plan.partition.rank;
  TORCH_CHECK(self_send == self_recv, op, ": self swap ", s, " sends ", sent,
              " rows to rank ", dst, " and receives ", received,
              " rows from rank ", src);
  const bool self = (self_send && self_recv) || (!sent && !received);
  TORCH_CHECK((!sent || (dst >= 0 && dst < plan.partition.size)) &&
                  (!received || (src >= 0 && src < plan.partition.size)),
              op, ": invalid partners of swap ", s, " (", dst, ", ", src,
              ") for ", plan.partition.size, " ranks");
  TORCH_CHECK(!self || sent == received, op, ": self swap ", s, " sends ", sent,
              " rows but receives ", received);
  plan.swaps.push_back(
      {{dst, sent, 0, std::move(indices)}, {src, received, first, {}}, self});
}

void read_table(Plan& plan,
                const Tensor& send_nodes,
                const Tensor& swaps,
                const char* op = "border_exchange") {
  Count offset = 0;
  for (int s = 0; s < swaps.size(0); ++s) {
    const int* row = swap_at(swaps, s);
    const int dst = row[kBorderSendRank];
    const int src = row[kBorderReceiveRank];
    const int sent = row[kBorderSendCount];
    const int received = row[kBorderReceiveCount];
    append_swap(plan, dst, src, send_nodes.narrow(0, offset, sent), received,
                row[kBorderFirstReceive], op);
    offset += sent;
  }
}

/// Propagate demand through the transpose of the brick communication. Each
/// swap transmits the demand of the original receive interval back to the
/// sender. Marking a source before visiting its own incoming swap preserves
/// intermediate images even on ranks with no local edges.
void prune(Plan& plan,
           std::vector<unsigned char>& needed,
           std::vector<unsigned char>& keep) {
  for (auto it = plan.swaps.rbegin(); it != plan.swaps.rend(); ++it) {
    auto& s = *it;
    auto& send = s.send;
    auto& recv = s.receive;
    if (!send.count && !recv.count) {
      continue;
    }
    const auto* demand = needed.data() + recv.first;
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
  }
  // Do not allocate between matched messages. Each swap sends only rows
  // received earlier, so the reverse traversal has finalized every mask.
  for (auto& s : plan.swaps) {
    auto& send = s.send;
    auto& recv = s.receive;
    send.indices = send.indices.narrow(0, 0, send.count);
    const auto* demand = needed.data() + recv.first;
    if (std::count(demand, demand + recv.count, 1) != recv.count) {
      int count = 0;
      recv.indices = at::empty({recv.count}, send.indices.options());
      auto* rows = recv.indices.data_ptr<int>();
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
std::vector<int> local_dependencies(Plan& plan) {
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
  return dependencies;
}

void upload_indices(Plan& plan) {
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

// Workspace addresses and the channel can be shared locally. Reusing
// placement and a live transport additionally requires agreement by all ranks.
const Plan* prepare_workspace(Plan& plan,
                              const std::optional<Tensor>& previous) {
  const Plan* prior = nullptr;
#ifdef USE_MPI
  prior = previous ? prepared(*previous) : nullptr;
  if (prior && (prior->partition.comm != plan.partition.comm ||
                prior->device != plan.device)) {
    prior = nullptr;
  }
  if (prior) {
    plan.pool.workspace = prior->pool.workspace;
#ifdef DEEPMD_TORCH_HAS_CUDA
    plan.channel = prior->channel;
#endif
  }
#endif
  if (!plan.pool.workspace) {
    plan.pool.workspace = std::make_shared<PacketWorkspace>();
  }
#ifdef DEEPMD_TORCH_HAS_CUDA
  if (!plan.channel && plan.device.is_cuda()) {
    plan.channel = std::make_shared<ExecutionStream>(plan.device.index(), true);
  }
#endif
  return prior;
}

#ifdef USE_MPI
void prepare_placement(Plan& plan,
                       const Plan* prior,
                       bool& prune_rows,
                       bool& allow_nccl) {
  const auto& partition = plan.partition;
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
    const int transport = allow_nccl && plan.device.is_cuda() ? protocol : 0;
    const int nswap = static_cast<int>(plan.swaps.size());
    // Direct transfers require support and mutual visibility on every rank.
    // Empty participants use compacted long-range rows on every rank.
    int vote[] = {nswap,
                  -nswap,
                  !prune_rows,
                  transport,
                  -transport,
                  prior != nullptr,
                  plan.device.is_cuda() && mpi_reads_device_memory(),
                  plan.nodes > 0};
    MPI_Allreduce(MPI_IN_PLACE, vote, 8, MPI_INT, MPI_MIN, partition.comm);
    plan.fixed_domain = vote[7];
    TORCH_CHECK(vote[0] == -vote[1],
                "prepare_border_exchange: ranks disagree on the swap count");
    // A rank that needs every ghost still propagates its peers' demand.
    prune_rows = !vote[2];
    allow_nccl = vote[3] && vote[3] == -vote[4];
    if (vote[5]) {
      plan.placement = prior->placement;
    } else {
      plan.placement.discover(partition, plan.device);
    }
#if defined(DEEPMD_TORCH_HAS_CUDA)
    plan.pool.workspace->direct = vote[6] && plan.placement.visible;
    plan.staged = plan.device.is_cuda() && !plan.pool.workspace->direct;
#endif
  }
}
#endif

// A point-to-point interface does not require equal swap counts. Each
// peer pair exchanges packets in the original order, one swap at a time.
void sequential(Plan& plan, bool reverse) {
  std::vector<int> dependencies(plan.swaps.size());
  for (int i = 0; i < static_cast<int>(dependencies.size()); ++i) {
    dependencies[i] = i - 1;
    auto& s = plan.swaps[i];
    if (reverse && plan.device.is_cuda() && s.send.count > 1) {
      s.reverse_order = reverse_order(s.send);
    }
  }
  schedule(plan, dependencies);
}

}  // namespace

void prepare_host(Plan& plan,
                  const Tensor& sendlist,
                  const Tensor& sendproc,
                  const Tensor& recvproc,
                  const Tensor& sendnum,
                  const Tensor& recvnum,
                  Count owned,
                  Count ghosts,
                  Count rows,
                  bool reverse) {
  const auto nswap = sendproc.numel();
  TORCH_CHECK(nswap <= std::numeric_limits<int>::max(),
              "border_op: too many swaps");
  for (const auto* vector :
       {&sendlist, &sendproc, &recvproc, &sendnum, &recvnum}) {
    TORCH_CHECK(vector->device().is_cpu() && vector->numel() == nswap,
                "border_op expects CPU swap vectors of equal length");
  }
  TORCH_CHECK(owned >= 0 && ghosts >= 0 && owned <= rows &&
                  ghosts <= rows - owned &&
                  owned + ghosts <= std::numeric_limits<int>::max(),
              "border_op: local and ghost rows exceed the feature matrix");
  plan.nodes = owned + ghosts;
  plan.owned = owned;
  const auto pointers = sendlist.accessor<Count, 1>();
  const auto dst = sendproc.accessor<int, 1>();
  const auto src = recvproc.accessor<int, 1>();
  const auto sends = sendnum.accessor<int, 1>();
  const auto receives = recvnum.accessor<int, 1>();
  Count next = owned;
  for (int i = 0; i < nswap; ++i) {
    const int sent = sends[i], received = receives[i];
    TORCH_CHECK(sent >= 0 && received >= 0 && received <= plan.nodes - next,
                "border_op: invalid row counts in swap ", i);
    auto* data = reinterpret_cast<int*>(pointers[i]);
    TORCH_CHECK(!sent || data, "border_op: missing send list in swap ", i);
    for (int k = 0; k < sent; ++k) {
      TORCH_CHECK(
          data[k] >= 0 && data[k] < next,
          "border_op: a swap can send only owned or earlier-received rows");
    }
    auto indices =
        sent ? at::from_blob(data, {sent}, at::kInt) : at::empty({0}, at::kInt);
    append_swap(plan, dst[i], src[i], std::move(indices), received, next,
                "border_op");
    next += received;
  }
  TORCH_CHECK(!nswap || next == plan.nodes,
              "border_op: swaps must cover all ghost rows");
  sequential(plan, reverse);
  upload_indices(plan);
}

Count check_immediate(const Tensor& send_nodes,
                      const Tensor& swaps,
                      Count node_count,
                      const char* op) {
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

void prepare_immediate(Plan& plan,
                       const Tensor& send_nodes,
                       const Tensor& swaps,
                       bool reverse) {
  read_table(plan, send_nodes, swaps);
  sequential(plan, reverse);
}

std::tuple<Tensor, bool> prepare_border_exchange(
    const Tensor& send_nodes,
    const Tensor& swaps,
    const Tensor& communicator,
    Count node_count,
    const std::optional<Tensor>& required,
    const std::optional<Tensor>& previous,
    bool allow_nccl) {
  const auto partition = Partition::canonical(communicator);
  const c10::DeviceGuard guard(send_nodes.device());
  std::unique_ptr<Plan> plan;
  std::vector<unsigned char> needed, keep;
#ifdef USE_MPI
  PacketCounts packets;
#endif
  const Plan* prior = nullptr;
  prepare_collectively(partition, [&] {
    plan = std::make_unique<Plan>(partition, send_nodes.device());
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
    prior = prepare_workspace(*plan, previous);

#ifdef USE_MPI
    packets.reserve(partition, static_cast<int>(plan->swaps.size()));
    for (int i = 0; i < static_cast<int>(plan->swaps.size()); ++i) {
      const auto& s = plan->swaps[i];
      packets.append(s.send.peer, s.receive.peer, s.send.count, s.receive.count,
                     i);
    }
#endif
  });
  bool prune_rows = required.has_value();
#ifdef USE_MPI
  prepare_placement(*plan, prior, prune_rows, allow_nccl);
  packets.check("prepare_border_exchange");
#endif
  if (prune_rows) {
    prepare_collectively(partition, [&] {
      if (!required) {
        needed.assign(node_count + 1, 1);
      }
      Count peak = 0;
      for (const auto& swap : plan->swaps) {
        peak = std::max(peak, Count(swap.send.count));
      }
      keep.resize(peak);
    });
  }
  std::vector<int> dependencies;
  prepare_collectively(partition, [&] {
    if (prune_rows) {
      prune(*plan, needed, keep);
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
    dependencies = local_dependencies(*plan);
  });
#ifdef USE_MPI
  if (partition.size > 1 && !dependencies.empty()) {
    MPI_Allreduce(MPI_IN_PLACE, dependencies.data(), dependencies.size(),
                  MPI_INT, MPI_MAX, partition.comm);
  }
#endif
  Tensor table;
#ifdef DEEPMD_HAS_NCCL
  auto* snapshot = plan.get();
#endif
  prepare_collectively(partition, [&] {
    schedule(*plan, dependencies);
    upload_indices(*plan);
    if (plan->inner_rows >= 0 && canonical_profiling()) {
      canonical_profile(plan->device.index())
          << "event=rows owned=" << plan->owned << " inner=" << plan->inner_rows
          << " border=" << plan->owned - plan->inner_rows
          << " enabled=" << plan->row_order.defined() << '\n';
    }
    auto* data = plan->table.data_ptr<int>();
    table = at::for_blob(data, swaps.sizes())
                .context(plan.release(), delete_plan)
                .options(swaps.options())
                .make_tensor();
  });
  bool nccl = false;
#ifdef DEEPMD_HAS_NCCL
  nccl = allow_nccl && partition.size > 1 && snapshot->placement.distinct;
  snapshot->can_activate = nccl;
  if (nccl) {
    reuse_transport(*snapshot, prior);
  }
#endif
  return {table, nccl};
}

}  // namespace deepmd::border
