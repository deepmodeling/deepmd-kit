// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Border exchange of a domain-decomposed system (contract in
// border_exchange.h).

#include "border_plan.h"

#ifdef DEEPMD_TORCH_HAS_CUDA
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include "comm/gpu/nv/halo_plan.h"
#endif
#include <ATen/ops/_assert_async.h>
#include <c10/util/Exception.h>
#include <torch/library.h>

#include <algorithm>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <tuple>
#include <vector>

#include "canonical_binding.h"
#include "canonical_profile.h"

namespace deepmd {
namespace {
using namespace border;

void delete_plan(void* plan) { delete static_cast<Plan*>(plan); }

Plan* prepared(const Tensor& swaps) {
  auto* plan = swaps.storage().data_ptr().cast_context<Plan>(delete_plan);
  TORCH_CHECK(!plan || (plan->table.sizes() == swaps.sizes() &&
                        plan->table.data_ptr() == swaps.data_ptr()),
              "border_exchange: a prepared table must be used in full");
  return plan;
}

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
  pool.registration.enabled = use_nccl || plan->staged;
#endif
  if (!settled || !plan->transport) {
    return;
  }
  if (use_nccl) {
#ifdef DEEPMD_NCCL_REGISTRATION
    if (pool.registration.limit) {
      pool.storage = {};
    }
#endif
    return;
  }
  // The owner retires every graph before releasing the views, mappings
  // and communicator. A later probe acquires a new registration namespace.
#ifdef DEEPMD_NCCL_REGISTRATION
  pool.registration = {};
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
        return static_cast<Count>(BorderActivation::Mpi);
      }
    }
#ifdef DEEPMD_NCCL_REGISTRATION
    warm = plan->transport->activate(*plan);
    MPI_Allreduce(MPI_IN_PLACE, &warm, 1, MPI_INT, MPI_LAND,
                  plan->partition.comm);
#endif
  }
  select_border_transport(swaps, true, false);
  return static_cast<Count>(warm ? BorderActivation::Warm
                                 : BorderActivation::Cold);
#else
  return static_cast<Count>(BorderActivation::Mpi);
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
    const bool self_send = sent > 0 && dst == plan.partition.rank;
    const bool self_recv = received > 0 && src == plan.partition.rank;
    TORCH_CHECK(self_send == self_recv, "border_exchange: self swap ", s,
                " sends ", sent, " rows to rank ", dst, " and receives ",
                received, " rows from rank ", src);
    const bool self = (self_send && self_recv) || (!sent && !received);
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
    if (!send.count && !recv.count) {
      continue;
    }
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
  if (plan.partition.size > 1 && !dependencies.empty()) {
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
  const Plan* prior = nullptr;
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
    prior = prepare_workspace(*plan, previous);
  });
  bool prune_rows = required.has_value();
#ifdef USE_MPI
  prepare_placement(*plan, prior, prune_rows, allow_nccl);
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
  nccl = allow_nccl && plan->partition.size > 1 && plan->placement.distinct;
  plan->can_activate = nccl;
  if (nccl) {
    reuse_transport(*plan, prior);
  }
#endif
  auto* data = plan->table.data_ptr<int>();
  auto table = at::for_blob(data, swaps.sizes())
                   .context(plan.release(), delete_plan)
                   .options(swaps.options())
                   .make_tensor();
  return {table, nccl};
}

#ifdef USE_MPI
void complete(const Tensor& rows) {
#ifdef DEEPMD_TORCH_HAS_CUDA
  if (rows.is_cuda()) {
    at::cuda::getCurrentCUDAStream().synchronize();
  }
#endif
}

// Alignment gaps belong to neither peer. Adjacent packets share a DMA
// transfer, but a gap must never be read from either staging buffer.
template <auto Endpoint>
void stage_packets(const Plan& plan,
                   const Group& group,
                   bool reverse,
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
    const auto& side = (swap.*Endpoint)(reverse);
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
    stage_packets<&Swap::outbound>(plan, group, reverse, buffers.send, send);
  }
  // The same wait covers all packs and any preceding use of receive storage.
  complete(buffers.send);
  const auto submit = [&](const Tensor& buffer, const Side& side, bool recv) {
    const Count width = buffer.size(1);
    post(buffer, side.slot * width, side.count * width, side.peer, 0x4450, recv,
         plan.partition.comm, requests);
  };
  for (int i = group.begin; i < group.end; ++i) {
    const auto& s = plan.swaps[i];
    if (!s.self) {
      submit(receive, s.inbound(reverse), true);
    }
  }
  for (int i = group.begin; i < group.end; ++i) {
    const auto& s = plan.swaps[i];
    if (!s.self) {
      submit(send, s.outbound(reverse), false);
    }
  }
  MPI_Waitall(requests.size(), requests.data(), MPI_STATUSES_IGNORE);
  if (plan.staged) {
    stage_packets<&Swap::inbound>(plan, group, reverse, receive,
                                  buffers.receive);
  }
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
    if (plan.use_nccl && stride <= plan.pool.registration.limit) {
      buffers.peer_stride = stride;
    }
#endif
  }
  for (std::size_t g = 0; g < plan.groups.size(); ++g) {
    const auto& group = plan.groups[reverse ? plan.groups.size() - 1 - g : g];
    for (int i = group.begin; i < group.end; ++i) {
      const auto& s = plan.swaps[i];
      const auto& send = s.outbound(reverse);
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
      const auto& recv = s.inbound(reverse);
      if (recv.count) {
        const auto source = s.self ? nodes(rows, s.outbound(reverse))
                                   : packet(rows, buffers.receive, recv);
        transfer(plan, source, nodes(rows, recv), s, recv.count, reverse);
      }
    }
  }
#ifdef DEEPMD_NCCL_REGISTRATION
  record_packet(plan, rows, width, reverse);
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
#ifdef DEEPMD_TORCH_HAS_CUDA
  const bool supported_device = rows.device().is_cpu() || rows.is_cuda();
#else
  const bool supported_device = rows.device().is_cpu();
#endif
  TORCH_CHECK(rows.dim() == 2 && rows.is_contiguous() && supported_device &&
                  rows.device() == send_nodes.device() &&
                  (rows.scalar_type() == at::kFloat ||
                   rows.scalar_type() == at::kDouble),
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

bool border_fixed_domain(const Tensor& swaps) {
  const auto* plan = prepared(swaps);
  return plan && plan->fixed_domain;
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
    plan->transport->exchange_rows(plan->partition, send, receive, offsets,
                                   width, direction);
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
    plan->transport->sum(local, total, count);
    return true;
  }
#endif
  return false;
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

namespace {
void register_exchange(torch::Library& m) {
  m.impl("prepare_border_exchange", &deepmd::prepare_border_exchange);
  m.impl("border_exchange", &deepmd::border_exchange_op);
  m.impl("border_accumulate_", &deepmd::border_accumulate_op);
  m.impl("border_accumulate_.fields", &deepmd::border_accumulate_fields);
  m.impl("border_exchange_backward", &deepmd::border_exchange_backward_op);
}
}  // namespace

TORCH_LIBRARY_IMPL(deepmd, CPU, m) {
  m.impl("activate_border_transport", &deepmd::activate_border_transport);
  m.impl("select_border_transport", &deepmd::select_border_transport);
  register_exchange(m);
}

// Device rows are ordered through the CUDA stream before MPI reads them.
#ifdef DEEPMD_TORCH_HAS_CUDA
TORCH_LIBRARY_IMPL(deepmd, CUDA, m) { register_exchange(m); }
#endif
