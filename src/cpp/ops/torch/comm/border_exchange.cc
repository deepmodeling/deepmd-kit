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
namespace border {

void delete_plan(void* plan) { delete static_cast<Plan*>(plan); }

Plan* prepared(const Tensor& swaps) {
  auto* plan = swaps.storage().data_ptr().cast_context<Plan>(delete_plan);
  TORCH_CHECK(!plan || (plan->table.sizes() == swaps.sizes() &&
                        plan->table.data_ptr() == swaps.data_ptr()),
              "border_exchange: a prepared table must be used in full");
  return plan;
}

}  // namespace border
namespace {
using namespace border;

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
    if (pool.registration.max_row_bytes) {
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
  const auto activation = activate_transport(*plan);
  if (activation != BorderActivation::Mpi) {
    select_border_transport(swaps, true, false);
  }
  return static_cast<Count>(activation);
#else
  return static_cast<Count>(BorderActivation::Mpi);
#endif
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

Buffers packet_buffers(Plan& plan, Count width, Count bytes) {
  Buffers buffers;
  if (plan.capacity()) {
    buffers = plan.pool.view(plan.device,
                             bytes == sizeof(float) ? at::kFloat : at::kDouble,
                             plan.capacity(), width, plan.staged);
#ifdef DEEPMD_NCCL_REGISTRATION
    const Count stride = width * bytes;
    if (plan.use_nccl && stride <= plan.pool.registration.max_row_bytes) {
      buffers.peer_stride = stride;
    }
#endif
  }
  return buffers;
}

template <class T>
void exchange(Plan& plan,
              BorderRows<T> rows,
              Count width,
              bool reverse,
              Buffers* storage = nullptr) {
  auto allocated = storage ? Buffers{} : packet_buffers(plan, width, sizeof(T));
  auto& buffers = storage ? *storage : allocated;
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

// The host ABI stores each swap's send indices behind an independent pointer.
// Only the physical prefix participates. Vacuum reference rows are unchanged.
template <bool Reverse>
Tensor border_op(const Tensor& sendlist,
                 const Tensor& sendproc,
                 const Tensor& recvproc,
                 const Tensor& sendnum,
                 const Tensor& recvnum,
                 const Tensor& rows,
                 const Tensor& communicator,
                 const Tensor& nlocal,
                 const Tensor& nghost) {
  const auto partition = Partition::host(communicator);
  const c10::DeviceGuard guard(rows.device());
#ifdef DEEPMD_TORCH_HAS_CUDA
  const auto device = rows.device();
#else
  // Host exchange is also available to ROCm builds without a device packer.
  const auto device = at::Device(at::kCPU);
#endif
  Plan plan(partition, device);
  Tensor packed;
  Buffers buffers;
  prepare_collectively(
      partition,
      [&] {
        TORCH_CHECK(rows.dim() == 2 && (rows.scalar_type() == at::kFloat ||
                                        rows.scalar_type() == at::kDouble),
                    "border_op expects a float32 or float64 matrix");
        TORCH_CHECK(nlocal.device().is_cpu() && nghost.device().is_cpu(),
                    "border_op expects local and ghost counts on the CPU");
        prepare_host(plan, sendlist, sendproc, recvproc, sendnum, recvnum,
                     nlocal.item<Count>(), nghost.item<Count>(), rows.size(0),
                     Reverse);
        // Ranks without transfers still join the vote and final barrier.
        // A self swap has no packet capacity but does write ghost rows.
        if (!plan.capacity() && plan.owned == plan.nodes) {
          packed = rows.clone(at::MemoryFormat::Contiguous);
          return;
        }
        packed = rows.to(device, rows.scalar_type(), false, true,
                         at::MemoryFormat::Contiguous);
        if (rows.size(1)) {
          buffers = packet_buffers(plan, rows.size(1), rows.element_size());
#ifdef USE_MPI
          if (plan.capacity()) {
            const auto chunks = plan.capacity() * rows.size(1) /
                                    std::numeric_limits<int>::max() +
                                1;
            plan.pool.requests.reserve(2 * chunks);
          }
#endif
        }
      },
      "border_op");
  if (!plan.swaps.empty() && rows.size(1)) {
    const auto width = rows.size(1);
    if (rows.scalar_type() == at::kFloat) {
      exchange(plan, BorderRows<float>{{{packed.data_ptr<float>(), width}}},
               width, Reverse, &buffers);
    } else {
      exchange(plan, BorderRows<double>{{{packed.data_ptr<double>(), width}}},
               width, Reverse, &buffers);
    }
    if constexpr (Reverse) {
      packed.slice(0, plan.owned, plan.nodes).zero_();
    }
  }
#ifdef USE_MPI
  // A receive-free rank can still have outstanding eager-send acknowledgements.
  if (partition.size > 1) {
    MPI_Barrier(partition.comm);
  }
#endif
  return packed.to(rows.device());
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
  Plan plan(Partition::canonical(communicator), device);
  prepare_immediate(plan, send_nodes, swaps, reverse);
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
    execute(BorderRows<float>{{{rows.data_ptr<float>(), rows.size(1)}}},
            send_nodes, swaps, communicator, reverse);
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
    nccl_exchange_rows(*plan, send, receive, offsets, width, direction);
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
    nccl_sum(*plan, local, total, count);
    return true;
  }
#endif
  return false;
}

bool border_can_overlap(const Tensor& swaps) {
  const auto* plan = prepared(swaps);
  return plan && plan->capacity() != 0;
}

std::int64_t check_border_plan(const Tensor& send_nodes,
                               const Tensor& swaps,
                               const Tensor& communicator,
                               std::int64_t node_count,
                               const char* op) {
  if (auto* plan = prepared(swaps)) {
    plan->partition.check(communicator, op);
    TORCH_CHECK(plan->device == send_nodes.device(), op,
                ": prepared plan and send list must use the same device");
    TORCH_CHECK(plan->nodes == node_count, op, ": prepared plan expects ",
                plan->nodes, " rows, got ", node_count);
    return plan->owned;
  }
  communicator_address(communicator, op);
  return check_immediate(send_nodes, swaps, node_count, op);
}

void border_exchange(const Tensor& rows,
                     const Tensor& send_nodes,
                     const Tensor& swaps,
                     const Tensor& communicator) {
  execute(rows, send_nodes, swaps, communicator, false);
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

// The raw packet kernels bypass the dispatcher's in-place bookkeeping.
// Mark each inference output before any reverse transfer can modify it.
void mark_accumulation(const Tensor& rows) {
  TORCH_CHECK(!at::GradMode::is_enabled() || !rows.requires_grad(),
              "border_accumulate_ requires inference or detached inputs");
  rows.unsafeGetTensorImpl()->bump_version();
}

/// Fold a physical quantity in place. The caller consumes only owned rows.
void border_accumulate_op(const Tensor& rows,
                          const Tensor& send_nodes,
                          const Tensor& swaps,
                          const Tensor& communicator) {
  plan_rows(rows, send_nodes, swaps, communicator, "border_accumulate_");
  mark_accumulation(rows);
  execute(rows, send_nodes, swaps, communicator, true);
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
  mark_accumulation(force);
  mark_accumulation(magnetic);
  const BorderRows<double> rows{
      {{force.data_ptr<double>(), 3}, {magnetic.data_ptr<double>(), 3}}};
  execute(rows, send_nodes, swaps, communicator, true);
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
  execute(accumulated, send_nodes, swaps, communicator, true);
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

TORCH_LIBRARY_FRAGMENT(deepmd_export, m) {
  m.def(
      "border_op(Tensor sendlist, Tensor sendproc, Tensor recvproc, "
      "Tensor sendnum, Tensor recvnum, Tensor g1, Tensor communicator, "
      "Tensor nlocal, Tensor nghost) -> Tensor");
  m.def(
      "border_op_backward(Tensor sendlist, Tensor sendproc, Tensor recvproc, "
      "Tensor sendnum, Tensor recvnum, Tensor grad_g1, Tensor communicator, "
      "Tensor nlocal, Tensor nghost) -> Tensor");
}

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
  m.impl("prepare_border_exchange", &deepmd::border::prepare_border_exchange);
  m.impl("border_exchange", &deepmd::border_exchange_op);
  m.impl("border_accumulate_", &deepmd::border_accumulate_op);
  m.impl("border_accumulate_.fields", &deepmd::border_accumulate_fields);
  m.impl("border_exchange_backward", &deepmd::border_exchange_backward_op);
}
void register_host(torch::Library& m) {
  m.impl("border_op", deepmd::border_op<false>);
  m.impl("border_op_backward", deepmd::border_op<true>);
}
}  // namespace

TORCH_LIBRARY_IMPL(deepmd_export, CPU, m) { register_host(m); }
#if defined(DEEPMD_TORCH_HAS_CUDA) || defined(DEEPMD_TORCH_HAS_ROCM)
TORCH_LIBRARY_IMPL(deepmd_export, CUDA, m) { register_host(m); }
#endif

TORCH_LIBRARY_IMPL(deepmd, CPU, m) {
  m.impl("activate_border_transport", &deepmd::activate_border_transport);
  m.impl("select_border_transport", &deepmd::select_border_transport);
  register_exchange(m);
}

// Device rows are ordered through the CUDA stream before MPI reads them.
#ifdef DEEPMD_TORCH_HAS_CUDA
TORCH_LIBRARY_IMPL(deepmd, CUDA, m) { register_exchange(m); }
#endif
