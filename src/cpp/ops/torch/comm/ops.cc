// SPDX-License-Identifier: LGPL-3.0-or-later

#include <c10/core/impl/VirtualGuardImpl.h>
#include <c10/util/SmallVector.h>
#include <torch/library.h>
#include <torch/types.h>

#include <algorithm>
#include <cstdint>
#include <limits>

#include "communicator.h"

namespace {
// Both exchange directions share device staging and MPI synchronization.
struct RowExchange {
#ifdef USE_MPI
  MPI_Comm comm = MPI_COMM_NULL;
#endif
  int rank = 0;
  int size = 1;

  explicit RowExchange(const torch::Tensor& communicator) {
#ifdef USE_MPI
    comm = deepmd::communicator_from_value(communicator, "border_op");
    if (comm != MPI_COMM_NULL) {
      MPI_Comm_rank(comm, &rank);
      MPI_Comm_size(comm, &size);
    }
#else
    TORCH_CHECK(deepmd::communicator_slot(communicator, "border_op") == 0,
                "border_op: a communicator was given, but DeePMD-kit was built "
                "without MPI");
#endif
  }

  // Each call owns a packed copy. MPI without device support exchanges
  // host rows and the caller receives the result on the original device.
  torch::Tensor pack(const torch::Tensor& rows) const {
#ifdef USE_MPI
    if (size > 1 && rows.is_cuda() && !deepmd::mpi_reads_device_memory()) {
      return rows.to(torch::kCPU, rows.scalar_type(), false, true,
                     at::MemoryFormat::Contiguous);
    }
#endif
    return rows.clone(at::MemoryFormat::Contiguous);
  }

  void transfer(const torch::Tensor& send,
                int destination,
                const torch::Tensor& receive,
                int source) const {
    const bool has_send = send.numel() > 0;
    const bool has_recv = receive.numel() > 0;
    if (!has_send && !has_recv) {
      return;
    }
    if (has_send && destination == rank) {
      receive.copy_(send);
      return;
    }
#ifdef USE_MPI
    // MPI operates outside the Torch stream. The gather must finish before
    // MPI reads the send rows. Even a receive-only swap must wait for the
    // initial clone or the preceding index_add_ to release its buffer.
    if (receive.is_cuda()) {
      const auto device = receive.device();
      const c10::impl::VirtualGuardImpl guard(device.type());
      guard.getStream(device).synchronize();
    }
    c10::SmallVector<MPI_Request, 2> requests;
    deepmd::border::post(receive, 0, receive.numel(), source, 0, true, comm,
                         requests);
    deepmd::border::post(send, 0, send.numel(), destination, 0, false, comm,
                         requests);
    MPI_Waitall(static_cast<int>(requests.size()), requests.data(),
                MPI_STATUSES_IGNORE);
#else
    TORCH_CHECK(false, "border_op: nonlocal swap (", destination, ", ", source,
                ") requires an MPI-enabled build");
#endif
  }

  void finish() const {
#ifdef USE_MPI
    // During asymmetric swaps an empty subdomain may post no receive.
    // MPICH then has no local wait to drain eager-send acknowledgements
    // before MPI_Finalize. Every rank participates in this round trip.
    if (comm != MPI_COMM_NULL) {
      MPI_Barrier(comm);
    }
#endif
  }
};

// The caller owns the host arrays and per-swap row lists. Each vector
// can have its own stride. Forward swaps fill consecutive ghost rows,
// including rows that later swaps send.
struct BorderPlan {
  struct Swap {
    int destination, source;
    int sent, received;
    std::int64_t first;
    torch::Tensor indices;
  };
  c10::SmallVector<Swap, 8> swaps;
  int max_receive = 0;

  void prepare(const RowExchange& exchange,
               const torch::Tensor& sendlist,
               const torch::Tensor& sendproc,
               const torch::Tensor& recvproc,
               const torch::Tensor& sendnum,
               const torch::Tensor& recvnum,
               const torch::Tensor& rows,
               std::int64_t owned,
               std::int64_t ghosts) {
    const auto nswap = sendproc.numel();
    for (const auto* vector :
         {&sendlist, &sendproc, &recvproc, &sendnum, &recvnum}) {
      TORCH_CHECK(vector->device().is_cpu() && vector->numel() == nswap,
                  "border_op expects CPU swap vectors of equal length");
    }
    // Isolated reference rows can follow the physical atom rows.
    TORCH_CHECK(owned >= 0 && ghosts >= 0 && owned <= rows.size(0) &&
                    ghosts <= rows.size(0) - owned,
                "border_op: local and ghost rows exceed the feature matrix");
    const auto pointers = sendlist.accessor<std::int64_t, 1>();
    const auto dst = sendproc.accessor<int, 1>();
    const auto src = recvproc.accessor<int, 1>();
    const auto sends = sendnum.accessor<int, 1>();
    const auto receives = recvnum.accessor<int, 1>();
    std::int64_t next = owned;
    for (std::int64_t s = 0; s < nswap; ++s) {
      const auto sent = sends[s], received = receives[s];
      TORCH_CHECK(
          sent >= 0 && received >= 0 && received <= owned + ghosts - next,
          "border_op: invalid row counts in swap ", s);
      TORCH_CHECK((!sent || (dst[s] >= 0 && dst[s] < exchange.size)) &&
                      (!received || (src[s] >= 0 && src[s] < exchange.size)),
                  "border_op: invalid partners in swap ", s);
      const bool to_self = sent && dst[s] == exchange.rank;
      const bool from_self = received && src[s] == exchange.rank;
      TORCH_CHECK(to_self == from_self && (!to_self || sent == received),
                  "border_op: mismatched self swap ", s);
      torch::Tensor indices;
      if (sent) {
        auto* data = reinterpret_cast<int*>(pointers[s]);
        TORCH_CHECK(data, "border_op: missing send list in swap ", s);
        for (int k = 0; k < sent; ++k) {
          TORCH_CHECK(
              data[k] >= 0 && data[k] < next,
              "border_op: a swap can send only owned or earlier-received rows");
        }
        indices =
            torch::from_blob(data, {sent}, torch::kInt32).to(rows.device());
      }
      swaps.push_back(
          {dst[s], src[s], sent, received, next, std::move(indices)});
      max_receive = std::max(max_receive, sent);
      next += received;
    }
    TORCH_CHECK(!nswap || next == owned + ghosts,
                "border_op: swaps must cover all ghost rows");
  }

  void forward(const RowExchange& exchange, const torch::Tensor& rows) const {
    for (const auto& s : swaps) {
      const auto send =
          s.sent ? rows.index_select(0, s.indices) : rows.narrow(0, 0, 0);
      exchange.transfer(send, s.destination,
                        rows.narrow(0, s.first, s.received), s.source);
    }
  }

  // A ghost may contribute to another ghost before reaching its owner.
  // Clear the overwritten prefix after all consumers return their adjoints. An
  // empty schedule leaves every row intact.
  void backward(const RowExchange& exchange, const torch::Tensor& rows) const {
    if (swaps.empty()) {
      return;
    }
    auto buffer = torch::empty({max_receive, rows.size(1)}, rows.options());
    for (auto it = swaps.rbegin(); it != swaps.rend(); ++it) {
      const auto receive = buffer.narrow(0, 0, it->sent);
      exchange.transfer(rows.narrow(0, it->first, it->received), it->source,
                        receive, it->destination);
      if (it->sent) {
        rows.index_add_(0, it->indices, receive);
      }
    }
    rows.slice(0, swaps.front().first,
               swaps.back().first + swaps.back().received)
        .zero_();
  }
};

template <bool Reverse>
torch::Tensor border_op(const torch::Tensor& sendlist,
                        const torch::Tensor& sendproc,
                        const torch::Tensor& recvproc,
                        const torch::Tensor& sendnum,
                        const torch::Tensor& recvnum,
                        const torch::Tensor& rows,
                        const torch::Tensor& communicator,
                        const torch::Tensor& nlocal,
                        const torch::Tensor& nghost) {
  const RowExchange exchange(communicator);
  BorderPlan plan;
  torch::Tensor packed;
  deepmd::border::prepare_collectively(
      exchange,
      [&] {
        TORCH_CHECK(rows.dim() == 2 && (rows.scalar_type() == torch::kFloat ||
                                        rows.scalar_type() == torch::kDouble),
                    "border_op expects a float32 or float64 matrix");
        TORCH_CHECK(nlocal.device().is_cpu() && nghost.device().is_cpu(),
                    "border_op expects local and ghost counts on the CPU");
        packed = exchange.pack(rows);
        plan.prepare(exchange, sendlist, sendproc, recvproc, sendnum, recvnum,
                     packed, nlocal.item<std::int64_t>(),
                     nghost.item<std::int64_t>());
      },
      "border_op");
  if constexpr (Reverse) {
    plan.backward(exchange, packed);
  } else {
    plan.forward(exchange, packed);
  }
  exchange.finish();
  return packed.to(rows.device());
}

// All ranks agree on graph eligibility before any rank enters the per-layer
// collectives. A local failure inside those collectives would block peers.
torch::Tensor allreduce_min_int(const torch::Tensor& value_tensor,
                                const torch::Tensor& communicator_tensor) {
  torch::Tensor value_cpu = value_tensor.to(torch::kCPU).contiguous();
  const bool valid_value =
      value_cpu.scalar_type() == torch::kInt64 && value_cpu.numel() == 1;
#ifdef USE_MPI
  const auto comm =
      deepmd::communicator_from_value(communicator_tensor, "allreduce_min_int");
  if (comm != MPI_COMM_NULL) {
    // Carry local validation in the same reduction so a malformed value on one
    // rank fails every peer cleanly without adding an extra collective.
    std::int64_t local[2] = {
        valid_value ? 1 : 0,
        valid_value ? *value_cpu.data_ptr<std::int64_t>()
                    : std::numeric_limits<std::int64_t>::max(),
    };
    std::int64_t global[2] = {0, 0};
    MPI_Allreduce(local, global, 2, MPI_INT64_T, MPI_MIN, comm);
    TORCH_CHECK(valid_value,
                "allreduce_min_int expects a single int64 element, got shape ",
                value_cpu.sizes(), " and dtype ", value_cpu.scalar_type());
    TORCH_CHECK(global[0] != 0,
                "allreduce_min_int failed on another rank: expected a single "
                "int64 element");
    return torch::full_like(value_cpu, global[1]);
  }
#else
  TORCH_CHECK(
      deepmd::communicator_slot(communicator_tensor, "allreduce_min_int") == 0,
      "allreduce_min_int: a communicator was given, but DeePMD-kit was built "
      "without MPI");
#endif
  TORCH_CHECK(valid_value,
              "allreduce_min_int expects a single int64 element, got shape ",
              value_cpu.sizes(), " and dtype ", value_cpu.scalar_type());
  return value_cpu.clone();
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(deepmd_export, m) {
  m.def(
      "border_op(Tensor sendlist, Tensor sendproc, Tensor recvproc, "
      "Tensor sendnum, Tensor recvnum, Tensor g1, Tensor communicator, "
      "Tensor nlocal, Tensor nghost) -> Tensor");
  m.def(
      "border_op_backward(Tensor sendlist, Tensor sendproc, Tensor recvproc, "
      "Tensor sendnum, Tensor recvnum, Tensor grad_g1, Tensor communicator, "
      "Tensor nlocal, Tensor nghost) -> Tensor");
  m.def("allreduce_min_int(Tensor value, Tensor communicator) -> Tensor");
}

// Explicit dispatch keys keep the data-dependent exchange opaque during
// torch.export. The Python communication module registers both adjoints.
namespace {
void register_exchange(torch::Library& m) {
  m.impl("border_op", border_op<false>);
  m.impl("border_op_backward", border_op<true>);
  m.impl("allreduce_min_int", allreduce_min_int);
}
}  // namespace

TORCH_LIBRARY_IMPL(deepmd_export, CPU, m) { register_exchange(m); }
#if defined(DEEPMD_TORCH_HAS_CUDA) || defined(DEEPMD_TORCH_HAS_ROCM)
TORCH_LIBRARY_IMPL(deepmd_export, CUDA, m) { register_exchange(m); }
#endif
