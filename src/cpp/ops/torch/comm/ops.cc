// SPDX-License-Identifier: LGPL-3.0-or-later

#include <c10/core/impl/VirtualGuardImpl.h>
#include <torch/library.h>
#include <torch/types.h>

#include <algorithm>
#include <cstdint>
#include <cstring>

#include "communicator.h"

namespace {
#ifdef USE_MPI
// The communication program stores the native MPI_Comm value in one int64
// slot. A zero slot denotes a local exchange, even in an MPI process.
// Canonical device plans pass an address and use communicator_handle.
MPI_Comm unpack_communicator(const torch::Tensor& slot) {
  TORCH_CHECK(slot.device().is_cpu() && slot.numel() == 1,
              "Expected a single host communicator slot");
  const auto value = *slot.data_ptr<std::int64_t>();
  if (!value) {
    return MPI_COMM_NULL;
  }
  MPI_Comm world;
  static_assert(sizeof(world) <= sizeof(value),
                "MPI_Comm must fit in one int64 slot");
  std::memcpy(&world, &value, sizeof(world));
  return world;
}
#endif

// Both exchange directions share device staging and MPI synchronization.
struct RowExchange {
#ifdef USE_MPI
  MPI_Comm world = MPI_COMM_NULL;
  int rank = 0;
#endif

  explicit RowExchange(const torch::Tensor& communicator) {
#ifdef USE_MPI
    int initialized = 0;
    MPI_Initialized(&initialized);
    if (initialized) {
      world = unpack_communicator(communicator);
      if (world != MPI_COMM_NULL) {
        MPI_Comm_rank(world, &rank);
      }
    }
#endif
  }

  // Each call owns a packed copy. MPI without device support exchanges
  // host rows and the caller receives the result on the original device.
  torch::Tensor pack(const torch::Tensor& rows) const {
#ifdef USE_MPI
    if (world != MPI_COMM_NULL && rows.is_cuda() &&
        !deepmd::mpi_reads_device_memory()) {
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
    if (!send.numel() && !receive.numel()) {
      return;
    }
#ifdef USE_MPI
    if (destination != rank) {
      // MPI operates outside the Torch stream. The gather must finish before
      // MPI reads the send rows. Even a receive-only swap must wait for the
      // initial clone or the preceding index_add_ to release its buffer.
      if (receive.is_cuda()) {
        const auto device = receive.device();
        const c10::impl::VirtualGuardImpl guard(device.type());
        guard.getStream(device).synchronize();
      }
      const auto type =
          receive.scalar_type() == torch::kFloat ? MPI_FLOAT : MPI_DOUBLE;
      MPI_Request request;
      if (receive.numel()) {
        MPI_Irecv(receive.data_ptr(), receive.numel(), type, source, 0, world,
                  &request);
      }
      if (send.numel()) {
        MPI_Send(send.data_ptr(), send.numel(), type, destination, 0, world);
      }
      if (receive.numel()) {
        MPI_Wait(&request, MPI_STATUS_IGNORE);
      }
      return;
    }
#endif
    // Self swaps share the current stream with the gather and accumulation.
    receive.copy_(send);
  }

  void finish() const {
#ifdef USE_MPI
    // During asymmetric swaps an empty subdomain may post no receive.
    // MPICH then has no local wait to drain eager-send acknowledgements
    // before MPI_Finalize. Every rank participates in this round trip.
    if (world != MPI_COMM_NULL) {
      MPI_Barrier(world);
    }
#endif
  }
};

// The caller owns the host arrays and per-swap row lists. Each vector
// can have its own stride. Forward swaps fill consecutive ghost rows,
// including rows that later swaps send.
struct BorderPlan {
  at::TensorAccessor<std::int64_t, 1> sendlist;
  at::TensorAccessor<int, 1> sendproc, recvproc, sendnum, recvnum;
  int nswap;
  int nlocal;
  int nghost;

  torch::Tensor indices(int swap, const torch::Device& device) const {
    auto* data = reinterpret_cast<int*>(sendlist[swap]);
    return torch::from_blob(data, {sendnum[swap]}, torch::kInt32).to(device);
  }

  void forward(const RowExchange& exchange, const torch::Tensor& rows) const {
    int offset = nlocal;
    for (int s = 0; s < nswap; ++s) {
      const auto send = sendnum[s]
                            ? rows.index_select(0, indices(s, rows.device()))
                            : rows.narrow(0, 0, 0);
      exchange.transfer(send, sendproc[s], rows.narrow(0, offset, recvnum[s]),
                        recvproc[s]);
      offset += recvnum[s];
    }
  }

  // Reverse the swap order and the direction of every message. A ghost
  // may contribute to another ghost before reaching its owner.
  void backward(const RowExchange& exchange, const torch::Tensor& rows) const {
    if (nswap == 0) {
      return;
    }
    int max_receive = 0;
    for (int s = 0; s < nswap; ++s) {
      max_receive = std::max(max_receive, sendnum[s]);
    }
    auto buffer = torch::empty({max_receive, rows.size(1)}, rows.options());
    int offset = nlocal + nghost;
    for (int s = nswap - 1; s >= 0; --s) {
      offset -= recvnum[s];
      const auto receive = buffer.narrow(0, 0, sendnum[s]);
      exchange.transfer(rows.narrow(0, offset, recvnum[s]), recvproc[s],
                        receive, sendproc[s]);
      if (sendnum[s]) {
        rows.index_add_(0, indices(s, rows.device()), receive);
      }
    }
    // Forward overwrites each ghost input. After accumulating its adjoint
    // on the owner, that input's derivative is zero. With no swaps the
    // forward is the identity and all derivatives pass through unchanged.
    if (nghost) {
      rows.slice(0, nlocal, nlocal + nghost).zero_();
    }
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
  TORCH_CHECK(rows.scalar_type() == torch::kFloat ||
                  rows.scalar_type() == torch::kDouble,
              "border_op expects float32 or float64 rows, got ",
              rows.scalar_type());
  const auto swaps = sendproc.numel();
  for (const auto* vector :
       {&sendlist, &sendproc, &recvproc, &sendnum, &recvnum}) {
    TORCH_CHECK(vector->device().is_cpu() && vector->numel() == swaps,
                "border_op expects CPU swap vectors of equal length");
  }
  TORCH_CHECK(nlocal.device().is_cpu() && nghost.device().is_cpu(),
              "border_op expects local and ghost counts on the CPU");
  const BorderPlan plan{sendlist.accessor<std::int64_t, 1>(),
                        sendproc.accessor<int, 1>(),
                        recvproc.accessor<int, 1>(),
                        sendnum.accessor<int, 1>(),
                        recvnum.accessor<int, 1>(),
                        static_cast<int>(swaps),
                        nlocal.item<int>(),
                        nghost.item<int>()};
  const RowExchange exchange(communicator);
  auto packed = exchange.pack(rows);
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
#ifdef USE_MPI
  const auto world = unpack_communicator(communicator_tensor);
  if (world != MPI_COMM_NULL) {
    std::int64_t local = *value_cpu.data_ptr<std::int64_t>();
    std::int64_t global_min = local;
    MPI_Allreduce(&local, &global_min, 1, MPI_INT64_T, MPI_MIN, world);
    return torch::full_like(value_cpu, global_min);
  }
#endif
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
TORCH_LIBRARY_IMPL(deepmd_export, CPU, m) {
  m.impl("border_op", border_op<false>);
  m.impl("border_op_backward", border_op<true>);
  m.impl("allreduce_min_int", allreduce_min_int);
}
#if defined(DEEPMD_TORCH_HAS_CUDA) || defined(DEEPMD_TORCH_HAS_ROCM)
TORCH_LIBRARY_IMPL(deepmd_export, CUDA, m) {
  m.impl("border_op", border_op<false>);
  m.impl("border_op_backward", border_op<true>);
  m.impl("allreduce_min_int", allreduce_min_int);
}
#endif
