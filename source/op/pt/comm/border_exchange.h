// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Border exchange of a domain-decomposed system: the forward communication of
// border_op, with the send lists on the device of the rows, and its reverse,
// which accumulates the halo rows onto their atoms.
//
// The node set of a domain holds its owned rows first, then its halo rows,
// which are images of atoms that other swaps deliver. A plan describes the
// swaps of a LAMMPS brick decomposition in model-node space:
//
//   swaps       int32 CPU tensor of shape (nswap, kBorderSwapColumns). Swap s
//               sends ``swaps[s, kBorderSendCount]`` rows to rank
//               ``swaps[s, kBorderSendRank]`` and receives
//               ``swaps[s, kBorderReceiveCount]`` rows from rank
//               ``swaps[s, kBorderReceiveRank]`` into the consecutive rows
//               from ``swaps[s, kBorderFirstReceive]``. The first swap
//               receives into the first halo row, every further swap into the
//               row after those of the swap before it, and the swaps together
//               fill every halo row.
//   send_nodes  int32 tensor on the device of the rows holding the rows sent
//               in every swap, the swaps concatenated in order. A swap may
//               send a halo row that an earlier swap received.
//   communicator int64 CPU tensor of one element holding the address of the
//               MPI_Comm handle of the caller (communicator.h), zero for a
//               single process, whose swaps are all self swaps.
//
// A self swap, whose two ranks are this rank, copies the rows in place. The
// swaps run in order, so the halo rows of an image of an image are filled
// after the rows they copy. Messages of zero rows are never posted, so a rank
// whose swaps carry no rows need not take part.
//
// For immutable plans, deepmd::prepare_border_exchange returns a swap tensor
// whose storage owns the validated schedule and packed buffers. The second
// result indicates whether the partition can collectively attempt NCCL
// activation. MPI serves the plan until activate_border_transport succeeds.
// Activation returns 0 for MPI, 1 for an eager device exchange before
// capture, or 2 when the entire partition has warmed the current traffic.
// All ranks of the caller's partition prepare collectively
// at a border rebuild. The optional device mask marks every ghost the model
// may read before the next rebuild. Only those ghosts and their forwarding
// paths are exchanged, without changing the indices of any model row. Each
// rank supplies the same number of swaps, including empty swaps. Plans remain
// live until all CUDA graphs that reference them have been destroyed.
//
// The operators deepmd::border_exchange and deepmd::border_exchange_backward
// expose the exchange to autograd: the first returns a copy of its rows with
// the halo rows refreshed, the second is its vector-Jacobian product.

#pragma once

#include <cstdint>

namespace at {
class Tensor;
}

namespace deepmd {

/// Contiguous fields of one node set. Each nonempty field stores all nodes,
/// owned rows first. Peers agree on the widths and order of the fields.
/// A packet concatenates the fields, each in swap order, preserving the
/// native row stride of each field without padding the wire format.
template <typename T>
struct BorderMatrix {
  T* data;
  std::int64_t width;
};

constexpr int kBorderFieldCount = 3;

template <typename T>
struct BorderRows {
  BorderMatrix<T> fields[kBorderFieldCount];
};

using BorderField = BorderMatrix<float>;
using BorderFields = BorderRows<float>;

/// The prepared receiver order on the model device. Inner rows read only
/// owned sources and receive no reverse additions. Each part is ascending.
/// A known split with null rows has too little independent work to overlap.
struct RowSplit {
  const int* rows = nullptr;
  const int* counts = nullptr;
  int inner = 0;
  int border = 0;
  bool known = false;
};

/// Borrow the device order and the two counts for the lifetime of the plan.
RowSplit border_row_split(const at::Tensor& swaps);

/// Whether the forward exchange leaves any input halo rows untouched.
bool border_has_pruned_rows(const at::Tensor& swaps);

/// Reserve the largest float32 packet of a prepared plan before capture.
void reserve_border_exchange(const at::Tensor& swaps, std::int64_t width);

/// The collective transport is selected independently of local packet counts.
bool border_uses_nccl(const at::Tensor& swaps);

/// Whether a host wait is necessary to communicate device rows.
bool border_waits_on_host(const at::Tensor& swaps,
                          const at::Tensor& communicator);

/// Whether the partition can pass device buffers directly to MPI.
bool border_device_mpi(const at::Tensor& swaps);

/// Device collectives share the lifetime and transport of a prepared halo.
/// False selects the ordinary MPI exchange outside a device replay.
/// Gather concatenates the owners in rank order. Its transpose returns
/// one contribution per rank for each local row in that same order.
enum class RowExchange { Gather, Transpose };
bool border_exchange_rows(const at::Tensor& swaps,
                          const double* send,
                          double* receive,
                          const std::int64_t* offsets,
                          std::int64_t width,
                          RowExchange direction);

bool border_sum(const at::Tensor& swaps,
                const double* local,
                double* total,
                std::int64_t count);

/// Number of ranks in this partition sharing the host's memory.
int border_local_ranks(const at::Tensor& swaps, const at::Tensor& communicator);

/// Exchange the fields in place on the device of the send list. A reverse
/// exchange accumulates every received contribution into its original row.
void border_exchange(BorderFields rows,
                     const at::Tensor& send_nodes,
                     const at::Tensor& swaps,
                     const at::Tensor& communicator,
                     bool reverse);

void border_exchange(BorderRows<double> rows,
                     const at::Tensor& send_nodes,
                     const at::Tensor& swaps,
                     const at::Tensor& communicator,
                     bool reverse);

/// Columns of a row of the swap table of a border plan.
enum BorderSwapColumn : int {
  kBorderSendRank = 0,
  kBorderReceiveRank = 1,
  kBorderSendCount = 2,
  kBorderReceiveCount = 3,
  kBorderFirstReceive = 4,
  kBorderSwapColumns = 5,
};

/// Check that a border plan fills the halo rows of a node set of
/// ``node_count`` rows, that its send list holds the rows of every swap and
/// that its communicator is well formed, and return the owned row count of
/// the node set: the first row the first swap receives into, or
/// ``node_count`` for a plan without swaps. ``op`` names the caller in the
/// error messages.
std::int64_t check_border_plan(const at::Tensor& send_nodes,
                               const at::Tensor& swaps,
                               const at::Tensor& communicator,
                               std::int64_t node_count,
                               const char* op);

/// Replace requested halo rows of a contiguous float32 or float64 matrix
/// of shape (node_count, W) on the host or a CUDA device, by the row of the
/// atom each images. MPI waits for the pack of each independent group of
/// swaps. NCCL orders its communication stream with the caller's stream.
void border_exchange(const at::Tensor& rows,
                     const at::Tensor& send_nodes,
                     const at::Tensor& swaps,
                     const at::Tensor& communicator);

/// The reverse of border_exchange: add every halo row of ``rows`` onto the row
/// of the atom it images, swap by swap in reverse order, so that a halo row
/// that a later swap sent on receives the additions of its own images before
/// it adds onto the row it was copied from. The halo rows keep their values.
/// Within one swap, additions onto the same row follow send-list order.
void border_accumulate(const at::Tensor& rows,
                       const at::Tensor& send_nodes,
                       const at::Tensor& swaps,
                       const at::Tensor& communicator);

}  // namespace deepmd
