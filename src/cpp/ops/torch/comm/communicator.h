// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Both encodings use an int64 CPU tensor with a single slot. A canonical
// graph passes the address of the caller's MPI_Comm. The communication
// program passes the handle by value. MPI_Comm can be an integer or pointer.

#pragma once

#include <c10/util/Exception.h>
#include <torch/types.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <numeric>
#include <tuple>
#include <vector>

#ifdef USE_MPI
#include <mpi.h>
#if defined(DEEPMD_MPI_HAS_CUDA_QUERY) && __has_include(<mpi-ext.h>)
#include <mpi-ext.h>
#endif
#endif

namespace deepmd {

/// The single int64 host slot held by ``communicator``.
inline std::int64_t communicator_slot(const torch::Tensor& communicator,
                                      const char* op) {
  TORCH_CHECK(communicator.device().is_cpu() &&
                  communicator.scalar_type() == torch::kInt64 &&
                  communicator.numel() == 1,
              op,
              ": the communicator must be an int64 CPU tensor of one element");
  return communicator.contiguous().data_ptr<std::int64_t>()[0];
}

/// The address held by ``communicator``, zero for a single process.
inline std::int64_t communicator_address(const torch::Tensor& communicator,
                                         const char* op) {
  const auto address = communicator_slot(communicator, op);
#ifndef USE_MPI
  TORCH_CHECK(
      !address, op,
      ": a communicator was given, but DeePMD-kit was built without MPI");
#endif
  return address;
}

#ifdef USE_MPI
/// Whether MPI has been initialized and has not yet been finalized.
inline bool mpi_active() {
  int initialized = 0;
  MPI_Initialized(&initialized);
  if (!initialized) {
    return false;
  }
  int finalized = 0;
  MPI_Finalized(&finalized);
  return finalized == 0;
}

// The communication program stores the native MPI_Comm value in one int64
// slot. A zero slot or MPI_COMM_NULL denotes a local exchange, even in an MPI
// process.
inline MPI_Comm communicator_from_value(const torch::Tensor& slot,
                                        const char* op = "border_op") {
  const auto value = communicator_slot(slot, op);
  if (!value) {
    return MPI_COMM_NULL;
  }
  MPI_Comm world;
  static_assert(sizeof(world) <= sizeof(value),
                "MPI_Comm must fit in one int64 slot");
  std::memcpy(&world, &value, sizeof(world));
  if (world == MPI_COMM_NULL) {
    return MPI_COMM_NULL;
  }
  TORCH_CHECK(mpi_active(), op,
              ": a communicator was given, but MPI is not active");
  return world;
}

/// Dereference a validated canonical address only while MPI is active.
inline MPI_Comm communicator_from_address(std::int64_t address,
                                          const char* op) {
  static_assert(sizeof(std::uintptr_t) <= sizeof(std::int64_t),
                "an address must fit in an int64 tensor");
  TORCH_CHECK(address != 0, op, ": the communicator holds no handle");
  TORCH_CHECK(mpi_active(), op,
              ": a communicator was given, but MPI is not active");
  return *reinterpret_cast<const MPI_Comm*>(
      static_cast<std::uintptr_t>(address));
}

/// Query the initialized MPI runtime once. Its CUDA extension cannot
/// establish support for HIP buffers exposed through the CUDA dispatch key.
inline bool mpi_reads_device_memory() {
#if defined(DEEPMD_TORCH_HAS_CUDA) && defined(DEEPMD_MPI_HAS_CUDA_QUERY)
  static const bool supported = MPIX_Query_cuda_support() == 1;
  return supported;
#else
  return false;
#endif
}
#endif

namespace border {

struct Partition {
  int rank = 0;
  int size = 1;
#ifdef USE_MPI
  MPI_Comm comm = MPI_COMM_NULL;
#endif

  static Partition canonical(const at::Tensor& slot) {
    const auto address = communicator_address(slot, "border_exchange");
#ifdef USE_MPI
    return Partition(address
                         ? communicator_from_address(address, "border_exchange")
                         : MPI_COMM_NULL);
#else
    return Partition();
#endif
  }

  static Partition host(const at::Tensor& slot) {
#ifdef USE_MPI
    return Partition(communicator_from_value(slot));
#else
    TORCH_CHECK(communicator_slot(slot, "border_op") == 0,
                "border_op: a communicator was given, but DeePMD-kit was built "
                "without MPI");
    return Partition();
#endif
  }

  void check(const at::Tensor& slot, const char* op) const {
    const auto address = communicator_address(slot, op);
#ifdef USE_MPI
    const auto requested =
        address ? communicator_from_address(address, op) : MPI_COMM_NULL;
    TORCH_CHECK(comm == requested, op,
                ": prepared plan belongs to a different partition");
#endif
  }

  Partition() = default;
#ifdef USE_MPI
  explicit Partition(MPI_Comm handle) : comm(handle) {
    if (comm != MPI_COMM_NULL) {
      TORCH_CHECK(mpi_active(),
                  "Border exchange requires an active MPI runtime");
      MPI_Comm_rank(comm, &rank);
      MPI_Comm_size(comm, &size);
    }
  }
#endif
};

/// Validate nonempty packet endpoints and identify local copies.
inline bool check_partners(const Partition& partition,
                           int dst,
                           int src,
                           int sent,
                           int received,
                           size_t s,
                           const char* op) {
  const bool self_send = sent > 0 && dst == partition.rank;
  const bool self_recv = received > 0 && src == partition.rank;
  TORCH_CHECK(self_send == self_recv, op, ": self swap ", s, " sends ", sent,
              " rows to rank ", dst, " and receives ", received,
              " rows from rank ", src);
  const bool self = (self_send && self_recv) || (!sent && !received);
  TORCH_CHECK((!sent || (dst >= 0 && dst < partition.size)) &&
                  (!received || (src >= 0 && src < partition.size)),
              op, ": invalid partners of swap ", s, " (", dst, ", ", src,
              ") for ", partition.size, " ranks");
  TORCH_CHECK(!self || sent == received, op, ": self swap ", s, " sends ", sent,
              " rows but receives ", received);
  return self;
}

/// Every participant must finish local work before any peer starts a
/// matching communication. Propagate a local failure to the whole partition
/// and preserve its diagnostic on the rank where it originated.
template <class Local>
void prepare_collectively(const Partition& partition,
                          Local local,
                          const char* op = "prepare_border_exchange") {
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
    TORCH_CHECK(failed == partition.size, op, " failed on partition rank ",
                failed);
    return;
  }
#endif
  local();
}

// Match packet lengths in stream order for each peer pair. Collective
// schedules also require equal swap indices for pruning and grouping.
// Host schedules may omit empty swaps but cannot wait in a cycle.
class PacketCounts {
 public:
#ifdef USE_MPI
  void reserve(const Partition& partition, int swaps) {
    partition_ = partition;
    if (partition.size > 1) {
      packets_.reserve(swaps);
    }
  }

  void append(int dst, int src, int sent, int received) {
    const int size = partition_.size;
    if (size <= 1) {
      return;
    }
    TORCH_CHECK((!sent || (dst >= 0 && dst < size)) &&
                    (!received || (src >= 0 && src < size)),
                "Invalid border exchange partners");
    // The upper word records the execution slot, the lower word its length.
    const auto key = static_cast<std::int64_t>(packets_.size()) << 32;
    packets_.push_back(
        {dst, src, sent ? key + sent : 0, received ? key + received : 0});
  }
#endif

  bool matches(const PacketCounts& other) const {
#ifdef USE_MPI
    return partition_.comm == other.partition_.comm &&
           packets_ == other.packets_;
#else
    return true;
#endif
  }

  void check(const char* op, bool aligned = false) const {
#ifdef USE_MPI
    const int rank = partition_.rank;
    const int size = partition_.size;
    const auto comm = partition_.comm;
    if (size <= 1) {
      return;
    }
    // The count exchange bounds the receive buffer even for a malformed
    // schedule. No process allocates between matching MPI operations.
    std::vector<int> sent, expected, incoming, send_offsets, receive_offsets;
    std::vector<std::int64_t> send, receive;
    prepare_collectively(
        partition_,
        [&] {
          sent.resize(size);
          expected.resize(size);
          for (const auto& packet : packets_) {
            if (packet.sent) {
              ++sent[packet.dst];
            }
            if (packet.received) {
              ++expected[packet.src];
            }
          }
          incoming.resize(size);
          send_offsets.resize(size);
          receive_offsets.resize(size);
          std::exclusive_scan(sent.begin(), sent.end(), send_offsets.begin(),
                              0);
          std::exclusive_scan(expected.begin(), expected.end(),
                              receive_offsets.begin(), 0);
          send.resize(packets_.size());
          receive.resize(packets_.size());
          auto cursor = send_offsets;
          for (const auto& packet : packets_) {
            if (packet.sent) {
              send[cursor[packet.dst]++] = packet.sent;
            }
          }
        },
        op);
    MPI_Alltoall(sent.data(), 1, MPI_INT, incoming.data(), 1, MPI_INT, comm);
    prepare_collectively(
        partition_,
        [&] {
          TORCH_CHECK(incoming == expected, op,
                      ": unmatched packet counts on rank ", rank);
        },
        op);
    MPI_Alltoallv(send.data(), sent.data(), send_offsets.data(), MPI_INT64_T,
                  receive.data(), expected.data(), receive_offsets.data(),
                  MPI_INT64_T, comm);
    // Vote once on the normal aligned path. A positive value identifies
    // a malformed receiver. Zero requests a host ordering check.
    int status = -1;
    for (const auto& packet : packets_) {
      if (!packet.received) {
        continue;
      }
      const auto actual = receive[receive_offsets[packet.src]++];
      if (packet.received == actual) {
        continue;
      }
      if (aligned || static_cast<std::uint32_t>(packet.received) !=
                         static_cast<std::uint32_t>(actual)) {
        status = rank + 1;
        break;
      }
      status = 0;
    }
    MPI_Allreduce(MPI_IN_PLACE, &status, 1, MPI_INT, MPI_MAX, comm);
    TORCH_CHECK(status <= 0, op, ": mismatched border packet on rank ",
                status - 1);
    if (!status) {
      check_order(op);
    }
#endif
  }

#ifdef USE_MPI
 private:
  // A swap posts both directions before waiting. Simulate these requests
  // without assuming buffered sends. Once a pair matches, both endpoints
  // can complete it independently of the other direction in their swaps.
  // Each iteration retires a message or proves a circular wait.
  void check_order(const char* op) const {
    std::vector<int> peers;
    prepare_collectively(
        partition_,
        [&] { peers.resize(2 * static_cast<size_t>(partition_.size)); }, op);
    size_t next = 0;
    int pending[] = {-1, -1};
    for (;;) {
      while (pending[0] < 0 && pending[1] < 0 && next < packets_.size()) {
        const auto& packet = packets_[next++];
        pending[0] = packet.sent ? packet.dst : -1;
        pending[1] = packet.received ? packet.src : -1;
      }
      MPI_Allgather(pending, 2, MPI_INT, peers.data(), 2, MPI_INT,
                    partition_.comm);
      bool complete = true, progress = false;
      for (int rank = 0; rank < partition_.size; ++rank) {
        const int dst = peers[2u * rank];
        complete &= dst < 0 && peers[2u * rank + 1] < 0;
        if (dst >= 0 && peers[2u * dst + 1] == rank) {
          progress = true;
          if (rank == partition_.rank) {
            pending[0] = -1;
          }
          if (dst == partition_.rank) {
            pending[1] = -1;
          }
        }
      }
      if (complete) {
        return;
      }
      TORCH_CHECK(progress, op, ": circular wait in border swap order");
    }
  }

  Partition partition_;
  struct Packet {
    int dst, src;
    std::int64_t sent, received;

    bool operator==(const Packet& other) const {
      return std::tie(dst, src, sent, received) ==
             std::tie(other.dst, other.src, other.sent, other.received);
    }
  };
  std::vector<Packet> packets_;
#endif
};

#ifdef USE_MPI

// Messages larger than an MPI int count are split into ordered chunks
// with the same tag. Receives precede sends in both exchange layouts.
template <class Requests>
void post(const at::Tensor& buffer,
          std::int64_t offset,
          std::int64_t length,
          int peer,
          int tag,
          bool receive,
          MPI_Comm comm,
          Requests& requests) {
  const auto type = buffer.scalar_type() == at::kFloat ? MPI_FLOAT : MPI_DOUBLE;
  while (length > 0) {
    const int count =
        std::min<std::int64_t>(length, std::numeric_limits<int>::max());
    auto* data =
        static_cast<char*>(buffer.data_ptr()) + offset * buffer.element_size();
    requests.emplace_back();
    if (receive) {
      MPI_Irecv(data, count, type, peer, tag, comm, &requests.back());
    } else {
      MPI_Isend(data, count, type, peer, tag, comm, &requests.back());
    }
    length -= count;
    offset += count;
  }
}
#endif

}  // namespace border
}  // namespace deepmd
