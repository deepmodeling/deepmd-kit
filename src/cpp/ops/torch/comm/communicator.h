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
  return communicator_slot(communicator, op);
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

/// Every participant must finish local work before any peer starts a
/// matching communication. Propagate a local failure to the whole partition
/// and preserve its diagnostic on the rank where it originated.
template <class Partition, class Local>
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
