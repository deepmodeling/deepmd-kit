// SPDX-FileCopyrightText: 2026 The DeePMD-kit contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#ifndef DP_LMP_RESIDENT_HOST_WAIT_H
#define DP_LMP_RESIDENT_HOST_WAIT_H

#include <cuda_runtime.h>
#include <mpi.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>

#include "kokkos_type.h"

namespace LAMMPS_NS::deepmd_resident {

// Resolve each pinned allocation in the current CUDA context before
// recording any kernel that will read or publish through it.
template <class T>
T* device_alias(T* host) {
  T* result = nullptr;
  if (host && cudaHostGetDevicePointer(&result, host, 0) != cudaSuccess) {
    cudaGetLastError();
    return nullptr;
  }
  return result;
}

// A successful launch only enqueues the producer. It can still fail before
// it publishes a ticket. Once peers own a slot it cannot safely be retried.
class HostWait {
  using Clock = std::chrono::steady_clock;
  unsigned polls_ = 0;
  Clock::time_point start_ = Clock::now();
  Clock::time_point probe_ = start_ + std::chrono::milliseconds(1);

 public:
  static constexpr int timeout_ms = 30000;

  void poll(MPI_Comm comm, const char* stage) {
    if (++polls_ & 1023) {
      return;
    }
    const auto now = Clock::now();
    if (now < probe_) {
      return;
    }
    probe_ = now + std::chrono::milliseconds(1);
    const bool expired = now - start_ >= std::chrono::milliseconds(timeout_ms);
    const auto status = cudaStreamQuery(LMPDeviceType().cuda_stream());
    const bool failed = status != cudaSuccess && status != cudaErrorNotReady;
    if (expired || failed) {
      int rank = -1;
      MPI_Comm_rank(comm, &rank);
      std::fprintf(stderr, "Resident rank %d waiting for %s: %s\n", rank, stage,
                   failed ? cudaGetErrorString(status) : "publication timeout");
      MPI_Abort(comm, MPI_ERR_OTHER);
      std::abort();
    }
  }
};

// Graphs may still refer to mapped panels and halo storage when a run
// unwinds. Bound the poll before entering the final stream fence.
inline void retire_stream(MPI_Comm comm) {
  const auto stream = LMPDeviceType().cuda_stream();
  HostWait wait;
  while (cudaStreamQuery(stream) == cudaErrorNotReady) {
    wait.poll(comm, "graph retirement");
  }
  const auto status = cudaStreamSynchronize(stream);
  if (status != cudaSuccess) {
    std::fprintf(stderr, "Resident stream retirement failed: %s\n",
                 cudaGetErrorString(status));
    MPI_Abort(comm, MPI_ERR_OTHER);
    std::abort();
  }
}

}  // namespace LAMMPS_NS::deepmd_resident
#endif
