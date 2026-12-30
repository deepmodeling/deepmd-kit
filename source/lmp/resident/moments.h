// SPDX-FileCopyrightText: 2026 The DeePMD-kit contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#ifndef DP_LMP_RESIDENT_MOMENTS_H
#define DP_LMP_RESIDENT_MOMENTS_H

#include <mpi.h>
#if defined(KOKKOS_ENABLE_CUDA) && !defined(MPI_STUBS) && MPI_VERSION >= 3
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda/atomic>
#include <exception>
#include <limits>

#include "host_wait.h"
#include "leader_plan.h"
#include "node_panel.h"
#ifdef DP_LMP_UCP
#include "ucp.h"
#endif

namespace LAMMPS_NS::deepmd_resident {

// The graph reduces each GPU's atoms and publishes one row to its node.
// One host rank adds the rows in rank order and joins the global reduction.
class MomentPanel {
  using Word = std::uint64_t;
  using Host = std::atomic_ref<Word>;
  using System = cuda::atomic_ref<Word, cuda::thread_scope_system>;
  static constexpr int capacity = 13;
  static constexpr Word failed = Word{1} << 63;

  // The GPU cannot publish its next row until its host has consumed the
  // previous result and released the affine map. One slot per rank suffices.
  struct Row {
    Word ready, offer, pad;
    double value[capacity];
    // Per-rank output must survive a subsequent scalar displacement vote.
    double tally[7], pad_tail;
  };

 public:
  struct Gate {
    Row* rows{};
    Word* sequence{};
    Word timeout{};
    int me{}, size{}, count{}, sums{};
    bool network{};

    __device__ double* tally() const { return rows[me].tally; }

    // Called by the whole block after the local reduction.
    __device__ void publish(const double* local) const {
      if (threadIdx.x < unsigned(count)) {
        rows[me].value[threadIdx.x] = local[threadIdx.x];
      }
      __syncthreads();
      if (!threadIdx.x) {
        order_aliases();
        System(rows[me].ready).store(++*sequence, cuda::memory_order_release);
      }
    }
  };

  MomentPanel() = default;
  MomentPanel(const MomentPanel&) = delete;
  MomentPanel& operator=(const MomentPanel&) = delete;
  ~MomentPanel() {
    if (!std::uncaught_exceptions()) {
      close();
    }
  }

  Gate gate() const { return gate_; }
  const double* host_sum() const { return answer_; }
  const double* host_tally() const { return host_[gate_.me].tally; }
  int ucp_count[2]{}, mpi_count[2]{};
  bool direct_sum() const { return ucp_count[0] != 0; }

  // Collective on the simulation communicator. The count is fixed for
  // the lifetime of all captured graphs that refer to this panel.
  bool bind(MPI_Comm world, int sums, bool predict) {
    const int count = sums + int(predict);
    // Every driver has retired its stream before releasing this layout.
    // Reuse the published sequence and its matching host ticket together.
    if (node_ != MPI_COMM_NULL) {
      int same = world_ == world && gate_.count == count && gate_.sums == sums;
      check(MPI_Allreduce(MPI_IN_PLACE, &same, 1, MPI_INT, MPI_MIN, world));
      if (same) {
        return true;
      }
    }
    close();
    world_ = world;
    check(MPI_Comm_rank(world_, &rank_));
    int device = 0, rate = 0;
    cudaDeviceProp properties{};
    bool ok =
        sums > 0 && count <= capacity && Host::is_always_lock_free &&
        success(cudaGetDevice(&device)) &&
        success(cudaGetDeviceProperties(&properties, device)) &&
        properties.major >= 7 && properties.canMapHostMemory &&
        properties.unifiedAddressing &&
        success(cudaDeviceGetAttribute(&rate, cudaDevAttrClockRate, device)) &&
        rate > 0;
    int bounds[2] = {ok ? count : 0, ok ? -count : 0};
    check(MPI_Allreduce(MPI_IN_PLACE, bounds, 2, MPI_INT, MPI_MIN, world_));
    if (!bounds[0] || bounds[0] != -bounds[1]) {
      return false;
    }

    check(MPI_Comm_split_type(world_, MPI_COMM_TYPE_SHARED, rank_,
                              MPI_INFO_NULL, &node_));
    check(MPI_Comm_rank(node_, &gate_.me));
    check(MPI_Comm_size(node_, &gate_.size));
    check(
        MPI_Comm_split(world_, gate_.me ? MPI_UNDEFINED : 0, rank_, &leaders_));
    int global = 0;
    check(MPI_Comm_size(world_, &global));
    gate_.network = global != gate_.size;
    gate_.timeout = Word(rate) * HostWait::timeout_ms;
    gate_.count = count;
    gate_.sums = sums;
    const auto bytes = (Word(gate_.size) + 1) * sizeof(Row);
    if (!agree(bytes <= Word(std::numeric_limits<MPI_Aint>::max()))) {
      return false;
    }

    void* own = nullptr;
    check(MPI_Win_allocate_shared(gate_.me ? 0 : MPI_Aint(bytes), 1,
                                  MPI_INFO_NULL, node_, &own, &window_));
    check(MPI_Win_lock_all(0, window_));
    int unit = 0, present = 0, *model = nullptr;
    MPI_Aint extent = 0;
    check(MPI_Win_shared_query(window_, 0, &extent, &unit, &host_));
    check(MPI_Win_get_attr(window_, MPI_WIN_MODEL, &model, &present));
    if (!agree(host_ && extent == MPI_Aint(bytes) && unit == 1 && present &&
               model && *model == MPI_WIN_UNIFIED &&
               std::uintptr_t(host_) % Host::required_alignment == 0)) {
      return false;
    }
    if (!gate_.me) {
      std::memset(host_, 0, bytes);
    }
    check(MPI_Win_sync(window_));
    check(MPI_Barrier(node_));
    check(MPI_Win_sync(window_));
    pinned_ = success(cudaHostRegister(host_, bytes, cudaHostRegisterMapped));
    ok = pinned_ && success(cudaHostGetDevicePointer(&gate_.rows, host_, 0)) &&
         success(cudaMalloc(&gate_.sequence, sizeof(Word))) &&
         success(cudaMemset(gate_.sequence, 0, sizeof(Word)));
    if (!agree(ok)) {
      return false;
    }
    if (gate_.network && !gate_.me) {
      int rank = 0, size = 0;
      check(MPI_Comm_rank(leaders_, &rank));
      check(MPI_Comm_size(leaders_, &size));
      leaders.build(rank, size);
#ifdef DP_LMP_UCP
      exchange.bind_sum(leaders_, leaders);
#endif
    }
    return true;
  }

  // Every rank calls once per submitted sum, before synchronizing its
  // stream. Normal host memory keeps GPU-aware MPI out of the live graph.
  void progress(bool maximum = false, bool offer = false) {
    if (!host_ || ++ticket_ >= failed) {
      fatal("invalid sequence");
    }
    Row& result = host_[gate_.size];
    const int width = maximum ? 1 : gate_.count;
    const bool mixed = !maximum && gate_.count > gate_.sums;
    if (mixed) {
      // A CPU offer belongs to the same ticket as the GPU row. Missing
      // references veto the bound on every node in the existing reduction.
      Host(host_[gate_.me].offer)
          .store(ticket_ | (offer ? 0 : failed), std::memory_order_release);
    }
    if (!gate_.me) {
      double sum[capacity] = {};
      for (int p = 0; p < gate_.size; ++p) {
        wait(host_[p]);
        for (int i = 0; i < width; ++i) {
          const auto value = host_[p].value[i];
          sum[i] = (maximum || i >= gate_.sums) ? std::max(sum[i], value)
                                                : sum[i] + value;
        }
        if (mixed && !accepted(host_[p])) {
          sum[gate_.sums] = std::numeric_limits<double>::infinity();
        }
      }
#ifdef DP_LMP_UCP
      if (exchange.active()) {
        exchange.reduce(leaders, sum, answer_, width, maximum, mixed);
        ++ucp_count[maximum];
      } else
#endif
          if (gate_.network) {
        leaders.reduce(
            sum, answer_, width, maximum,
            [&](int peer, const double* send, double* recv) {
              check(MPI_Sendrecv(send, send ? width : 0, MPI_DOUBLE,
                                 send ? peer : MPI_PROC_NULL, 0, recv,
                                 recv ? width : 0, MPI_DOUBLE,
                                 recv ? peer : MPI_PROC_NULL, 0, leaders_,
                                 MPI_STATUS_IGNORE));
            },
            mixed);
        ++mpi_count[maximum];
      }
      std::copy_n(sum, width, answer_);
      std::copy_n(answer_, width, result.value);
      Host(result.ready).store(ticket_, std::memory_order_release);
    } else {
      wait(result);
      std::copy_n(result.value, width, answer_);
    }
  }

  // All graph references must be retired before release.
  void close() {
    if (node_ == MPI_COMM_NULL) {
      return;
    }
    if (gate_.sequence) {
      if (cudaDeviceSynchronize() != cudaSuccess) {
        fatal("device synchronization");
      }
      if (cudaFree(gate_.sequence) != cudaSuccess) {
        fatal("sequence release");
      }
    }
    check(MPI_Barrier(node_));
    if (pinned_ && cudaHostUnregister(host_) != cudaSuccess) {
      fatal("unregister");
    }
    if (window_ != MPI_WIN_NULL) {
      check(MPI_Win_unlock_all(window_));
      check(MPI_Win_free(&window_));
    }
    if (leaders_ != MPI_COMM_NULL) {
#ifdef DP_LMP_UCP
      exchange.clear();
#endif
      check(MPI_Comm_free(&leaders_));
    }
    check(MPI_Comm_free(&node_));
    pinned_ = false;
    host_ = nullptr;
    ticket_ = 0;
    gate_ = {};
    leaders = {};
  }

 private:
  MPI_Comm world_ = MPI_COMM_NULL, node_ = MPI_COMM_NULL,
           leaders_ = MPI_COMM_NULL;
  MPI_Win window_ = MPI_WIN_NULL;
  int rank_ = 0;
  Gate gate_{};
  Row* host_ = nullptr;
  Word ticket_ = 0;
  LeaderPlan leaders;
  double answer_[capacity]{};
  bool pinned_ = false;
#ifdef DP_LMP_UCP
  WireImpl::UcpWire exchange;
#endif

  static bool success(cudaError_t status) {
    if (status == cudaSuccess) {
      return true;
    }
    cudaGetLastError();
    return false;
  }

  bool agree(bool valid) {
    int ok = valid;
    check(MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, world_));
    if (!ok) {
      close();
    }
    return ok;
  }

  [[noreturn]] void fatal(const char* reason) const {
    std::fprintf(stderr,
                 "Moment reduction failed on rank %d at step %llu (%s)\n",
                 rank_, static_cast<unsigned long long>(ticket_), reason);
    MPI_Abort(world_, 77);
    std::abort();
  }

  void check(int status) const {
    if (status != MPI_SUCCESS) {
      fatal("MPI failure");
    }
  }

  bool accepted(Row& row) const {
    Word value = Host(row.offer).load(std::memory_order_acquire);
    if ((value & ~failed) != ticket_) {
      HostWait progress;
      do {
        progress.poll(world_, "sample offer");
        value = Host(row.offer).load(std::memory_order_acquire);
      } while ((value & ~failed) != ticket_);
    }
    return !(value & failed);
  }

  void wait(Row& row) const {
    if (Host(row.ready).load(std::memory_order_acquire) == ticket_) {
      return;
    }
    HostWait progress;
    for (;;) {
      const Word seen = Host(row.ready).load(std::memory_order_acquire);
      if (seen == ticket_) {
        return;
      }
      if (seen > ticket_) {
        fatal("out-of-order publication");
      }
      progress.poll(world_, "moment reduction");
    }
  }
};

}  // namespace LAMMPS_NS::deepmd_resident
#endif
#endif
