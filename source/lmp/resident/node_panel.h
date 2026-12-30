// SPDX-FileCopyrightText: 2026 The DeePMD-kit contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

#ifndef DP_LMP_RESIDENT_NODE_PANEL_H
#define DP_LMP_RESIDENT_NODE_PANEL_H

#include <mpi.h>
#if defined(KOKKOS_ENABLE_CUDA) && defined(MPI_VERSION) && MPI_VERSION >= 3 && \
    !defined(MPI_STUBS)

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cuda/atomic>
#include <exception>
#include <limits>
#include <vector>

namespace LAMMPS_NS::deepmd_resident {

// The panel is disabled on devices without alias-fence support. A fat
// binary may also contain an older target which must compile this file.
__device__ inline void order_aliases() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("fence.proxy.alias;" ::: "memory");
#endif
}

// Receiver-owned XYZ rows. Alternate X and F phases on one ordered stream.
// Every active peer needs an acquire even when it sent no rows this phase.
// An X-only caller closes the phase with fence() after its last X read.
class NodePanel {
  using Word = std::uint64_t;
  static constexpr Word failed = Word{1} << 63;
  static constexpr Word page = 4096 / sizeof(Word);
  struct State {
    Word sequence;
    unsigned arrivals, fault;
  };
  struct Route {
    int slot = -1;
    bool direct = false;
    double *xs{}, *xr{}, *fs{}, *fr{};
  };

 public:
  struct Gate {
    State* state{};
    Word* mailbox{};
    Word pitch{};
    unsigned* ready{};
    int* peers{};
    int me{}, count{};

    // Every thread of the one-dimensional pack kernel calls this last.
    // The last arriving block acquires all earlier blocks' payloads.
    __device__ void publish() const {
      if (!blockIdx.x) {
        for (int i = threadIdx.x; i < count; i += blockDim.x) {
          ready[i] = 0;
        }
      }
      __syncthreads();
      if (threadIdx.x) {
        return;
      }
      // All CTAs are in one memory synchronization domain. Their release
      // sequence is acquired by the last CTA before its cumulative system
      // release (CUDA Programming Guide, Memory Fence Interference).
      Device blocks(state->arrivals);
      if (blocks.fetch_add(1, cuda::memory_order_acq_rel) + 1 != gridDim.x) {
        return;
      }
      blocks.store(0, cuda::memory_order_relaxed);
      if (state->fault) {
        return;
      }
      const Word next = state->sequence + 1;
      if (next & failed) {
        reject(me);
        return;
      }
      state->sequence = next;
      // An IPC import and its owner's allocation may use distinct virtual
      // addresses. Order the payload aliases before publishing a new epoch.
      order_aliases();
      System(mailbox[pitch * me]).store(next, cuda::memory_order_release);
    }

    // The slot is uniform across a block. All its threads call acquire
    // before reading the payload. Multiple blocks may share one slot.
    __device__ bool acquire(int slot) const {
      if (slot == -1) {
        return true;
      }
      return !__syncthreads_or(!threadIdx.x && !wait_one(slot));
    }

    __device__ void empty_phase() const {
      publish();
      __syncthreads();
      for (int i = threadIdx.x; i < count; i += blockDim.x) {
        wait_one(i);
      }
    }

   private:
    using Device = cuda::atomic_ref<unsigned, cuda::thread_scope_device>;
    using System = cuda::atomic_ref<Word, cuda::thread_scope_system>;

    __device__ void reject(int peer) const {
      unsigned clear = 0;
      if (Device(state->fault)
              .compare_exchange_strong(clear, unsigned(peer + 1),
                                       cuda::memory_order_relaxed)) {
        System(mailbox[pitch * me])
            .store(failed | Word(peer + 1), cuda::memory_order_release);
      }
    }

    __device__ bool wait_one(int slot) const {
      if (unsigned(slot) >= unsigned(count)) {
        reject(me);
        return false;
      }
      const int peer = peers[slot];
      // This cache is private to the receiving device. The elected block
      // acquires the peer's publication at system scope below. Its device
      // release then orders the remaining CTAs in this same launch.
      Device flag(ready[slot]);
      unsigned idle = 0;
      if (flag.compare_exchange_strong(idle, 1, cuda::memory_order_relaxed)) {
        System word(mailbox[pitch * peer]);
        const Word stamp = state->sequence;
        for (;;) {
          const Word seen = word.load(cuda::memory_order_acquire);
          if (!stamp || (seen & failed)) {
            reject(peer);
            flag.store(3, cuda::memory_order_release);
            return false;
          }
          if (seen >= stamp) {
            break;
          }
        }
        order_aliases();
        flag.store(2, cuda::memory_order_release);
        return true;
      }
      for (;;) {
        const unsigned status = flag.load(cuda::memory_order_acquire);
        if (status >= 2) {
          return status == 2;
        }
      }
    }
  };

  NodePanel() = default;
  NodePanel(const NodePanel&) = delete;
  NodePanel& operator=(const NodePanel&) = delete;
  ~NodePanel() {
    if (!std::uncaught_exceptions()) {
      close();
    }
  }

  int leader(MPI_Comm world) {
    if (node_ == MPI_COMM_NULL) {
      int rank;
      check(world, MPI_Comm_rank(world, &rank));
      check(world, MPI_Comm_split_type(world, MPI_COMM_TYPE_SHARED, rank,
                                       MPI_INFO_NULL, &node_));
      check(node_, MPI_Comm_rank(node_, &gate_.me));
      int n;
      check(node_, MPI_Comm_size(node_, &n));
      ranks_.resize(n);
      check(node_,
            MPI_Allgather(&rank, 1, MPI_INT, ranks_.data(), 1, MPI_INT, node_));
    }
    return ranks_.front();
  }

  // Prepare before launching a segment that can wait on its host's vote.
  void prepare_votes(MPI_Comm world) {
    if (!votes_ready_) {
      check(world, MPI_Comm_split(world, gate_.me ? MPI_UNDEFINED : 0,
                                  ranks_.front(), &leaders_));
      votes_ready_ = true;
    }
  }

  bool any_moved(int local) const {
    int moved = 0;
    check(node_, MPI_Reduce(&local, &moved, 1, MPI_INT, MPI_MAX, 0, node_));
    if (!gate_.me) {
      check(leaders_,
            MPI_Allreduce(MPI_IN_PLACE, &moved, 1, MPI_INT, MPI_MAX, leaders_));
    }
    check(node_, MPI_Bcast(&moved, 1, MPI_INT, 0, node_));
    return moved != 0;
  }

  // Counts are rows, indexed by world rank. Remote entries belong to
  // the caller's inter-node transport. Rebind only after retiring graphs.
  bool bind(MPI_Comm world,
            const std::vector<int>& xsend,
            const std::vector<int>& xrecv) {
    int rank, size;
    check(world, MPI_Comm_rank(world, &rank));
    check(world, MPI_Comm_size(world, &size));
    leader(world);
    bool valid = xsend.size() == size_t(size) && xrecv.size() == size_t(size);
    Word words = 0, needed;
    if (valid) {
      for (int r : ranks_) {
        valid = valid && xsend[r] >= 0 && xrecv[r] >= 0;
        words += 3 * (Word(xsend[r]) + Word(xrecv[r]));
      }
    }
    check(node_,
          MPI_Allreduce(&words, &needed, 1, MPI_UINT64_T, MPI_MAX, node_));
    valid = all(node_, valid && needed <= INT_MAX);
    if (valid && window_ != MPI_WIN_NULL && needed > stride_) {
      release();
    }
    if (valid && window_ == MPI_WIN_NULL) {
      stride_ = (needed + needed / 4 + page - 1) / page * page;
      valid = setup(rank, size, ranks_.size(), xsend, xrecv);
    }
    if (valid) {
      valid = map_rows(xsend, xrecv);
    }
    if (all(world, valid)) {
      return true;
    }
    close();
    return false;
  }

  bool direct(int rank) const { return route(rank).direct; }
  int slot(int rank) const { return route(rank).slot; }
  double* x_send(int rank) const { return route(rank).xs; }
  double* x_recv(int rank) const { return route(rank).xr; }
  double* f_send(int rank) const { return route(rank).fs; }
  double* f_recv(int rank) const { return route(rank).fr; }
  Gate gate() const { return gate_; }
  cudaError_t fence(cudaStream_t stream) const;

  // A peer fault is sticky. Check after synchronization before accepting
  // results.
  void check_error() const {
    if (!gate_.state) {
      return;
    }
    const Word value = std::atomic_ref<Word>(host_[gate_.pitch * gate_.me])
                           .load(std::memory_order_acquire);
    if (value & failed) {
      fatal(node_);
    }
  }

  // Collective. Imports close before their matching allocation is released.
  void close() {
    if (node_ == MPI_COMM_NULL) {
      return;
    }
    release();
    if (leaders_ != MPI_COMM_NULL) {
      check(node_, MPI_Comm_free(&leaders_));
    }
    votes_ready_ = false;
    MPI_Comm old = node_;
    check(old, MPI_Comm_free(&node_));
    ranks_.clear();
  }

 private:
  void release() {
    if (gate_.state && cudaDeviceSynchronize() != cudaSuccess) {
      fatal(node_);
    }
    check_error();
    check(node_, MPI_Barrier(node_));
    for (void* p : imports_) {
      if (p && cudaIpcCloseMemHandle(p) != cudaSuccess) {
        fatal(node_);
      }
    }
    check(node_, MPI_Barrier(node_));
    if (local_ && cudaFree(local_) != cudaSuccess) {
      fatal(node_);
    }
    if (gate_.state && cudaFree(gate_.state) != cudaSuccess) {
      fatal(node_);
    }
    if (pinned_ && cudaHostUnregister(host_) != cudaSuccess) {
      fatal(node_);
    }
    if (window_ != MPI_WIN_NULL) {
      check(node_, MPI_Win_unlock_all(window_));
      check(node_, MPI_Win_free(&window_));
    }
    stride_ = 0;
    routes_.clear();
    imports_.clear();
    const int me = gate_.me;
    gate_ = {};
    gate_.me = me;
    host_ = nullptr;
    local_ = nullptr;
    pinned_ = false;
  }

  MPI_Comm node_ = MPI_COMM_NULL;
  MPI_Comm leaders_ = MPI_COMM_NULL;
  bool votes_ready_ = false;
  MPI_Win window_ = MPI_WIN_NULL;
  std::vector<int> ranks_;
  Word stride_ = 0;
  std::vector<Route> routes_;
  std::vector<void*> imports_;
  Gate gate_{};
  Word* host_{};
  double* local_{};
  bool pinned_{};

  const Route& route(int rank) const {
    static const Route absent{};
    return unsigned(rank) < routes_.size() ? routes_[rank] : absent;
  }

  [[noreturn]] static void fatal(MPI_Comm comm) {
    MPI_Abort(comm, 76);
    std::abort();
  }

  static void check(MPI_Comm comm, int rc) {
    if (rc != MPI_SUCCESS) {
      fatal(comm);
    }
  }

  static bool all(MPI_Comm comm, bool ok) {
    int in = ok, out = 0;
    check(comm, MPI_Allreduce(&in, &out, 1, MPI_INT, MPI_MIN, comm));
    return out != 0;
  }

  template <class T>
  void transpose(const std::vector<T>& out, std::vector<T>& in) const {
    check(node_, MPI_Alltoall(out.data(), sizeof(T), MPI_BYTE, in.data(),
                              sizeof(T), MPI_BYTE, node_));
  }

  static bool success(cudaError_t status) {
    if (status == cudaSuccess) {
      return true;
    }
    cudaGetLastError();
    return false;
  }

  static bool fast(int device, const char* bus) {
    int other = -1, access = 0, rank = -1;
    return bus[0] && success(cudaDeviceGetByPCIBusId(&other, bus)) &&
           other != device &&
           success(cudaDeviceCanAccessPeer(&access, device, other)) && access &&
           success(cudaDeviceGetP2PAttribute(
               &rank, cudaDevP2PAttrPerformanceRank, device, other)) &&
           rank == 0;
  }

  bool setup(int rank,
             int size,
             int n,
             const std::vector<int>& tx,
             const std::vector<int>& rx);
  bool map_rows(const std::vector<int>& tx, const std::vector<int>& rx);
};

inline bool NodePanel::setup(int rank,
                             int size,
                             int n,
                             const std::vector<int>& tx,
                             const std::vector<int>& rx) {
  struct Location {
    int rank;
    char bus[32];
    cudaUUID_t uuid;
  };
  struct Offer {
    cudaIpcMemHandle_t token;
    int valid;
  };
  std::vector<Location> ranks(n);
  std::vector<int> slots, offer(n), reply(n);
  std::vector<Offer> outgoing(n), incoming(n);
  imports_.assign(n, nullptr);
  routes_.resize(size);
  int dev = -1;
  cudaDeviceProp props{};
  Location here{};
  here.rank = rank;
  bool ok = success(cudaGetDevice(&dev)) &&
            success(cudaGetDeviceProperties(&props, dev)) && props.major >= 7 &&
            props.unifiedAddressing && props.canMapHostMemory &&
            std::atomic_ref<Word>::is_always_lock_free;
  if (ok) {
    here.uuid = props.uuid;
    if (!success(cudaDeviceGetPCIBusId(here.bus, sizeof(here.bus), dev))) {
      here.bus[0] = 0;
    }
  }
  check(node_, MPI_Allgather(&here, sizeof(Location), MPI_BYTE, ranks.data(),
                             sizeof(Location), MPI_BYTE, node_));

  for (int p = 0; p < n; ++p) {
    const int r = ranks_[p];
    if (p == gate_.me) {
      continue;
    }
    if (!std::memcmp(&here.uuid, &ranks[p].uuid, sizeof(here.uuid))) {
      ok = false;
    }
    if (tx[r] || rx[r]) {
      slots.push_back(p);
      offer[p] = ok && fast(dev, ranks[p].bus);
    }
  }
  if (!all(node_, ok)) {
    return false;
  }
  // Each rank first-touches its own mailbox and payload. MPI's default
  // contiguous layout lets us register the complete window just once.
  gate_.pitch = page + stride_;
  if (gate_.pitch >
      Word(std::numeric_limits<MPI_Aint>::max()) / n / sizeof(Word)) {
    return false;
  }
  const MPI_Aint bytes = MPI_Aint(gate_.pitch * sizeof(Word));
  void* own{};
  check(node_, MPI_Win_allocate_shared(bytes, sizeof(Word), MPI_INFO_NULL,
                                       node_, &own, &window_));
  check(node_, MPI_Win_lock_all(0, window_));
  MPI_Aint extent;
  int unit, present, *model = nullptr;
  for (int p = 0; p < n; ++p) {
    Word* base{};
    check(node_, MPI_Win_shared_query(window_, p, &extent, &unit, &base));
    if (!p) {
      host_ = base;
    }
    ok = ok && host_ && extent == bytes && unit == int(sizeof(Word)) &&
         base == host_ + gate_.pitch * p && (p != gate_.me || base == own);
  }
  check(node_, MPI_Win_get_attr(window_, MPI_WIN_MODEL, &model, &present));
  if (!all(node_, ok && present && model && *model == MPI_WIN_UNIFIED &&
                      std::uintptr_t(host_) %
                              std::atomic_ref<Word>::required_alignment ==
                          0)) {
    return false;
  }
  std::memset(own, 0, size_t(bytes));
  check(node_, MPI_Win_sync(window_));
  check(node_, MPI_Barrier(node_));
  check(node_, MPI_Win_sync(window_));
  pinned_ = success(
      cudaHostRegister(host_, size_t(bytes) * n, cudaHostRegisterMapped));
  const size_t count = n;
  const size_t state_bytes =
      sizeof(State) + count * (sizeof(int) + sizeof(unsigned));
  ok = pinned_ && success(cudaHostGetDevicePointer(&gate_.mailbox, host_, 0)) &&
       success(cudaMalloc(&gate_.state, state_bytes)) &&
       success(cudaMemset(gate_.state, 0, state_bytes));
  if (ok) {
    gate_.ready = reinterpret_cast<unsigned*>(gate_.state + 1);
    gate_.peers = reinterpret_cast<int*>(gate_.ready + count);
  }
  if (!all(node_, ok)) {
    return false;
  }

  // Export only a dedicated allocation, and only on mutually approved edges.
  transpose(offer, reply);
  for (int p : slots) {
    offer[p] &= reply[p];
  }
  if (std::find(offer.begin(), offer.end(), 1) != offer.end()) {
    constexpr size_t unit_bytes = 2u << 20;
    const size_t allocation =
        (stride_ * sizeof(double) + unit_bytes - 1) & ~(unit_bytes - 1);
    Offer handle{};
    if (success(cudaMalloc(&local_, allocation)) &&
        success(cudaIpcGetMemHandle(&handle.token, local_))) {
      handle.valid = 1;
      for (int p : slots) {
        if (offer[p]) {
          outgoing[p] = handle;
        }
      }
    }
  }
  transpose(outgoing, incoming);
  for (int p : slots) {
    void* mapping = nullptr;
    offer[p] = incoming[p].valid && outgoing[p].valid &&
               success(cudaIpcOpenMemHandle(&mapping, incoming[p].token,
                                            cudaIpcMemLazyEnablePeerAccess));
    if (offer[p]) {
      imports_[p] = mapping;
    }
  }
  transpose(offer, reply);
  for (int p : slots) {
    if (offer[p] && !reply[p]) {
      if (!success(cudaIpcCloseMemHandle(imports_[p]))) {
        fatal(node_);
      }
      imports_[p] = nullptr;
    }
  }
  return true;
}

// Counts and directions may change on every rebuild. Reuse the imported
// allocations, and exchange only the offsets for the current neighbor list.
inline bool NodePanel::map_rows(const std::vector<int>& tx,
                                const std::vector<int>& rx) {
  struct Layout {
    int tx, rx;
    Word x, f;
  };
  const int n = ranks_.size();
  std::vector<Layout> mine(n), peer(n);
  std::vector<int> slots;
  Word split = 0, local = 0;
  for (int p = 0; p < n; ++p) {
    const int r = ranks_[p];
    auto& port = routes_[r];
    port = {};
    port.direct = imports_[p] != nullptr;
    auto& row = mine[p];
    row.tx = tx[r];
    row.rx = rx[r];
    if (!row.tx && !row.rx) {
      continue;
    }
    port.slot = slots.size();
    slots.push_back(p);
    if (port.direct) {
      row.x = local;
      local += 3 * Word(row.rx);
      row.f = local;
      local += 3 * Word(row.tx);
    } else {
      row.x = split;
      split += 3 * Word(row.tx);
    }
  }
  Word used = split;
  for (int p : slots) {
    if (!imports_[p]) {
      mine[p].f = used;
      used += 3 * Word(mine[p].rx);
    }
  }
  auto* payload = reinterpret_cast<double*>(gate_.mailbox + page);
  auto* target = payload + gate_.me * gate_.pitch;
  transpose(mine, peer);
  bool ok = true;
  for (int p = 0; p < n; ++p) {
    const auto &a = mine[p], &b = peer[p];
    if (a.tx != b.rx || a.rx != b.tx) {
      return false;
    }
    auto& port = routes_[ranks_[p]];
    auto* remote = static_cast<double*>(imports_[p]);
    if (a.tx) {
      port.xs = remote ? remote + b.x : target + a.x;
      port.fr = remote ? local_ + a.f : payload + p * gate_.pitch + b.f;
    }
    if (a.rx) {
      port.xr = remote ? local_ + a.x : payload + p * gate_.pitch + b.x;
      port.fs = remote ? remote + b.f : target + a.f;
    }
  }
  gate_.count = slots.size();
  if (gate_.count) {
    ok =
        success(cudaMemcpy(gate_.peers, slots.data(),
                           slots.size() * sizeof(int), cudaMemcpyHostToDevice));
  }
  if (!ok) {
    return false;
  }
  return true;
}

static __global__ void close_node_phase(NodePanel::Gate gate) {
  gate.empty_phase();
}

inline cudaError_t NodePanel::fence(cudaStream_t stream) const {
  close_node_phase<<<1, 128, 0, stream>>>(gate_);
  return cudaGetLastError();
}

}  // namespace LAMMPS_NS::deepmd_resident
#endif
#endif
