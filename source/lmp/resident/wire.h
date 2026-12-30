// SPDX-FileCopyrightText: 2026 The DeePMD-kit contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#ifndef DP_LMP_RESIDENT_WIRE_H
#define DP_LMP_RESIDENT_WIRE_H
#include <mpi.h>

#include "kokkos_type.h"
#if defined(KOKKOS_ENABLE_CUDA) && !defined(MPI_STUBS) && MPI_VERSION >= 3
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cuda/atomic>
#include <exception>
#include <vector>

#include "host_wait.h"
#ifdef DP_LMP_UCP
#include "ucp.h"
#endif

namespace LAMMPS_NS::deepmd_resident {
namespace WireImpl {
using Word = std::uint64_t;
using System = cuda::atomic_ref<Word, cuda::thread_scope_system>;
struct alignas(64) Mailbox {
  Word sent, receipt, prefix, supplied, moved;
  Word decision[2];
};

struct Signal {
  Mailbox* mail;
  Word* state;
  double* base;
  size_t stride;

  __device__ double* output() const {
    return base + ((state[0] + 1) & 1) * stride;
  }

  // The final block publishes all packed rows. No block waits for work
  // which may not yet have been scheduled.
  __device__ void finish(bool committed = false) const {
    __syncthreads();
    if (threadIdx.x) {
      return;
    }
    cuda::atomic_ref<Word, cuda::thread_scope_device> arrived(state[1]);
    if (arrived.fetch_add(1, cuda::memory_order_acq_rel) + 1 != gridDim.x) {
      return;
    }
    arrived.store(0, cuda::memory_order_relaxed);
    const Word ticket = ++state[0];
    System(mail->sent).store(ticket, cuda::memory_order_release);
    // The next kernel can advance local atoms once the vote is known.
    state[2] = committed ? 0 : result(mail->decision[ticket & 1]);
  }

  __device__ Word result(Word& word) const {
    System value(word);
    Word seen;
    do {
      seen = value.load(cuda::memory_order_acquire);
    } while ((seen >> 1) < state[0]);
    return seen & 1;
  }

  // Only one scheduled block polls the host for each receipt. The other
  // blocks wait on its release in device memory, including late arrivals.
  __device__ bool wait(bool first) const {
    if (!threadIdx.x) {
      const Word claim = state[0] << 1;
      cuda::atomic_ref<Word, cuda::thread_scope_device> ready(
          state[first ? 5 : 3]);
      Word last = ready.load(cuda::memory_order_acquire);
      if (last < claim && ready.compare_exchange_strong(
                              last, claim, cuda::memory_order_acq_rel)) {
        result(first ? mail->supplied : mail->receipt);
        ready.store(claim + 1, cuda::memory_order_release);
      } else {
        while (ready.load(cuda::memory_order_acquire) <= claim) {
        }
      }
    }
    __syncthreads();
    return state[2] != 0;
  }
};

static __global__ void receive(Signal signal) {
  if (!threadIdx.x) {
    signal.state[2] = signal.result(signal.mail->receipt);
  }
}

struct Reply {
  const double* buffer;
  const Word* state;
  size_t stride;
  __device__ bool reject() const { return state[2] != 0; }
  __device__ const double* data() const {
    return stride ? buffer + (state[0] & 1) * stride : nullptr;
  }
};
}  // namespace WireImpl

class CommKokkosWire {
  using Word = WireImpl::Word;
  using Host = std::atomic_ref<Word>;
  MPI_Comm comm = MPI_COMM_NULL;
  Kokkos::View<WireImpl::Mailbox*, LMPPinnedHostType> mail;
  Kokkos::View<Word*, LMPDeviceType> state;
  Kokkos::View<double*, LMPDeviceType> device;
  Kokkos::View<double*, LMPPinnedHostType> host;
  WireImpl::Mailbox* mapped_mail = nullptr;
  double* gpu_buffer = nullptr;
  std::vector<MPI_Request> incoming[2], outgoing[2];
  std::vector<MPI_Request>* sending = nullptr;
  size_t length = 0;
  Word ticket = 0;
  bool flush = false, direct = false;
#ifdef DP_LMP_UCP
  WireImpl::UcpWire ucp;
#endif

  bool visibility() {
#if CUDART_VERSION >= 11030
    int dev, supported, ordering, options;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&supported, cudaDevAttrGPUDirectRDMASupported,
                               dev) != cudaSuccess ||
        !supported ||
        cudaDeviceGetAttribute(&ordering,
                               cudaDevAttrGPUDirectRDMAWritesOrdering,
                               dev) != cudaSuccess) {
      return false;
    }
    flush = ordering < int(cudaGPUDirectRDMAWritesOrderingOwner);
    return !flush || (cudaDeviceGetAttribute(
                          &options, cudaDevAttrGPUDirectRDMAFlushWritesOptions,
                          dev) == cudaSuccess &&
                      (options & cudaFlushGPUDirectRDMAWritesOptionHost));
#else
    return false;
#endif
  }

  void check(int rc) const {
    if (rc != MPI_SUCCESS) {
      MPI_Abort(comm, rc);
    }
  }

 public:
  using Signal = WireImpl::Signal;
  struct Message {
    int peer, first, count;
    int prefix = 0, urgent = 0;
    bool operator==(const Message& other) const = default;
  };
  bool priority = false;
  int sent_early = 0, connections = 0, retargets = 0;
  CommKokkosWire() = default;
  CommKokkosWire(const CommKokkosWire&) = delete;
  CommKokkosWire& operator=(const CommKokkosWire&) = delete;
  ~CommKokkosWire() {
    if (!std::uncaught_exceptions()) {
      clear_requests();
      if (comm != MPI_COMM_NULL) {
        MPI_Comm_free(&comm);
      }
    }
  }

  bool bind(MPI_Comm world,
            const std::vector<Message>& messages,
            int rows,
            bool gpu_aware) {
    if (comm == MPI_COMM_NULL && MPI_Comm_dup(world, &comm) != MPI_SUCCESS) {
      MPI_Abort(world, MPI_ERR_COMM);
      std::abort();
    }
    flush = false;
    int use_device = gpu_aware && (!rows || visibility());
    check(MPI_Allreduce(MPI_IN_PLACE, &use_device, 1, MPI_INT, MPI_MIN, comm));
    if (!use_device) {
      flush = false;
    }
    int ok = rows >= 0 && rows <= INT_MAX / 3 &&
             messages.size() <= INT_MAX / 3 && Host::is_always_lock_free;
    int covered = 0;
    for (const auto& m : messages) {
      if (m.count <= 0 || m.count > INT_MAX / 6 || m.first != covered ||
          m.prefix < 0 || m.prefix > m.count || m.urgent < 0 ||
          m.urgent > m.count - m.prefix || m.count > rows - covered) {
        ok = 0;
      } else {
        covered += m.count;
      }
    }
    if (covered != rows) {
      ok = 0;
    }
    const bool reuse =
        mapped_mail && direct == bool(use_device) && plan == messages;
    int status[] = {ok, reuse, use_device && rows > 0, 0};
#ifdef DP_LMP_UCP
    status[3] = use_device && ucp.compatible(device.data(), 3 * size_t(rows));
#endif
    check(MPI_Allreduce(MPI_IN_PLACE, status, 4, MPI_INT, MPI_MIN, comm));
    if (!status[0]) {
      return false;
    }
    if (status[1]) {
      return true;
    }

    // Both ends derive their neighbor sets from the same owner's message.
    // This handshake compares lengths only with participating ranks.
    const int n = static_cast<int>(messages.size());
    std::vector<MPI_Request> checks(2 * n, MPI_REQUEST_NULL);
    std::vector<int> sizes(3 * n), advertised(3 * n);
    for (int i = 0; i < n; ++i) {
      check(MPI_Irecv(&sizes[3 * i], 3, MPI_INT, messages[i].peer, 1, comm,
                      &checks[i]));
    }
    for (int i = 0; i < n; ++i) {
      advertised[3 * i] = messages[i].count;
      advertised[3 * i + 1] = messages[i].prefix;
      advertised[3 * i + 2] = messages[i].urgent;
      check(MPI_Isend(&advertised[3 * i], 3, MPI_INT, messages[i].peer, 1, comm,
                      &checks[n + i]));
    }
    if (n) {
      check(MPI_Waitall(2 * n, checks.data(), MPI_STATUSES_IGNORE));
    }
    int matched = sizes == advertised;
    check(MPI_Allreduce(MPI_IN_PLACE, &matched, 1, MPI_INT, MPI_MIN, comm));
    if (!matched) {
      return false;
    }

    // Retire the old requests before replacing any storage they reference.
    LMPDeviceType().fence();
    clear_requests(status[3]);
    plan = messages;
    direct = use_device;
    if (!mail.data()) {
      mail = decltype(mail)("halo:mail", 1);
      // Ticket, arrivals, vote, final receipt, displacement, early receipt.
      state = decltype(state)("halo:counter", 6);
    }
    length = 3 * size_t(rows);
    // Use value-initialized Views. Seed exchanges only write owner rows.
    if (direct && device.extent(0) < 4 * length) {
      device = decltype(device)("halo:device", 4 * (length + length / 4));
    }
    if (!direct && host.extent(0) < 4 * length) {
      host = decltype(host)("halo:pinned", 4 * (length + length / 4));
    }
    // Use the allocation's four fixed slots, even when the live row
    // count changes. Only the active XYZ triples go on the wire.
    length = (direct ? device.extent(0) : host.extent(0)) / 4;
    mapped_mail = device_alias(mail.data());
    gpu_buffer = direct ? device.data() : device_alias(host.data());
    int mapped = mapped_mail && (!length || gpu_buffer);
    check(MPI_Allreduce(MPI_IN_PLACE, &mapped, 1, MPI_INT, MPI_MIN, comm));
    if (!mapped) {
      mapped_mail = nullptr;
      return false;
    }
    auto order = messages;
    std::stable_sort(
        order.begin(), order.end(),
        [](const Message& a, const Message& b) { return a.count > b.count; });
#ifdef DP_LMP_UCP
    if (!status[3] && status[2]) {
      connections += ucp.bind(comm, order, send(), length, device.extent(0));
    }
    if (ucp.active()) {
      retargets += status[3];
      ucp.update(order);
      std::erase_if(order,
                    [&](const Message& m) { return ucp.connected(m.peer); });
    }
#endif
    for (auto* v : {&incoming[0], &incoming[1], &outgoing[0], &outgoing[1]}) {
      v->resize(order.size(), MPI_REQUEST_NULL);
    }
    for (size_t i = 0; i < order.size(); ++i) {
      const auto& m = order[i];
      for (int slot = 0; slot < 2; ++slot) {
        check(MPI_Recv_init(send() + (2 + slot) * length + 3 * m.first,
                            3 * m.count, MPI_DOUBLE, m.peer, 0, comm,
                            &incoming[slot][i]));
        check(MPI_Send_init(send() + slot * length + 3 * m.first, 3 * m.count,
                            MPI_DOUBLE, m.peer, 0, comm, &outgoing[slot][i]));
      }
    }
    return true;
  }

  double* send() const { return direct ? device.data() : host.data(); }
  Signal signal() const {
    return {mapped_mail, state.data(), gpu_buffer, length};
  }
  WireImpl::Reply reply() const {
    return {length ? gpu_buffer + 2 * length : nullptr, state.data(), length};
  }
  void capture_wait(cudaStream_t stream) const {
    WireImpl::receive<<<1, 32, 0, stream>>>(signal());
  }

  // By the preceding publication the GPU retired all reads from the older
  // slot. The other slot can still be read by the preceding integration.
  void post(bool reverse = true) {
    ++ticket;
#ifdef DP_LMP_UCP
    ucp.select(reverse);
#else
    (void)reverse;
#endif
    auto& rx = incoming[ticket & 1];
    if (!rx.empty()) {
      check(MPI_Startall(rx.size(), rx.data()));
    }
  }

  int displacement() const {
    Host moved(mail(0).moved);
    HostWait wait;
    Word seen = moved.load(std::memory_order_acquire);
    while ((seen >> 1) < ticket) {
      wait.poll(comm, "displacement vote");
      seen = moved.load(std::memory_order_acquire);
    }
    return int(seen & 1);
  }

  // Only committed graph steps may be batched. A trial must learn the
  // global displacement vote before updating any owner or image.
  void finish(bool reject = false, int steps = 1) {
    if (steps < 1 || (reject && steps != 1)) {
      MPI_Abort(comm, MPI_ERR_ARG);
    }
    for (int i = 0; i < steps; ++i) {
      if (i) {
        post();
      }
      const Word result = (ticket << 1) | Word(reject);
      Host(mail(0).decision[ticket & 1])
          .store(result, std::memory_order_release);
      exchange(result);
    }
#ifdef DP_LMP_UCP
    // A following MPI collective cannot progress our private worker.
    if (ucp.active() && incoming[0].empty()) {
      ucp.retire();
    }
#endif
  }

  bool uses_ucp() const {
#ifdef DP_LMP_UCP
    return ucp.active() && incoming[0].size() < plan.size();
#else
    return false;
#endif
  }

 private:
  void complete_requests(std::vector<MPI_Request>& requests) {
    HostWait wait;
    int done = 0;
    while (!done) {
      check(MPI_Testall(requests.size(), requests.data(), &done,
                        MPI_STATUSES_IGNORE));
      if (!done) {
        wait.poll(comm, "MPI completion");
      }
    }
  }

  void exchange(Word result) {
    // Start every send before waiting for either receive set to avoid
    // cross-worker stalls.
    if (sending) {
      retire();
    }
    auto& rx = incoming[ticket & 1];
    auto& tx = outgoing[ticket & 1];
    const int n = tx.size();
    int complete = !n;
    Host sent(mail(0).sent);
    unsigned polls = 0;
    HostWait wait;
    auto published = [&](bool first) {
      if (!complete && !(++polls & 63)) {
        check(MPI_Testall(n, rx.data(), &complete, MPI_STATUSES_IGNORE));
      }
      if ((first &&
           Host(mail(0).prefix).load(std::memory_order_acquire) == ticket) ||
          sent.load(std::memory_order_acquire) == ticket) {
        return true;
      }
      wait.poll(comm, first ? "force prefix" : "halo publication");
      return false;
    };
#ifdef DP_LMP_UCP
    if (ucp.active()) {
      sent_early += ucp.start(ticket & 1, published);
    } else
#endif
    {
      while (!published(false)) {
      }
    }
    if (n) {
      check(MPI_Startall(n, tx.data()));
      sending = &tx;
    }
#ifdef DP_LMP_UCP
    if (ucp.active()) {
      ucp.finish(priority && !n, [&] {
        ensure_visible();
        Host(mail(0).supplied).store(result, std::memory_order_release);
      });
      // MPI may block here without advancing the private worker.
      if (n) {
        ucp.retire();
      }
    }
#endif
    if (!complete) {
      complete_requests(rx);
    }
    ensure_visible();
    // MPI peers send a whole packet. Any priority dependency on one of
    // those peers must wait for the MPI receive set as well.
    if (priority && n) {
      Host(mail(0).supplied).store(result, std::memory_order_release);
    }
    Host(mail(0).receipt).store(result, std::memory_order_release);
  }

  void ensure_visible() const {
#if CUDART_VERSION >= 11030
    if (length && flush &&
        cudaDeviceFlushGPUDirectRDMAWrites(
            cudaFlushGPUDirectRDMAWritesTargetCurrentDevice,
            cudaFlushGPUDirectRDMAWritesToOwner) != cudaSuccess) {
      MPI_Abort(comm, MPI_ERR_OTHER);
    }
#endif
  }

 public:
  bool segmented() const {
#ifdef DP_LMP_UCP
    return ucp.active() && ucp.segmented();
#else
    return false;
#endif
  }

  const char* transport() const {
    if (uses_ucp()) {
      if (!incoming[0].empty()) {
        return "ucp-mpi";
      }
      return "ucp";
    }
    return plan.empty() ? "local" : (direct ? "device" : "pinned");
  }

  void retire() {
#ifdef DP_LMP_UCP
    if (ucp.active()) {
      ucp.retire();
    }
#endif
    if (sending) {
      complete_requests(*sending);
    }
    sending = nullptr;
  }

 private:
  std::vector<Message> plan;

  void clear_requests(bool keep_ucp = false) {
    retire();
#ifdef DP_LMP_UCP
    if (!keep_ucp) {
      ucp.clear();
    }
#else
    (void)keep_ucp;
#endif
    for (auto* v : {&incoming[0], &incoming[1], &outgoing[0], &outgoing[1]}) {
      for (auto& req : *v) {
        if (req != MPI_REQUEST_NULL) {
          check(MPI_Request_free(&req));
        }
      }
      v->clear();
    }
  }
};
}  // namespace LAMMPS_NS::deepmd_resident
#endif
#endif
