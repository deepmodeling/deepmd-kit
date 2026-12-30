// SPDX-FileCopyrightText: 2026 The DeePMD-kit contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#ifndef DP_LMP_RESIDENT_UCP_H
#define DP_LMP_RESIDENT_UCP_H
#include <mpi.h>
#include <ucp/api/ucp.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cstddef>
#include <exception>
#include <utility>
#include <vector>

#include "host_wait.h"
#include "leader_plan.h"

namespace LAMMPS_NS::deepmd_resident::WireImpl {

// The MPI communicator exchanges worker addresses at bind time only. A
// private worker then matches by sender rank, in order, across both slots.
class UcpWire {
  struct Peer {
    ucp_ep_h ep{};
    ucp_tag_t rank{};
    size_t first{}, bytes{};
    void *rx{}, *tx{};
  };
  std::vector<Peer> peers, whole;
  bool forces = true;
  static constexpr ucp_tag_t head = ucp_tag_t{1} << 63;
  // Bit 62 is reserved for connection probes.
  static constexpr ucp_tag_t middle = ucp_tag_t{1} << 61;
  static constexpr ucp_tag_t phase = head | middle;
  std::vector<ucp_ep_h> endpoints;
  std::atomic<bool> endpoint_error{false};
  MPI_Comm comm = MPI_COMM_NULL;
  ucp_context_h context{};
  ucp_worker_h worker{};
  ucp_request_param_t op{};
  ucp_tag_t me{};
  double* buffer{};
  size_t stride{};

  void check(int code) const {
    if (code != MPI_SUCCESS) {
      MPI_Abort(comm, code);
    }
  }

  bool create(size_t count, size_t words) {
    ucp_params_t params{};
    params.field_mask =
        UCP_PARAM_FIELD_FEATURES | UCP_PARAM_FIELD_ESTIMATED_NUM_EPS;
    params.features = UCP_FEATURE_TAG;
    params.estimated_num_eps = count;
    // Follow the same transport configuration as the MPI runtime.
    ucp_config_t* config = nullptr;
    if (ucp_config_read(nullptr, nullptr, &config) != UCS_OK) {
      return false;
    }
    const auto status = ucp_init(&params, config, &context);
    ucp_config_release(config);
    if (status != UCS_OK) {
      return false;
    }
    ucp_context_attr_t attr{};
    attr.field_mask = UCP_ATTR_FIELD_MEMORY_TYPES;
    if (ucp_context_query(context, &attr) != UCS_OK ||
        !(attr.memory_types & UCS_BIT(UCS_MEMORY_TYPE_CUDA))) {
      return false;
    }
    ucp_worker_params_t wp{};
    wp.field_mask = UCP_WORKER_PARAM_FIELD_THREAD_MODE;
    wp.thread_mode = UCS_THREAD_MODE_SINGLE;
    if (ucp_worker_create(context, &wp, &worker) != UCS_OK) {
      return false;
    }
    if (!words) {
      op.op_attr_mask = UCP_OP_ATTR_FIELD_MEMORY_TYPE;
      op.memory_type = UCS_MEMORY_TYPE_HOST;
      return true;
    }
    ucp_mem_map_params_t map{};
    map.field_mask = UCP_MEM_MAP_PARAM_FIELD_ADDRESS |
                     UCP_MEM_MAP_PARAM_FIELD_LENGTH |
                     UCP_MEM_MAP_PARAM_FIELD_MEMORY_TYPE;
    map.address = buffer;
    map.length = words * sizeof(double);
    map.memory_type = UCS_MEMORY_TYPE_CUDA;
    op.op_attr_mask = UCP_OP_ATTR_FIELD_MEMH | UCP_OP_ATTR_FIELD_MEMORY_TYPE;
    op.memory_type = UCS_MEMORY_TYPE_CUDA;
    return ucp_mem_map(context, &map, &op.memh) == UCS_OK;
  }

  // An endpoint may accept its remote address but fail wireup. Validate
  // newly created connections before any halo data uses this transport.
  static void on_error(void* arg, ucp_ep_h, ucs_status_t) {
    static_cast<UcpWire*>(arg)->endpoint_error = true;
  }

  bool probe_connections(const std::vector<int>& fresh) {
    using Clock = std::chrono::steady_clock;
    const auto deadline = Clock::now() + std::chrono::milliseconds(100);
    ucp_request_param_t p{};
    constexpr ucp_tag_t probe = ucp_tag_t{1} << 62;
    std::vector<void*> probes;
    bool ok = true;
    auto track = [&](void* request) {
      if (UCS_PTR_IS_ERR(request)) {
        ok = false;
      } else if (request) {
        probes.push_back(request);
      }
    };
    // A zero-byte tag proves a round trip without borrowing application
    // buffers or leaving an outstanding data target if a peer fails.
    for (int r : fresh) {
      track(ucp_tag_recv_nbx(worker, nullptr, 0, probe | ucp_tag_t(r),
                             ~ucp_tag_t(0), &p));
    }
    for (int r : fresh) {
      track(ucp_tag_send_nbx(endpoints[r], nullptr, 0, probe | me, &p));
    }
    // Keep all ranks progressing the private worker until every endpoint
    // has either completed or failed.
    for (;;) {
      for (int j = 0; j < 128; ++j) {
        ucp_worker_progress(worker);
      }
      for (auto*& request : probes) {
        if (!request) {
          continue;
        }
        const auto status = ucp_request_check_status(request);
        if (status == UCS_INPROGRESS) {
          continue;
        }
        if (status != UCS_OK) {
          ok = false;
        }
        ucp_request_free(request);
        request = nullptr;
      }
      int state = (!ok || endpoint_error || Clock::now() >= deadline)
                      ? -1
                      : int(std::all_of(probes.begin(), probes.end(),
                                        [](void* req) { return !req; }));
      check(MPI_Allreduce(MPI_IN_PLACE, &state, 1, MPI_INT, MPI_MIN, comm));
      if (state < 0) {
        for (auto* request : probes) {
          if (request) {
            ucp_request_cancel(worker, request);
          }
        }
        // A pending send can need a forced endpoint close to complete.
        close_endpoints(std::move(probes));
        return false;
      }
      if (state) {
        return true;
      }
    }
  }

  void wait(void*& request) {
    if (!request) {
      return;
    }
    ucs_status_t status;
    HostWait progress;
    while ((status = ucp_request_check_status(request)) == UCS_INPROGRESS) {
      ucp_worker_progress(worker);
      progress.poll(comm, "UCP completion");
      if (endpoint_error) {
        MPI_Abort(comm, MPI_ERR_OTHER);
      }
    }
    if (status != UCS_OK) {
      MPI_Abort(comm, MPI_ERR_OTHER);
    }
    ucp_request_free(request);
    request = nullptr;
  }

 public:
  UcpWire() = default;
  UcpWire(const UcpWire&) = delete;
  UcpWire& operator=(const UcpWire&) = delete;
  ~UcpWire() {
    if (!std::uncaught_exceptions()) {
      clear();
    }
  }
  bool active() const { return worker != nullptr; }

  bool bind_sum(MPI_Comm group, const LeaderPlan& leaders) {
    return bind(group, leaders.partners, nullptr, 0, 0);
  }

  // Each round combines adjacent equal-sized rank intervals. Retire both
  // messages before reading the incoming row or reusing the outgoing row.
  void reduce(const LeaderPlan& leaders,
              double* values,
              double* scratch,
              int count,
              bool maximum,
              bool trailing_max) {
    const auto bytes = sizeof(double) * count;
    leaders.reduce(
        values, scratch, count, maximum,
        [&](int peer, const double* send, double* recv) {
          void* rx = recv ? ucp_tag_recv_nbx(worker, recv, bytes, peer,
                                             ~ucp_tag_t(0), &op)
                          : nullptr;
          void* tx =
              send ? ucp_tag_send_nbx(endpoints[peer], send, bytes, me, &op)
                   : nullptr;
          if (UCS_PTR_IS_ERR(rx) || UCS_PTR_IS_ERR(tx) || endpoint_error) {
            MPI_Abort(comm, MPI_ERR_OTHER);
          }
          wait(rx);
          wait(tx);
        },
        trailing_max);
  }

  bool compatible(double* data, size_t length) const {
    return active() && buffer == data && length <= stride;
  }
  bool connected(int rank) const { return endpoints[rank] != nullptr; }
  bool segmented() const {
    return !peers.empty() && (peers.front().rank & head);
  }

  template <class Message>
  bool bind(MPI_Comm group,
            const std::vector<Message>& plan,
            double* data,
            size_t length,
            size_t words) {
    comm = group;
    buffer = data;
    stride = length;
    int rank;
    check(MPI_Comm_rank(comm, &rank));
    me = rank;
    int size = 0;
    check(MPI_Comm_size(comm, &size));
    endpoints.resize(size, nullptr);
    int ready = create(plan.size(), words);
    check(MPI_Allreduce(MPI_IN_PLACE, &ready, 1, MPI_INT, MPI_MIN, comm));
    if (ready && connect(plan)) {
      return true;
    }
    clear();
    return false;
  }

 private:
  template <class Message>
  bool connect(const std::vector<Message>& plan) {
    std::vector<int> fresh;
    fresh.reserve(plan.size());
    for (const auto& m : plan) {
      fresh.push_back(m.peer);
    }
    const int n = static_cast<int>(fresh.size());
    ucp_worker_attr_t address{};
    address.field_mask =
        UCP_WORKER_ATTR_FIELD_ADDRESS | UCP_WORKER_ATTR_FIELD_ADDRESS_FLAGS;
    address.address_flags = UCP_WORKER_ADDRESS_FLAG_NET_ONLY;
    int width = 0;
    if (n) {
      width = ucp_worker_query(worker, &address) == UCS_OK &&
                      address.address_length > 0 &&
                      address.address_length < INT_MAX
                  ? int(address.address_length)
                  : INT_MAX;
    }
    check(MPI_Allreduce(MPI_IN_PLACE, &width, 1, MPI_INT, MPI_MAX, comm));
    if (width == INT_MAX) {
      if (address.address) {
        ucp_worker_release_address(worker, address.address);
      }
      return false;
    }
    std::vector<unsigned char> addresses(size_t(n) * width);
    std::vector<MPI_Request> requests(2 * n, MPI_REQUEST_NULL);
    for (int i = 0; i < n; ++i) {
      check(MPI_Irecv(addresses.data() + size_t(i) * width, width, MPI_BYTE,
                      fresh[i], 2, comm, &requests[i]));
    }
    for (int i = 0; i < n; ++i) {
      check(MPI_Isend(address.address, static_cast<int>(address.address_length),
                      MPI_BYTE, fresh[i], 2, comm, &requests[n + i]));
    }
    if (n) {
      check(MPI_Waitall(2 * n, requests.data(), MPI_STATUSES_IGNORE));
      ucp_worker_release_address(worker, address.address);
    }

    int ok = 1;
    for (int i = 0; i < n; ++i) {
      ucp_ep_params_t ep{};
      ep.field_mask = UCP_EP_PARAM_FIELD_REMOTE_ADDRESS |
                      UCP_EP_PARAM_FIELD_ERR_HANDLING_MODE |
                      UCP_EP_PARAM_FIELD_ERR_HANDLER;
      ep.err_handler.cb = on_error;
      ep.err_handler.arg = this;
      ep.err_mode = UCP_ERR_HANDLING_MODE_PEER;
      ep.address = reinterpret_cast<const ucp_address_t*>(addresses.data() +
                                                          size_t(i) * width);
      if (ucp_ep_create(worker, &ep, &endpoints[fresh[i]]) != UCS_OK) {
        ok = 0;
        break;
      }
    }
    check(MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, comm));
    return ok && (!width || probe_connections(fresh));
  }

 public:
  // Migration changes the offsets. New peers use the MPI requests in
  // CommKokkosWire until the next allocation establishes new endpoints.
  template <class Message>
  void update(const std::vector<Message>& plan) {
    peers.clear();
    whole.clear();
    for (const auto& m : plan) {
      if (!connected(m.peer)) {
        continue;
      }
      whole.push_back({endpoints[m.peer], ucp_tag_t(m.peer),
                       3 * size_t(m.first),
                       3 * size_t(m.count) * sizeof(double)});
      size_t first = m.first;
      auto part = [&](ucp_tag_t tag, int count) {
        if (count) {
          peers.push_back({endpoints[m.peer], ucp_tag_t(m.peer) | tag,
                           3 * first, 3 * size_t(count) * sizeof(double)});
          first += count;
        }
      };
      part(head, m.prefix);
      part(middle, m.urgent);
      part(0, m.count - m.prefix - m.urgent);
    }
    std::stable_sort(peers.begin(), peers.end(),
                     [](const Peer& a, const Peer& b) {
                       if ((a.rank ^ b.rank) & phase) {
                         return (a.rank & phase) > (b.rank & phase);
                       }
                       return a.bytes > b.bytes;
                     });
  }

  void select(bool reverse) { forces = reverse; }

  void retire() {
    for (auto& p : forces ? peers : whole) {
      wait(p.tx);
    }
  }

  template <class Published>
  bool start(int slot, Published published) {
    if (endpoint_error) {
      MPI_Abort(comm, MPI_ERR_OTHER);
    }
    // Post after dispatch so tag matching overlaps the model. This private
    // worker sees every receive before its first progress or send.
    auto& parts = forces ? peers : whole;
    double* rx = buffer + (2 + slot) * stride;
    for (auto& p : parts) {
      p.rx = ucp_tag_recv_nbx(worker, rx + p.first, p.bytes, p.rank,
                              ~ucp_tag_t(0), &op);
      if (UCS_PTR_IS_ERR(p.rx)) {
        MPI_Abort(comm, MPI_ERR_OTHER);
      }
    }
    // A previous step in the same batch can still own the other send slot.
    retire();
    const double* tx = buffer + slot * stride;
    auto send = [&](Peer& p) {
      p.tx = ucp_tag_send_nbx(p.ep, tx + p.first, p.bytes,
                              me | (p.rank & phase), &op);
      if (UCS_PTR_IS_ERR(p.tx)) {
        MPI_Abort(comm, MPI_ERR_OTHER);
      }
    };
    size_t i = 0;
    if (forces && segmented()) {
      while (!published(true)) {
        ucp_worker_progress(worker);
      }
      while (i < peers.size() && (peers[i].rank & head)) {
        send(peers[i++]);
      }
    }
    const bool early = i && !published(false);
    while (!published(false)) {
      ucp_worker_progress(worker);
    }
    for (; i < parts.size(); ++i) {
      send(parts[i]);
    }
    return early;
  }

  template <class Release>
  void finish(bool priority, Release release) {
    auto& parts = forces ? peers : whole;
    size_t i = 0;
    if (forces && priority) {
      while (i < parts.size() && (parts[i].rank & phase)) {
        wait(parts[i++].rx);
      }
      release();
    }
    for (; i < parts.size(); ++i) {
      wait(parts[i].rx);
    }
  }

 private:
  void close_endpoints(std::vector<void*> requests = {}) {
    // Both sides use peer error handling so a partially connected plan
    // can be abandoned collectively before the first data operation.
    ucp_request_param_t close{};
    close.op_attr_mask = UCP_OP_ATTR_FIELD_FLAGS;
    close.flags = UCP_EP_CLOSE_FLAG_FORCE;
    for (auto ep : endpoints) {
      if (!ep) {
        continue;
      }
      auto* request = ucp_ep_close_nbx(ep, &close);
      if (request && !UCS_PTR_IS_ERR(request)) {
        requests.push_back(request);
      }
    }
    endpoints.clear();
    // Issue all closes first. Their handles and any canceled zero-byte
    // probes share one progress budget before the worker is destroyed.
    HostWait progress;
    for (auto* request : requests) {
      if (!request) {
        continue;
      }
      while (ucp_request_check_status(request) == UCS_INPROGRESS) {
        ucp_worker_progress(worker);
        progress.poll(comm, "UCP shutdown");
      }
      ucp_request_free(request);
    }
  }

 public:
  void clear() {
    close_endpoints();
    peers.clear();
    whole.clear();
    if (op.memh) {
      ucp_mem_unmap(context, op.memh);
    }
    if (worker) {
      ucp_worker_destroy(worker);
    }
    if (context) {
      ucp_cleanup(context);
    }
    op = {};
    endpoint_error = false;
    buffer = nullptr;
    stride = 0;
    worker = nullptr;
    context = nullptr;
  }
};
}  // namespace LAMMPS_NS::deepmd_resident::WireImpl
#endif
