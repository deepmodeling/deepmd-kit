// SPDX-FileCopyrightText: 2026 The DeePMD-kit contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#ifndef DP_LMP_RESIDENT_LAYOUT_H
#define DP_LMP_RESIDENT_LAYOUT_H
#include <mpi.h>

#include "kokkos_type.h"
#if defined(KOKKOS_ENABLE_CUDA) && !defined(MPI_STUBS) && MPI_VERSION >= 3
#include <algorithm>
#include <numeric>
#include <tuple>
#include <utility>
#include <vector>

#include "moments.h"
#include "node_panel.h"
#include "routes.h"
#include "step.h"
#include "wire.h"

namespace LAMMPS_NS::deepmd_resident {

namespace ResidentImpl {
struct Copy {
  double *x, *f;
  int atom, image;
};
struct PlaneTile {
  const double* src;
  int first, words, slot;
  static constexpr int width = 128;
};
struct Term {
  const double* data;
  int direction, publication;
};
struct alignas(16) Group {
  int atom, first, remote;
  // At most 26 contacts, plus a two-bit shift on each of three axes.
  unsigned char count, image, peers, self;
  int target[3];
  int receive;
  const double* source[3];
  double* destination[3];
};
// Only the ordered receive slots are needed while sampling the owners.
struct alignas(16) Incoming {
  int remote, receive, peers, self;
};
struct Mirror {
  double x[3], v[3];
};
struct Seed {
  int atom, index;
};

template <class T>
using DeviceBuffer = Kokkos::View<T*, LMPDeviceType>;
// Keep the allocation while migrating atoms change the number of rows.
template <class T>
class Table {
  DeviceBuffer<T> storage;
  int rows = 0;

 public:
  T* data() const { return storage.data(); }
  int size() const { return rows; }

  void upload(const std::vector<T>& src, const char* label) {
    using Host =
        Kokkos::View<const T*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>;
    rows = static_cast<int>(src.size());
    if (!rows) {
      return;
    }
    if (storage.extent(0) < src.size()) {
      const size_t capacity = (src.size() + src.size() / 4 + 255) / 256 * 256;
      storage = DeviceBuffer<T>(
          Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(label)),
          capacity);
    }
    auto live = Kokkos::subview(storage, Kokkos::make_pair(0, rows));
    Kokkos::deep_copy(live, Host(src.data(), src.size()));
  }
};
}  // namespace ResidentImpl

// The brick exchange already defines the exact order of the ghost rows.
// Elect one participant per shared-memory domain for each exported atom.
// Only participants exchange partial forces across domains. They integrate
// the same unshifted coordinates, in the same summation order.
class ResidentLayout : public HaloContext {
  using Copy = ResidentImpl::Copy;
  using Term = ResidentImpl::Term;
  using Group = ResidentImpl::Group;
  using Seed = ResidentImpl::Seed;
  using Mirror = ResidentImpl::Mirror;
  using Message = CommKokkosWire::Message;
  template <class T>
  using Buffer = ResidentImpl::DeviceBuffer<T>;

  struct Atom {
    int owner, index, image;
    unsigned mask;
  };
  struct Edge {
    int peer, owner, index, direction, row, image;
    bool deferred = false, inbound_late = false;
    bool operator<(const Edge& b) const {
      return std::tie(peer, deferred, owner, index, direction) <
             std::tie(b.peer, b.deferred, b.owner, b.index, b.direction);
    }
  };
  struct HostRow {
    int atom, self, image;
    int first, count, remote, peers;
  };
  // Stable passes from the least significant field reproduce Edge::operator<.
  // Keep the count table bounded even for sparse rows from a large owner.
  static void order_edges(std::vector<Edge>& edges, int ranks) {
    if (edges.empty()) {
      return;
    }
    size_t atoms = 0;
    for (const auto& e : edges) {
      atoms = std::max(atoms, size_t(e.index) + 1);
    }
    const size_t peers = 2 * size_t(ranks);
    if (std::max(atoms, peers) > edges.size() * sizeof(Edge) / sizeof(size_t)) {
      std::stable_sort(edges.begin(), edges.end());
      return;
    }
    std::vector<Edge> tmp(edges.size());
    std::vector<size_t> pos;
    auto pass = [&](size_t n, auto key) {
      pos.assign(n, 0);
      for (const auto& e : edges) {
        ++pos[key(e)];
      }
      std::exclusive_scan(pos.begin(), pos.end(), pos.begin(), size_t{0});
      for (const auto& e : edges) {
        tmp[pos[key(e)]++] = e;
      }
      edges.swap(tmp);
    };
    pass(27, [](const Edge& e) { return e.direction; });
    pass(atoms, [](const Edge& e) { return e.index; });
    pass(ranks, [](const Edge& e) { return e.owner; });
    pass(peers, [](const Edge& e) { return 2 * size_t(e.peer) + e.deferred; });
  }
  static int order(int d) {
    auto side = [](int s) { return s % 3 ? 3 - s % 3 : 0; };
    return 9 * side(d) + 3 * side(d / 3) + side(d / 9);
  }
  template <class T>
  static T device_array(const char* label, size_t n) {
    return T(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(label)), n);
  }

 public:
  using HaloContext::HaloContext;
  // Reuse only the executable allocation. A new run captures and updates
  // every graph before launch, even when the model has not changed.
  std::vector<cudaGraphExec_t> saved;
  ~ResidentLayout() {
    retire_stream(world);
    for (auto exec : saved) {
      if (exec) {
        cudaGraphExecDestroy(exec);
      }
    }
  }
  NodePanel panel;
  MomentPanel moments;
  CommKokkosWire wire;
  template <class T>
  using Table = ResidentImpl::Table<T>;
  Table<Copy> send, recv;
  Buffer<double> partial;
  Table<ResidentImpl::PlaneTile> coords, urgent, deferred;
  bool compact_clear = false, multi_node = false;
  int independent = 0, supplied = 0;
  bool owner_first = false;
  Table<Term> terms;
  Table<int> peers;
  Table<Group> groups;
  Table<ResidentImpl::Incoming> owners;
  Table<Seed> sources, targets;
  Buffer<Mirror> shadow;
  std::vector<int> node;
  bool valid = false;
  std::vector<Message> messages;
  int n = 0, total = 0, cross = 0;
  bool seeded = false, prunable = false, direct = false, advance = false;
  NeighList* list = nullptr;
  double *position = nullptr, *force = nullptr;

  bool build(const CommSharedKokkos& halo,
             CommKokkos& comm,
             const ResidentSpec& spec,
             NeighList* list,
             double* force,
             double* position,
             bool gpu_aware,
             bool predict,
             bool moments) {
    using namespace ResidentImpl;
    direct = gpu_aware;
    advance = predict;
    owner_first = moments;
    this->position = position;
    this->force = force;
    this->list = list;
    prunable = spec.prunable_ghosts;
    const Routes h{halo.routes(), world};
    n = h.local;
    total = n + h.in.pos[26];
    const int me = comm.me, size = comm.nprocs;
    if (node.empty()) {
      const int leader = panel.leader(world);
      node.resize(size);
      h.check(
          MPI_Allgather(&leader, 1, MPI_INT, node.data(), 1, MPI_INT, world));
    }

    multi_node = std::any_of(node.begin(), node.end(), [&](int leader) {
      return leader != node.front();
    });
    Routes::PrunedRows live;
    bool prune = h.prepare_pruning(live, spec, list);
    const auto host = Kokkos::HostSpace();
    auto index = Kokkos::create_mirror_view_and_copy(host, h.slots);
    auto boundary = Kokkos::create_mirror_view_and_copy(host, h.active);
    std::vector<Atom> exported(h.out.pos[26]), imported(h.in.pos[26]);
    std::vector<unsigned> mask(n, 1);
    for (int i = 0; i < h.boundary; ++i) {
      auto a = boundary(i);
      int j = a.first;
      for (auto bits = a.mask; bits; bits &= bits - 1, ++j) {
        if (!prune || live.keep(index(j))) {
          mask[a.atom] |= bits & -bits;
        }
      }
      j = a.first;
      for (auto bits = a.mask; bits; bits &= bits - 1, ++j) {
        int d = Kokkos::countr_zero(bits);
        exported[index(j)] = {me, a.atom, h.image[d], mask[a.atom]};
      }
    }
    MPI_Datatype atom_type;
    h.check(MPI_Type_contiguous(sizeof(Atom), MPI_BYTE, &atom_type));
    h.check(MPI_Type_commit(&atom_type));
    h.exchange(exported.data(), imported.data(), atom_type, h.out, h.in);
    h.check(MPI_Type_free(&atom_type));
    std::copy(exported.begin() + h.out.pos[h.remote], exported.end(),
              imported.begin() + h.in.pos[h.remote]);

    std::vector<HostRow> rows;
    std::vector<Edge> xout, xin, remote;
    rows.reserve(n);
    xout.reserve(exported.size());
    xin.reserve(imported.size());
    // All atoms on one brick share the same relative 3 x 3 x 3 stencil.
    // The row for image d maps the owner's directions to physical ranks.
    int rank_of[27][27];
    unsigned domain[27][27] = {};
    auto offset = [](int d) { return (d % 3 == 2) - (d % 3 == 1); };
    for (int d = 0; d < 27; ++d) {
      for (int k = 0; k < 27; ++k) {
        int pos[3];
        for (int axis = 0, stride = 1; axis < 3; ++axis, stride *= 3) {
          const int count = comm.procgrid[axis];
          const int diff = offset(k / stride) - offset(d / stride);
          pos[axis] = (comm.myloc[axis] + diff + 2 * count) % count;
        }
        rank_of[d][k] = comm.grid2proc[pos[0]][pos[1]][pos[2]];
        for (int l = 0; l <= k; ++l) {
          if (node[rank_of[d][l]] == node[rank_of[d][k]]) {
            domain[d][k] |= 1u << l;
            domain[d][l] |= 1u << k;
          }
        }
      }
    }
    auto add = [&](int i, int d, const Atom& a) {
      if (!(a.mask & (1u << d))) {
        return;
      }
      const auto* rank = rank_of[d];
      // The first live direction in each shared-memory domain owns its sum.
      const unsigned local = a.mask & domain[d][d];
      const int root = Kokkos::countr_zero(local);
      const bool later = local == a.mask;
      if (root != d) {
        xin.push_back({rank[root], a.owner, a.index, d, i, a.image, later});
        return;
      }
      int row = static_cast<int>(rows.size());
      rows.push_back(
          {i, order(d), a.image, int(xout.size()), 0, int(remote.size()), 0});
      for (auto bits = local & (local - 1); bits; bits &= bits - 1) {
        int k = Kokkos::countr_zero(bits);
        xout.push_back({rank[k], a.owner, a.index, k, row, 0, later});
      }
      // Only independently advancing mirrors need one another's forces.
      // Each root can send before the intra-node reduction if it is
      // the only image on its node. Its receiver may have other images.
      for (auto bits = a.mask ^ local; bits;) {
        const int other = Kokkos::countr_zero(bits);
        const unsigned group = bits & domain[d][other];
        bits ^= group;
        if (advance || !d || !other) {
          remote.push_back({rank[other], a.owner, a.index, other, row, 0,
                            bool(local & (local - 1)),
                            bool(group & (group - 1))});
        }
      }
    };
    for (int i = 0; i < n; ++i) {
      add(i, 0, {me, i, 21, mask[i]});
    }
    // The force graph uses brick order even when multiple directions share a
    // peer.
    int first_wire[27];
    for (int i = 0; i < 26; ++i) {
      first_wire[h.order[i]] = h.in.pos[i];
    }
    for (int d = 1; d <= 26; ++d) {
      for (int j = h.brick.pos[d - 1]; j < h.brick.pos[d]; ++j) {
        add(n + j, d, imported[first_wire[d] + (j - h.brick.pos[d - 1])]);
      }
    }

    order_edges(xout, size);
    order_edges(xin, size);
    order_edges(remote, size);
    std::vector<int> ns(size), ng(size), early(size);
    for (const auto& e : xout) {
      ++ns[e.peer];
      if (!e.deferred) {
        ++early[e.peer];
      }
    }
    for (const auto& e : xin) {
      ++ng[e.peer];
    }
    int ok = ns[me] == ng[me] && remote.size() <= size_t(INT_MAX / 3);
    h.check(MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, world));
    if (!ok) {
      return false;
    }
    ns[me] = ng[me] = 0;
    if (!panel.bind(world, ns, ng)) {
      return false;
    }
    messages.clear();
    independent = 0;
    std::vector<std::pair<int, int>> links(remote.size());
    std::vector<int> receive(remote.size()), slots(remote.size());
    std::vector<Term> t(xout.size());
    for (int j = 0; j < int(remote.size()); ++j) {
      const auto& e = remote[j];
      if (!j || remote[j - 1].peer != e.peer) {
        messages.push_back({e.peer, j, 0});
      }
      ++messages.back().count;
      if (!e.deferred) {
        ++messages.back().prefix;
      }
      slots[j] = j;
      auto& r = rows[e.row];
      links[r.remote + r.peers++] = {order(e.direction), j};
    }
    // The stable owner and index identify each row on both ends. Match
    // the smaller of the two independent counts so the split is symmetric.
    for (auto& m : messages) {
      const int start = m.first, end = start + m.count;
      std::sort(slots.begin() + start, slots.begin() + end, [&](int i, int j) {
        const Edge &a = remote[i], &b = remote[j];
        return std::tie(a.inbound_late, a.owner, a.index) <
               std::tie(b.inbound_late, b.owner, b.index);
      });
      int early_rows = 0;
      for (int j = start; j < end; ++j) {
        receive[slots[j]] = j;
        if (!remote[slots[j]].inbound_late) {
          ++early_rows;
        }
      }
      m.prefix = std::min(m.prefix, early_rows);
      independent += m.prefix;
    }
    if (multi_node && !h.paired(messages, size)) {
      return false;
    }
    // Match sender and receiver permutations within the folded suffix.
    std::vector<unsigned char> mapped(rows.size()), requested(remote.size()),
        outgoing(remote.size());
    std::vector<int> transmit(remote.size());
    std::iota(transmit.begin(), transmit.end(), 0);
    if (advance && multi_node) {
      if (owner_first) {
        // Both sides know the owner. Its terms must all arrive before the
        // kinetic reduction, while mirror forces can follow during the sum.
        for (int j = 0; j < int(remote.size()); ++j) {
          outgoing[j] = remote[j].owner == remote[j].peer;
          if (remote[j].owner == me) {
            mapped[remote[j].row] = 1;
            requested[receive[j]] = 1;
          }
        }
      } else {
        for (const auto& edge : xout) {
          const auto& r = rows[edge.row];
          if (r.peers == 1 && edge.peer != me && !panel.direct(edge.peer)) {
            mapped[edge.row] = 1;
            requested[receive[links[r.remote].second]] = 1;
          }
        }
        h.request_rows(messages, requested, outgoing);
      }
      for (auto& m : messages) {
        const int start = m.first + m.prefix, end = m.first + m.count;
        const int tx =
            std::count(outgoing.begin() + start, outgoing.begin() + end, 1);
        const int rx =
            std::count(requested.begin() + start, requested.begin() + end, 1);
        m.urgent = std::max(tx, rx);
        int tx0 = start, tx1 = start + tx, rx0 = start, rx1 = start + rx;
        for (int i = start; i < end; ++i) {
          transmit[i] = outgoing[i] ? tx0++ : tx1++;
          receive[slots[i]] = requested[i] ? rx0++ : rx1++;
        }
      }
    }
    if (!wire.bind(world, messages, static_cast<int>(remote.size()), direct)) {
      return false;
    }

    std::vector<Copy> exports, imports_host;
    exports.reserve(xout.size());
    imports_host.reserve(xin.size());
    if (partial.extent(0) < 3 * xout.size()) {
      partial = device_array<Buffer<double>>(
          "halo:partial", 3 * (xout.size() + xout.size() / 4));
    }
    int prev = -1, base = 0;
    std::vector<int> alias;
    for (int j = 0; j < int(xin.size()); ++j) {
      const auto& e = xin[j];
      if (e.peer == me) {
        alias.push_back(j);
        continue;
      }
      if (prev != e.peer) {
        base = j;
      }
      prev = e.peer;
      int p = 3 * (j - base);
      imports_host.push_back(
          {panel.x_recv(e.peer) + p, panel.f_send(e.peer) + p, e.row, e.image});
    }
    prev = -1;
    int a = 0;
    // The force scratch follows the X publication order, including gaps
    // for local aliases and IPC rows which are consumed in place.
    for (int j = 0; j < int(xout.size()); ++j) {
      const auto& e = xout[j];
      auto& r = rows[e.row];
      if (e.peer == me) {
        const auto& dest = xin[alias[a++]];
        exports.push_back(
            {position + 3 * dest.row, nullptr, r.atom, dest.image});
        t[r.first + r.count++] = {force + 3 * dest.row, order(e.direction), j};
        continue;
      }
      if (prev != e.peer) {
        base = j;
      }
      prev = e.peer;
      int p = 3 * (j - base);
      double* f = panel.f_recv(e.peer) + p;
      const bool direct = panel.direct(e.peer);
      exports.push_back({panel.x_send(e.peer) + p, nullptr, r.atom, 21});
      if (!direct) {
        f = partial.data() + 3 * j;
      }
      // Keep the matching coordinate destination through the force-order sort.
      t[r.first + r.count++] = {f, order(e.direction), j};
    }
    // Satisfy the producer/consumer handshake even on a one-way link.
    std::vector<PlaneTile> xplane, first_f, last_f;
    auto tiles = [](std::vector<PlaneTile>& dst, const double* src, int first,
                    int rows, int slot) {
      const int words = 3 * rows;
      for (int i = 0; i < words; i += PlaneTile::width) {
        dst.push_back({src + i, 3 * first + i,
                       std::min(PlaneTile::width, words - i), slot});
      }
    };
    int ix = 0, fx = 0;
    for (int r = 0; r < size; ++r) {
      if (r == me) {
        fx += alias.size();
      }
      if (!ns[r] && !ng[r]) {
        continue;
      }
      int slot = panel.slot(r);
      if (ng[r]) {
        tiles(xplane, panel.x_recv(r), ix, ng[r], slot);
      } else {
        xplane.push_back({nullptr, 0, 0, slot});
      }
      // Acquire a peer immediately before its first use. Direct IPC and
      // one-way peers still need a handshake before the next X phase.
      const bool mapped = !panel.direct(r) && ns[r];
      if (early[r]) {
        if (mapped) {
          tiles(first_f, panel.f_recv(r), fx, early[r], slot);
        } else {
          first_f.push_back({nullptr, 0, 0, slot});
        }
      }
      if (mapped && early[r] < ns[r]) {
        tiles(last_f, panel.f_recv(r) + 3 * early[r], fx + early[r],
              ns[r] - early[r], early[r] ? -1 : slot);
      } else if (!early[r]) {
        last_f.push_back({nullptr, 0, 0, slot});
      }
      fx += ns[r];
      ix += ng[r];
    }
    coords.upload(xplane, "halo:x_plane");
    urgent.upload(first_f, "halo:urgent");
    deferred.upload(last_f, "halo:deferred");
    std::vector<Seed> src, dst;
    for (int j = 0; j < int(remote.size()); ++j) {
      const auto& e = remote[j];
      auto& r = rows[e.row];
      if (e.owner == me) {
        src.push_back({r.atom, transmit[j]});
      }
      if (e.owner == e.peer) {
        dst.push_back({r.atom, receive[j]});
      }
    }
    std::vector<Group> g(rows.size());
    // Each addressed ghost is either copied from a local peer or advanced
    // with the cross-node group. Self-images need an independent clear.
    compact_clear = advance && alias.empty() &&
                    rows.size() + imports_host.size() == size_t(total);
    std::vector<int> p(2 * remote.size());
    cross = std::count_if(rows.begin(), rows.end(),
                          [](const HostRow& r) { return r.peers; });
    supplied =
        wire.uses_ucp() ? std::count(mapped.begin(), mapped.end(), 1) : 0;
    if (owner_first && supplied && cross - supplied != int(dst.size())) {
      MPI_Abort(world, MPI_ERR_COUNT);
    }
    wire.priority = supplied > 0;
    int next_supplier = 0, next_wire = supplied, next_local = cross;
    for (const auto& r : rows) {
      auto first = t.begin() + r.first;
      std::sort(first, first + r.count, [](const Term& u, const Term& v) {
        return u.direction < v.direction;
      });
      std::sort(links.begin() + r.remote, links.begin() + r.remote + r.peers);
      Group row{r.atom,
                r.first,
                r.remote,
                static_cast<unsigned char>(r.count),
                static_cast<unsigned char>(r.image),
                static_cast<unsigned char>(r.peers),
                0,
                {},
                0,
                {},
                {}};
      // Cache the short routes directly in the group to remove dependent
      // address lookups. The direction sort still defines the addition order.
      for (int j = 0; j < std::min(3, r.count); ++j) {
        const auto& term = t[r.first + j];
        row.source[j] = term.data;
        const auto& dest = exports[term.publication];
        row.destination[j] = dest.image == 21 ? dest.x : nullptr;
      }
      for (int j = r.remote; j < r.remote + r.peers; ++j) {
        row.self += links[j].first < r.self;
        const int slot = links[j].second;
        p[2 * j] = receive[slot];
        p[2 * j + 1] = transmit[slot];
        if (j == r.remote) {
          row.receive = p[2 * j];
        }
        if (j - r.remote < 3) {
          row.target[j - r.remote] = transmit[slot];
        }
      }
      if (supplied && mapped[&r - rows.data()]) {
        g[next_supplier++] = row;
      } else {
        g[r.peers ? next_wire++ : next_local++] = row;
      }
    }
    send.upload(exports, "halo:publish");
    recv.upload(imports_host, "halo:consume");
    groups.upload(g, "halo:groups");
    if (early_moments()) {
      // Keep the original atom order for the kinetic reduction. Owner
      // forces that need no network terms already hold their final value.
      std::vector<Incoming> ordered(n);
      for (int j = 0; j < supplied; ++j) {
        const auto& row = g[j];
        ordered[row.atom] = {row.remote, row.receive, row.peers, row.self};
      }
      owners.upload(ordered, "halo:owners");
    }
    terms.upload(t, "halo:terms");
    peers.upload(p, "halo:peers");
    sources.upload(src, "halo:sources");
    targets.upload(dst, "halo:targets");
    if (shadow.extent(0) < size_t(total - n)) {
      shadow = device_array<Buffer<Mirror>>("halo:unshifted",
                                            (total - n) + (total - n) / 4);
    }
    valid = true;
    seeded = false;
    return true;
  }

  bool early_moments() const {
    return owner_first && supplied && supplied < cross;
  }

  bool current(const ResidentSpec& spec,
               NeighList* source,
               const double* f,
               const double* x,
               bool gpu_aware,
               bool predict,
               bool moments) const {
    return valid && list == source && direct == gpu_aware && position == x &&
           force == f && prunable == spec.prunable_ghosts &&
           advance == predict && owner_first == moments;
  }
};
}  // namespace LAMMPS_NS::deepmd_resident
#endif
#endif
