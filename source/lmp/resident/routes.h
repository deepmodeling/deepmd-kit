// SPDX-FileCopyrightText: 2026 The DeePMD-kit contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#ifndef DP_LMP_ROUTES_H
#define DP_LMP_ROUTES_H

#include "comm_shared_kokkos.h"
#include "neigh_list_kokkos.h"

namespace LAMMPS_NS::deepmd_resident {

// Isolate plugin tags and requests from the simulation and other plugins.
// The communicator outlives the panel and all persistent requests.
class HaloContext {
 public:
  MPI_Comm world = MPI_COMM_NULL;

  explicit HaloContext(MPI_Comm parent) {
    if (MPI_Comm_dup(parent, &world) != MPI_SUCCESS) {
      MPI_Abort(parent, 1);
    }
  }
  HaloContext(const HaloContext&) = delete;
  HaloContext& operator=(const HaloContext&) = delete;
  ~HaloContext() {
    if (!std::uncaught_exceptions()) {
      MPI_Comm_free(&world);
    }
  }
};

// Read the host's owner/ghost permutation only during a layout rebuild.
struct Routes : CommSharedKokkos::Routes {
  using Device = LMPDeviceType;
  using Rows = CommSharedKokkos::Rows;
  using Range = Kokkos::RangePolicy<Device>;
  MPI_Comm world;

  void check(int rc) const {
    if (rc != MPI_SUCCESS) {
      MPI_Abort(world, rc);
    }
  }

  template <class T>
  void exchange(const T* send,
                T* recv,
                MPI_Datatype type,
                const Rows& src,
                const Rows& dst,
                bool back = false) const {
    MPI_Request requests[52];
    int count = 0;
    for (int i = 0; i < groups; ++i) {
      const auto& p = peer[i];
      const int a = dst.pos[p.first], b = dst.pos[p.last];
      if (b > a) {
        check(MPI_Irecv(recv + a, b - a, type, back ? p.send : p.recv, 0, world,
                        &requests[count++]));
      }
    }
    for (int i = 0; i < groups; ++i) {
      const auto& p = peer[i];
      const int a = src.pos[p.first], b = src.pos[p.last];
      if (b > a) {
        check(MPI_Isend(send + a, b - a, type, back ? p.recv : p.send, 0, world,
                        &requests[count++]));
      }
    }
    if (count) {
      check(MPI_Waitall(count, requests, MPI_STATUSES_IGNORE));
    }
  }

  // First agree on the peer set without posting receives to unverified
  // ranks. An absent direction has zero rows at both ends.
  template <class Message>
  bool paired(const std::vector<Message>& messages, int size) const {
    std::vector<int> outgoing(size), incoming(size);
    int valid = 1;
    for (const auto& m : messages) {
      if (unsigned(m.peer) >= unsigned(size) || m.count <= 0 ||
          outgoing[m.peer]) {
        valid = 0;
      } else {
        outgoing[m.peer] = m.count;
      }
    }
    check(MPI_Alltoall(outgoing.data(), 1, MPI_INT, incoming.data(), 1, MPI_INT,
                       world));
    valid &= outgoing == incoming;
    check(MPI_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_MIN, world));
    return valid != 0;
  }

  // Each side advertises the rows that feed coordinate publications.
  // This permutation is valid for one neighbor list, including both seeds.
  template <class Message>
  void request_rows(const std::vector<Message>& messages,
                    const std::vector<unsigned char>& requested,
                    std::vector<unsigned char>& outgoing) const {
    std::vector<MPI_Request> requests(2 * messages.size(), MPI_REQUEST_NULL);
    int count = 0;
    for (const auto& m : messages) {
      check(MPI_Irecv(outgoing.data() + m.first, m.count, MPI_UNSIGNED_CHAR,
                      m.peer, 3, world, &requests[count++]));
    }
    for (const auto& m : messages) {
      check(MPI_Isend(requested.data() + m.first, m.count, MPI_UNSIGNED_CHAR,
                      m.peer, 3, world, &requests[count++]));
    }
    if (count) {
      check(MPI_Waitall(count, requests.data(), MPI_STATUSES_IGNORE));
    }
  }

  struct PrunedRows {
    Kokkos::View<int*, Kokkos::HostSpace> keep;  // indexed by outgoing wire row
  };

  template <class Spec>
  bool prepare_pruning(PrunedRows& r,
                       const Spec& spec,
                       NeighList* source) const {
    const int n = local, ns = out.pos[26], ng = in.pos[26];
    auto* list = dynamic_cast<NeighListKokkos<Device>*>(source);
    // Full and force-only graphs filter the same outer neighbor rows.
    int ok = (spec.graph || spec.force_graph) && spec.prunable_ghosts && n &&
             ns && ng && list && list->requestor_type == NeighList::PAIR &&
             !list->occasional && !list->ghost && !list->gnum &&
             list->inum == n && list->d_ilist.extent(0) >= size_t(n) &&
             list->d_numneigh.extent(0) >= size_t(n) &&
             list->d_neighbors.extent(0) >= size_t(n);
    Kokkos::View<int*, Device> used("comm:used", ok ? ng : 0);
    if (ok) {
      const auto ilist = list->d_ilist;
      const auto num = list->d_numneigh;
      const auto near = list->d_neighbors;
      int bad = 0;
      Kokkos::parallel_reduce(
          "CommKokkos::mark_ghosts", Range(0, n),
          KOKKOS_LAMBDA(int i, int& err) {
            if (ilist(i) != i || size_t(num(i)) > near.extent(1)) {
              ++err;
              return;
            }
            for (int k = 0; k < num(i); ++k) {
              const int j = (near(i, k) & NEIGHMASK) - n;
              if (j >= ng) {
                ++err;
                return;
              }
              if (j >= 0) {
                Kokkos::atomic_exchange(&used(j), 1);
              }
            }
          },
          bad);
      ok = !bad;
    }
    auto live = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), used);
    if (ok) {
      const int count = std::count(live.data(), live.data() + ng, 1);
      ok = count > 0 && count < ng;
    }
    if (MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, world) !=
        MPI_SUCCESS) {
      MPI_Abort(world, 1);
    }
    if (!ok) {
      r = {};
      return false;
    }

    // Pack brick masks in wire order and return each flag to its owner.
    // Periodic images of this rank follow the last remote group.
    Kokkos::View<int*, Kokkos::HostSpace> wire("comm:live", ng);
    for (int i = 0; i < 26; ++i) {
      std::copy_n(live.data() + brick.pos[order[i] - 1],
                  in.pos[i + 1] - in.pos[i], wire.data() + in.pos[i]);
    }
    r.keep = decltype(r.keep)("comm:keep", ns);
    exchange(wire.data(), r.keep.data(), MPI_INT, in, out, true);
    std::copy_n(wire.data() + in.pos[remote], ng - in.pos[remote],
                r.keep.data() + out.pos[remote]);
    return true;
  }
};

}  // namespace LAMMPS_NS::deepmd_resident
#endif
