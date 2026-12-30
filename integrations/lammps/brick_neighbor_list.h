// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <numeric>
#include <vector>

#include "atom.h"
#include "comm_brick.h"
#ifdef LMP_KOKKOS
#include "comm_kokkos.h"
#endif
#include "error.h"
#include "neigh_list.h"

namespace LAMMPS_NS {

// LAMMPS indexes counts and neighbor pointers by atom. DeePMD indexes both
// by row. Present one row per local atom in atom order, including empty rows
// for centers omitted by an include group. The neighbors remain borrowed.
struct HostNeighborRows {
  int inum;
  int* ilist;
  int* numneigh;
  int** firstneigh;

  HostNeighborRows(const NeighList& list, int nlocal)
      : inum(nlocal),
        ilist(list.ilist),
        numneigh(list.numneigh),
        firstneigh(list.firstneigh) {
    int prefix = 0;
    while (prefix < list.inum && list.ilist[prefix] == prefix) {
      ++prefix;
    }
    if (prefix == nlocal) {
      return;
    }
    centers.resize(nlocal);
    std::iota(centers.begin(), centers.end(), 0);
    ilist = centers.data();
    if (list.inum == nlocal) {
      return;
    }
    counts.resize(nlocal);
    neighbors.resize(nlocal);
    for (int row = 0; row < list.inum; ++row) {
      const int i = list.ilist[row];
      counts[i] = list.numneigh[i];
      if (counts[i]) {
        neighbors[i] = list.firstneigh[i];
      }
    }
    numneigh = counts.data();
    firstneigh = neighbors.data();
  }

 private:
  std::vector<int> centers, counts;
  std::vector<int*> neighbors;
};

#ifdef LMP_KOKKOS
// Only host consumers of the brick swaps need a host copy. The canonical
// identity mapping and reverse force exchange gather directly on the device.
struct KokkosBrickPlan : CommKokkos {
  struct Swaps {
    int count;
    const int *sendnum, *recvnum, *sendproc, *recvproc, *firstrecv;
    decltype(k_sendlist)& lists;

    // CommBrick::sendlist aliases the host rows. Device border construction
    // updates only the DualView, whose modification flags survive list reuse.
    void sync_host() const {
      if (lists.need_sync_host()) {
        lists.sync_host();
      }
    }
  };

  // Form pointers to the protected members in the derived class and apply
  // them to the actual communicator, which need not be an instance of it.
  static Swaps read(CommKokkos& comm) {
    using Plan = KokkosBrickPlan;
    return {comm.*&Plan::nswap,     comm.*&Plan::sendnum,
            comm.*&Plan::recvnum,   comm.*&Plan::sendproc,
            comm.*&Plan::recvproc,  comm.*&Plan::firstrecv,
            comm.*&Plan::k_sendlist};
  }
};
#endif

// Form pointers to the protected swap lists here; the communicator itself
// is an actual CommBrick (or a subclass supplied by LAMMPS).
struct BrickNeighborList : CommBrick {
  // Only a single rank folds periodic ghost images onto their owners.
  static void map_owners(Atom* atom, Comm* comm, std::vector<int>& mapping) {
    if (comm->nprocs > 1 || atom->map_style == Atom::MAP_NONE) {
      mapping.clear();
      return;
    }
    const int nall = atom->nlocal + atom->nghost;
    mapping.resize(nall);
    for (int i = 0; i < nall; ++i) {
      mapping[i] = atom->map(atom->tag[i]);
    }
  }

  template <class Nlist>
  static Nlist make(Comm* comm,
                    Error* error,
                    MPI_Comm* world,
                    const HostNeighborRows* list) {
    auto* brick = dynamic_cast<CommBrick*>(comm);
    if (brick == nullptr) {
      error->all(FLERR,
                 "DeepMD requires brick swap metadata for this neighbor list; "
                 "use comm_style brick");
    }
#ifdef LMP_KOKKOS
    if (auto* kokkos = dynamic_cast<CommKokkos*>(brick)) {
      KokkosBrickPlan::read(*kokkos).sync_host();
    }
#endif
    return Nlist(
        list ? list->inum : 0, list ? list->ilist : nullptr,
        list ? list->numneigh : nullptr, list ? list->firstneigh : nullptr,
        brick->*&BrickNeighborList::nswap, brick->*&BrickNeighborList::sendnum,
        brick->*&BrickNeighborList::recvnum,
        brick->*&BrickNeighborList::firstrecv,
        brick->*&BrickNeighborList::sendlist,
        brick->*&BrickNeighborList::sendproc,
        brick->*&BrickNeighborList::recvproc, world, comm->nprocs);
  }
};
}  // namespace LAMMPS_NS
