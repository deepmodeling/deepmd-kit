// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "comm_brick.h"
#include "error.h"
#include "neigh_list.h"

namespace LAMMPS_NS {

// Form pointers to the protected swap lists here; the communicator itself
// is an actual CommBrick (or a subclass supplied by LAMMPS).
struct BrickNeighborList : CommBrick {
  template <class Nlist>
  static Nlist make(Comm* comm,
                    Error* error,
                    MPI_Comm* world,
                    NeighList* list) {
    auto* brick = dynamic_cast<CommBrick*>(comm);
    if (brick == nullptr) {
      error->all(FLERR,
                 "DeepMD requires brick swap metadata for this neighbor list; "
                 "use comm_style brick");
    }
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
