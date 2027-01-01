// SPDX-License-Identifier: LGPL-3.0-or-later
#include "compute_deeptensor_atom.h"

#include <algorithm>
#include <cstring>
#include <numeric>

#include "atom.h"
#include "comm.h"
#include "error.h"
#include "force.h"
#include "memory.h"
#include "model_deviation.h"
#include "model_frame.h"
#include "neigh_request.h"
#include "neighbor.h"
#include "pair.h"
#include "update.h"

using namespace LAMMPS_NS;

namespace {

// Pair::init has populated cutsq, but Neighbor::init has not yet computed
// the minimum neighbor cutoff for this run.
bool pair_covers_cutoff(const Pair* pair, int ntypes, double cutoff) {
  if (!pair || pair->cutforce < cutoff) {
    return false;
  }
  const double cutsq = cutoff * cutoff;
  for (int i = 1; i <= ntypes; ++i) {
    for (int j = i; j <= ntypes; ++j) {
      if (pair->cutsq[i][j] < cutsq) {
        return false;
      }
    }
  }
  return true;
}

// LAMMPS releases with distinct maximum and fixed cutoffs require a
// uniform analysis radius even when pair cutoffs depend on the types.
template <typename Request>
auto set_tensor_cutoff(Request* request, double radius, int)
    -> decltype(request->set_cutoff_fixed(radius)) {
  request->set_cutoff_fixed(radius);
}

template <typename Request>
void set_tensor_cutoff(Request* request, double radius, long) {
  request->set_cutoff(radius);
}

}  // namespace

ComputeDeeptensorAtom::ComputeDeeptensorAtom(LAMMPS* lmp, int narg, char** arg)
    : Compute(lmp, narg, arg) {
  if (narg != 4) {
    error->all(FLERR, "Compute deeptensor/atom expects one tensor model file");
  }
  if (std::strcmp(update->unit_style, "lj") == 0) {
    error->all(FLERR, "Compute deeptensor/atom does not support units lj");
  }
  try {
    model.init(arg[3], deepmd_node_rank(world));
  } catch (const deepmd_compat::deepmd_exception& e) {
    error->one(FLERR, e.what());
  }
  input_path = ModelDeviation::resolve_input_path(lmp, arg[3]);
  peratom_flag = 1;
  size_peratom_cols = model.output_dim();
}

ComputeDeeptensorAtom::~ComputeDeeptensorAtom() { memory->destroy(array_atom); }

void ComputeDeeptensorAtom::init() {
  // LAMMPS type i addresses model element i - 1 independently of pair_coeff.
  type_map.resize(atom->ntypes);
  std::iota(type_map.begin(), type_map.end(), 0);

  const double cutoff = model.cutoff() * force->angstrom;
  const double radius = cutoff + neighbor->skin;
  const double pair_range =
      force->pair ? force->pair->cutforce + neighbor->skin : 0.;
  if (std::max(pair_range, comm->cutghostuser) < radius) {
    error->all(FLERR,
               "Compute deeptensor/atom requires a ghost range covering the "
               "model cutoff plus skin. Increase comm_modify cutoff");
  }
  if (neighbor->style != Neighbor::BIN && neighbor->style != Neighbor::NSQ) {
    error->all(FLERR,
               "Compute deeptensor/atom requires neighbor style bin or nsq");
  }
  // A list first built at an intermittent output step would use a
  // different displacement origin from the global skin check.
  auto* request = neighbor->add_request(this, NeighConst::REQ_FULL);
  // LAMMPS compares requests before adding the skin or deciding whether
  // the pair list covers every type pair. Both affect list reuse across runs.
  const auto coverage =
      std::pair{radius, pair_covers_cutoff(force->pair, atom->ntypes, cutoff)};
  if (coverage != list_coverage) {
    list_coverage = coverage;
    request_id = 1 - request_id;
  }
  request->set_id(request_id);
  set_tensor_cutoff(request, cutoff, 0);
}

void ComputeDeeptensorAtom::init_list(int, NeighList* ptr) { list = ptr; }

void ComputeDeeptensorAtom::compute_peratom() {
  if (!list) {
    error->all(FLERR,
               "Compute deeptensor/atom requires run 0 before extraction");
  }
  if (atom->nmax > nmax) {
    nmax = atom->nmax;
    memory->destroy(array_atom);
    memory->create(array_atom, nmax, size_peratom_cols,
                   "deeptensor/atom:tensor");
  }

  HostModelFrame frame(lmp, list, type_map, force->angstrom);
  std::vector<double> atomic;
  try {
    frame.evaluate(model, atomic);
  } catch (const deepmd_compat::deepmd_exception& e) {
    error->one(FLERR, e.what());
  }

  // Only geometry uses the host length scale. Dipoles and polarizabilities
  // retain their label units. The group selects outputs, never neighbors.
  for (int i = 0; i < atom->nlocal; ++i) {
    if (atom->mask[i] & groupbit) {
      const auto offset = static_cast<std::size_t>(i) * size_peratom_cols;
      std::copy_n(atomic.data() + offset, size_peratom_cols, array_atom[i]);
    } else {
      std::fill_n(array_atom[i], size_peratom_cols, 0.);
    }
  }
  invoked_peratom = update->ntimestep;
}

double ComputeDeeptensorAtom::memory_usage() {
  return static_cast<double>(nmax) * size_peratom_cols * sizeof(double) +
         type_map.capacity() * sizeof(int);
}
