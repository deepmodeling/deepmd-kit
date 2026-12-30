// SPDX-License-Identifier: LGPL-3.0-or-later
#include "pair_dpa4spin.h"

#include <algorithm>
#include <string>

#include "atom.h"
#include "comm.h"
#include "error.h"
#include "force.h"

using namespace LAMMPS_NS;

PairDPA4Spin::PairDPA4Spin(LAMMPS* lmp)
    : PairModelHost(lmp, ModelStyle::DPA4Spin) {}

void PairDPA4Spin::init_style() {
  PairModelHost::init_style();
  const std::string style = force->pair_style;
  if (!atom->sp_flag) {
    error->all(FLERR, style +
                          " requires spin attributes. Use atom_style spin for "
                          "a spin model or pair_style deepmd for a "
                          "nonmagnetic model.");
  }
  // Native spin assigns one model node and one magnetic force to each atom.
  const auto native = [](deepmd_compat::DeepSpin& model) {
    return model.uses_native_spin_scheme();
  };
  if (!native(*primary) ||
      !std::all_of(ensemble.begin(), ensemble.end(), native)) {
    error->all(FLERR,
               "pair style " + style +
                   " serves native-spin models; a virtual-atom spin model "
                   "is served by pair style deepspin.");
  }
  // A single rank folds ghost neighbours onto the local atom that owns them,
  // which is resolved through the atom map. Domain decomposition gives every
  // ghost its own node and needs no map.
  if (comm->nprocs == 1 && atom->map_style == Atom::MAP_NONE) {
    error->all(FLERR, "pair style " + style +
                          " needs an atom map on a single rank; add "
                          "'atom_modify map yes' to the input.");
  }
}
