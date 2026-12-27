// SPDX-License-Identifier: LGPL-3.0-or-later
#include "pair_deepspin.h"

#include <map>

#include "atom.h"
#include "error.h"

using namespace LAMMPS_NS;

PairDeepSpin::PairDeepSpin(LAMMPS* lmp)
    : PairModelHost(lmp, ModelStyle::DeepSpin) {}

void PairDeepSpin::compute(int eflag, int vflag) {
  // See
  // https://docs.lammps.org/Developer_updating.html#use-ev-init-to-initialize-variables-derived-from-eflag-and-vflag
  ev_init(eflag, vflag);
  if (vflag_atom) {
    error->all(FLERR,
               "6-element atomic virial is not supported. Use compute "
               "centroid/stress/atom command for 9-element atomic virial.");
  }
  if (!atom->sp_flag) {
    error->all(
        FLERR,
        "Pair style 'deepspin' only supports spin atoms, please use pair style "
        "'deepmd' instead.");
  }
  const auto atomic = step_parameters();
  HostModelFrame frame(lmp, list, type_idx_map, dist_unit_cvt_factor);
  const int age =
      frame.update(*primary, ensemble, global_atoms, model_deviation);
  const auto out = frame.compute(this, *primary, ensemble, model_deviation, age,
                                 fparam, atomic, charge_spin);
  frame.tally(this, out, eflag, vflag, scale[1][1], ener_unit_cvt_factor,
              force_unit_cvt_factor);
  std::map<int, int>().swap(new_idx_map);
  std::map<int, int>().swap(old_idx_map);
}
