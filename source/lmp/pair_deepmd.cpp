// SPDX-License-Identifier: LGPL-3.0-or-later
#include "pair_deepmd.h"

#include <algorithm>

#include "atom.h"
#include "domain.h"
#include "error.h"

using namespace LAMMPS_NS;

PairDeepMD::PairDeepMD(LAMMPS* lmp) : PairModelHost(lmp, ModelStyle::DeepMD) {}

double PairDeepMD::eval_energy_with_fparam(
    const std::vector<double>& fparam_override) {
  if (!ensemble.empty()) {
    error->all(FLERR,
               "deepmd/fparam/dedn currently supports single-model pair_style "
               "only");
  }
  if (atom->sp_flag) {
    error->all(FLERR,
               "Pair style 'deepmd' does not support spin atoms, please use "
               "pair style 'deepspin' instead.");
  }

  if (fparam_override.size() != static_cast<std::size_t>(dim_fparam)) {
    error->all(FLERR, "fparam override has the wrong dimension");
  }
  if (!list) {
    error->all(FLERR,
               "deepmd/fparam/dedn requires an available pair neighbor list");
  }
  const auto atomic = step_parameters(true);
  HostModelFrame frame(lmp, list, type_idx_map, dist_unit_cvt_factor,
                       long_range);
  const int age =
      frame.update(*primary, ensemble, global_atoms, model_deviation);
  HostModelFrame::Output out;
  try {
    frame.evaluate(*primary, out, false, age, fparam_override, atomic, {});
  } catch (deepmd_compat::deepmd_exception& e) {
    error->one(FLERR, e.what());
  }
  return scale[1][1] * out.energy * ener_unit_cvt_factor;
}

deepmd_compat::InputNlist PairDeepMD::make_comm_nlist() {
  return BrickNeighborList::make<deepmd_compat::InputNlist>(comm, error, &world,
                                                            nullptr);
}

void PairDeepMD::compute(int eflag, int vflag) {
  // See
  // https://docs.lammps.org/Developer_updating.html#use-ev-init-to-initialize-variables-derived-from-eflag-and-vflag
  ev_init(eflag, vflag);
  if (vflag_atom) {
    error->all(FLERR,
               "6-element atomic virial is not supported. Use compute "
               "centroid/stress/atom command for 9-element atomic virial.");
  }
  if (atom->sp_flag) {
    error->all(
        FLERR,
        "Pair style 'deepmd' does not support spin atoms, please use pair "
        "style 'deepspin' instead.");
  }
  const auto atomic = step_parameters();
  HostModelFrame frame(lmp, list, type_idx_map, dist_unit_cvt_factor,
                       long_range);
  const int age =
      frame.update(*primary, ensemble, global_atoms, model_deviation);
  const auto out = frame.compute(this, *primary, ensemble, model_deviation, age,
                                 fparam, atomic, charge_spin);
  frame.tally(this, out, eflag, vflag, scale[1][1], ener_unit_cvt_factor,
              force_unit_cvt_factor);
}

void PairDeepMD::init_style() {
  PairModelHost::init_style();
  // A long-range module sums over every pair of atoms of a non-periodic
  // system, or over the images of the cell of a system periodic in every
  // dimension; the atoms of the other ranks reach it through the
  // communicator. The model checks which of the two its module serves.
  const auto has_long_range = [](const deepmd_compat::DeepPot& model) {
    return model.has_long_range();
  };
  long_range = primary->has_long_range() ||
               std::any_of(ensemble.begin(), ensemble.end(), has_long_range);
  const int periodic_dimensions =
      domain->xperiodic + domain->yperiodic + domain->zperiodic;
  if (long_range && periodic_dimensions != 0 && periodic_dimensions != 3) {
    error->all(FLERR,
               "pair style deepmd: a model with a long-range module evaluates "
               "a system periodic in every dimension or in none; use p in "
               "every dimension, or f, s or m in every dimension.");
  }
  // A non-periodic system reaches an ensemble that holds a long-range module
  // without a cell, which only models with such a module accept.
  if (long_range && periodic_dimensions == 0 &&
      !(primary->has_long_range() &&
        std::all_of(ensemble.begin(), ensemble.end(), has_long_range))) {
    error->all(FLERR,
               "pair style deepmd: an ensemble that holds a model with a "
               "long-range module evaluates a non-periodic system only when "
               "every model carries one; use models with long-range modules "
               "throughout, or a periodic system.");
  }
}
