// SPDX-License-Identifier: LGPL-3.0-or-later
#include "pair_deepmd.h"

#include <algorithm>

#include "atom.h"
#include "domain.h"
#include "error.h"

using namespace LAMMPS_NS;

PairDeepMD::PairDeepMD(LAMMPS* lmp) : PairModelHost(lmp, ModelStyle::DeepMD) {}

double PairDeepMD::fparam_energy_difference(double upper, double lower) {
  if (!ensemble.empty()) {
    error->all(FLERR,
               "compute deepmd/fparam/dedn requires one model in pair_style "
               "deepmd.");
  }
  if (!initialized || !list) {
    error->all(
        FLERR,
        "deepmd/fparam/dedn requires run 0 after pair_style or pair_coeff");
  }
  // A partial derivative holds positions and all atomic conditions fixed.
  auto params = step_parameters({upper});
  auto frame = host_frame();
  HostModelFrame::Output out;
  evaluate_host(frame, params, out, {nullptr, nullptr}, false);
  const double plus = out.energy;
  params.frame[0] = lower;
  evaluate_host(frame, params, out, {nullptr, nullptr}, false);
  return (plus - out.energy) * scale[1][1] * ener_unit_cvt_factor;
}

void PairDeepMD::init_style() {
  PairModelHost::init_style();
  if (atom->sp_flag) {
    error->all(
        FLERR,
        kokkosable
            ? "Pair style deepmd/kk does not support spin atoms. Use "
              "dpa4spin/kk or dpa4spin for native-spin models, or deepspin "
              "for virtual-site spin models."
            : "Pair style deepmd does not support spin atoms. Use deepspin "
              "for virtual-site spin models or dpa4spin for native-spin "
              "models.");
  }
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
               "Long-range models require p on all three axes or a "
               "nonperiodic boundary (f, s or m) on each axis.");
  }
  // A non-periodic system reaches an ensemble that holds a long-range module
  // without a cell, which only models with such a module accept.
  if (long_range && periodic_dimensions == 0 &&
      !(primary->has_long_range() &&
        std::all_of(ensemble.begin(), ensemble.end(), has_long_range))) {
    error->all(FLERR,
               "For a nonperiodic system, use long-range interactions in "
               "every ensemble model or in none.");
  }
}
