// SPDX-License-Identifier: LGPL-3.0-or-later
#include "pair_deepspin.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>

#include "atom.h"
#include "error.h"
#include "pt2_metadata.h"

using namespace LAMMPS_NS;

PairDeepSpin::PairDeepSpin(LAMMPS* lmp)
    : PairModelHost(lmp, ModelStyle::DeepSpin) {}

void PairDeepSpin::parse_options(int narg,
                                 char** arg,
                                 int iarg,
                                 Keyword is_key) {
  PairDeepBaseModel::parse_options(narg, arg, iarg, is_key);
  // The driving model and all deviation models share one physical list.
  virtual_scale.clear();
  for (int i = 0; i < iarg; ++i) {
    const auto& model = i == 0 ? *primary : ensemble[i - 1];
    const std::string path(arg[i]);
    if (!is_pt2_path(path) || model.uses_native_spin_scheme()) {
      continue;
    }
    const auto values = pt2_virtual_scale(path);
    if (values.size() != static_cast<std::size_t>(model.numb_types())) {
      error->one(FLERR, "Cannot read the per-type virtual_scale from " + path);
    }
    virtual_scale.resize(std::max(virtual_scale.size(), values.size()));
    for (std::size_t t = 0; t < values.size(); ++t) {
      virtual_scale[t] = std::max(virtual_scale[t], std::abs(values[t]));
    }
  }
}

double PairDeepSpin::max_virtual_offset() const {
  if (virtual_scale.empty()) {
    return 0.;
  }
  double max_squared = 0.;
  for (int i = 0; i < atom->nlocal; ++i) {
    const int type = type_idx_map[atom->type[i] - 1];
    if (type < 0) {
      continue;
    }
    const auto* sp = atom->sp[i];
    double squared = 0.;
    for (int d = 0; d < 3; ++d) {
      const double offset = sp[d] * sp[3] * virtual_scale[type];
      squared += offset * offset;
    }
    if (!std::isfinite(squared)) {
      max_squared = std::numeric_limits<double>::infinity();
      break;
    }
    max_squared = std::max(max_squared, squared);
  }
  // Every partition, including those with no owners, needs the same bound
  // and must reject an invalid step before a model starts exchanging data.
  if (comm->nprocs > 1) {
    MPI_Allreduce(MPI_IN_PLACE, &max_squared, 1, MPI_DOUBLE, MPI_MAX, world);
  }
  if (!std::isfinite(max_squared)) {
    error->all(FLERR, "Pair style deepspin requires finite virtual offsets");
  }
  return std::sqrt(max_squared);
}

void PairDeepSpin::init_style() {
  PairModelHost::init_style();
  if (!atom->sp_flag) {
    error->all(
        FLERR,
        "Pair style 'deepspin' only supports spin atoms, please use pair style "
        "'deepmd' instead.");
  }
  // Reserve rounding room for rotations at fixed moment magnitude.
  offset_limit = max_virtual_offset() * (1. + std::sqrt(DBL_EPSILON));
}

double PairDeepSpin::init_one(int i, int j) {
  // Both sites can move toward each other. LAMMPS adds its skin to this
  // distance for both the physical neighbor list and ghost communication.
  return PairDeepBaseModel::init_one(i, j) +
         2. * offset_limit * dist_unit_cvt_factor;
}

void PairDeepSpin::compute(int eflag, int vflag) {
  ev_init(eflag, vflag);
  if (vflag_atom) {
    error->all(FLERR,
               "6-element atomic virial is not supported. Use compute "
               "centroid/stress/atom command for 9-element atomic virial.");
  }
  if (max_virtual_offset() > offset_limit) {
    error->all(
        FLERR,
        "Virtual spin displacement exceeds the deepspin neighbor cutoff "
        "allowance. Use 'run ... pre yes' after increasing spin magnitudes.");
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
