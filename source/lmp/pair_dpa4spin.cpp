// SPDX-License-Identifier: LGPL-3.0-or-later
#include "pair_dpa4spin.h"

#include <algorithm>
#include <cstring>
#include <string>

#include "atom.h"
#include "comm.h"
#include "error.h"
#include "force.h"
#include "update.h"
#include "utils.h"

using namespace LAMMPS_NS;

PairDPA4Spin::PairDPA4Spin(LAMMPS* lmp)
    : PairModelHost(lmp, ModelStyle::DPA4Spin) {}

void PairDPA4Spin::parse_options(int narg,
                                 char** arg,
                                 int iarg,
                                 Keyword is_key) {
  const std::string style = force->pair_style;
  while (iarg < narg) {
    const std::string key(arg[iarg]);
    if (const int used = model_deviation.parse(narg, arg, iarg, is_key)) {
      iarg += used;
    } else if (key == "fparam" || key == "aparam" ||
               key == "fparam_from_compute" || key == "aparam_from_compute" ||
               key == "fparam_from_fix" || key == "aparam_from_fix") {
      if (kokkosable) {
        error->all(FLERR, "Frame and atomic parameters require host dpa4spin");
      }
      const bool frame = key.front() == 'f';
      auto& values = frame ? fparam : aparam;
      auto& compute_id = frame ? compute_fparam_id : compute_aparam_id;
      auto& fix_id = frame ? fix_fparam_id : fix_aparam_id;
      const int count = frame ? dim_fparam : dim_aparam;
      if (!values.empty() || !compute_id.empty() || !fix_id.empty() ||
          count == 0) {
        error->all(FLERR, "Unexpected or duplicate parameter source: " + key);
      }
      ++iarg;
      if (key == "fparam" || key == "aparam") {
        if (narg - iarg < count) {
          error->all(FLERR,
                     key + " expects " + std::to_string(count) + " values");
        }
        for (int i = 0; i < count; ++i) {
          values.push_back(utils::numeric(FLERR, arg[iarg++], false, lmp));
        }
      } else {
        if (iarg == narg || is_key(arg[iarg])) {
          error->all(FLERR, key + " expects an ID");
        }
        if (key == "fparam_from_fix" || key == "aparam_from_fix") {
          fix_id = arg[iarg++];
          if (frame && iarg < narg && !is_key(arg[iarg])) {
            const int index = utils::inumeric(FLERR, arg[iarg++], false, lmp);
            if (index < 1) {
              error->all(FLERR, key + " expects a positive vector index");
            }
            fix_fparam_index = index - 1;
          }
        } else {
          compute_id = arg[iarg++];
        }
      }
    } else if (key == "charge_spin") {
      // One charge state holds for the whole run, so a second occurrence names
      // no state the style could serve. Values already read mark the keyword
      // as seen: a successful read always contributes at least one value.
      if (!charge_spin.empty()) {
        error->all(FLERR,
                   "Illegal pair_style command: keyword charge_spin names the "
                   "single charge state of the whole run, so it may appear "
                   "only once.");
      }
      if (dim_chg_spin == 0) {
        error->all(FLERR,
                   "Illegal pair_style command: the artifact served by pair "
                   "style " +
                       style +
                       " carries no charge/spin condition, so keyword "
                       "charge_spin names nothing it can serve.");
      }
      if (iarg + dim_chg_spin >= narg) {
        error->all(FLERR,
                   "Illegal pair_style command: keyword charge_spin names a "
                   "charge state with " +
                       std::to_string(dim_chg_spin) + " value(s).");
      }
      for (int ii = 0; ii < dim_chg_spin; ++ii) {
        charge_spin.push_back(
            utils::numeric(FLERR, arg[iarg + 1 + ii], false, lmp));
      }
      iarg += 1 + dim_chg_spin;
    } else {
      error->all(FLERR,
                 "Unknown keyword '" + key + "' for pair style " + style);
    }
  }
}

void PairDPA4Spin::init_style() {
  PairModelHost::init_style();
  if (strcmp(update->unit_style, "metal") != 0) {
    error->all(FLERR, "Pair style dpa4spin requires units metal");
  }

  const std::string style = force->pair_style;
  if (!atom->sp_flag) {
    error->all(FLERR, "pair style " + style +
                          " only supports spin atoms, please use pair style "
                          "deepmd instead.");
  }
  // The scheme, not the lower schema, decides which style serves an artifact:
  // this one marshals one node per atom and reads the magnetic force straight
  // off the model, neither of which a virtual-atom model provides.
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

void PairDPA4Spin::compute(int eflag, int vflag) {
  ev_init(eflag, vflag);
  if (vflag_atom) {
    error->all(FLERR,
               "6-element atomic virial is not supported. Use compute "
               "centroid/stress/atom command for 9-element atomic virial.");
  }

  const auto atomic_params = step_parameters();
  HostModelFrame frame(lmp, list, type_idx_map, dist_unit_cvt_factor);
  const int age =
      frame.update(*primary, ensemble, global_atoms, model_deviation);
  const auto out = frame.compute(this, *primary, ensemble, model_deviation, age,
                                 fparam, atomic_params);
  frame.tally(this, out, eflag, vflag, scale[1][1], ener_unit_cvt_factor,
              force_unit_cvt_factor);
}
