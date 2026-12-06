// SPDX-License-Identifier: LGPL-3.0-or-later
#include "compute_deepmd_thermo.h"

#include "error.h"
#include "force.h"
#include "update.h"

using namespace LAMMPS_NS;

ComputeDeepmdThermo::ComputeDeepmdThermo(LAMMPS* lmp, int narg, char** arg)
    : Compute(lmp, narg, arg), pair(nullptr) {
  if (narg != 4) {
    error->all(FLERR, "Illegal compute deepmd/thermo command");
  }

  std::string keyword = arg[3];
  if (keyword == "free_energy") {
    thermo_type = FREE_ENERGY;
  } else if (keyword == "ele_entropy") {
    thermo_type = ELE_ENTROPY;
  } else if (keyword == "internal_energy") {
    thermo_type = INTERNAL_ENERGY;
  } else {
    error->all(FLERR,
               "Illegal compute deepmd/thermo command: unknown keyword "
               "argument. Must be one of: free_energy, ele_entropy, "
               "internal_energy");
  }

  scalar_flag = 1;
  extscalar = 1;
  timeflag = 1;
}

ComputeDeepmdThermo::~ComputeDeepmdThermo() = default;

void ComputeDeepmdThermo::init() {
#ifndef DP_USE_CXX_API
  if (thermo_type != FREE_ENERGY) {
    error->all(FLERR,
               "Electronic thermodynamic outputs require the DeePMD C++ API");
  }
#endif
  if (!force->pair) {
    error->all(FLERR, "No pair style is defined for compute deepmd/thermo");
  }
  pair = dynamic_cast<PairDeepMD*>(force->pair);
  if (!pair || !pair->supports_thermo()) {
    error->all(FLERR,
               "compute deepmd/thermo requires a deepmd pair style with "
               "thermodynamic output support");
  }
}

double ComputeDeepmdThermo::compute_scalar() {
  invoked_scalar = update->ntimestep;

  if (thermo_type == FREE_ENERGY) {
    const double local = pair->get_free_energy_LAMMPS();
    MPI_Allreduce(&local, &scalar, 1, MPI_DOUBLE, MPI_SUM, world);
    return scalar;
  }

  // A rank without model output contributes zero. Check availability across
  // all ranks so empty ranks neither reject a valid model nor imply support.
  const double local[2] = {thermo_type == ELE_ENTROPY
                               ? pair->get_ele_entropy_LAMMPS()
                               : pair->get_internal_energy_LAMMPS(),
                           pair->has_electronic_thermo() ? 1.0 : 0.0};
  double global[2];
  MPI_Allreduce(local, global, 2, MPI_DOUBLE, MPI_SUM, world);
  if (global[1] == 0.0) {
    error->all(FLERR,
               "Electronic thermodynamic outputs require an "
               "electronic-temperature model");
  }
  scalar = global[0];
  return scalar;
}
