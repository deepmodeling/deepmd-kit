// SPDX-License-Identifier: LGPL-3.0-or-later
#include "compute_deepmd_fparam_dedn.h"

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <limits>

#include "error.h"
#include "force.h"
#include "pair_deepmd.h"
#include "update.h"

using namespace LAMMPS_NS;

ComputeDeepmdFparamDedn::ComputeDeepmdFparamDedn(LAMMPS* lmp,
                                                 int narg,
                                                 char** arg)
    : Compute(lmp, narg, arg) {
  if (narg != 4 && narg != 5) {
    error->all(FLERR,
               "compute deepmd/fparam/dedn expects a source and an optional "
               "positive delta.");
  }
  const std::string token = arg[3];
  const auto invalid_source = [&] {
    error->all(FLERR, "Invalid source '" + token +
                          "' for compute deepmd/fparam/dedn. Use v_ID, c_ID "
                          "or f_ID. For a vector, use c_ID[i] or f_ID[i] "
                          "with i starting at 1.");
  };
  const auto bracket = token.find_first_of("[]");
  if (token.size() <= 2 || token[1] != '_' || bracket <= 2 ||
      (token[0] != 'v' && token[0] != 'c' && token[0] != 'f')) {
    invalid_source();
  }
  const auto source_id = token.substr(2, bracket - 2);
  int column = -1;
  if (bracket != std::string::npos) {
    if (token[0] == 'v' || token[bracket] != '[' || token.back() != ']') {
      invalid_source();
    }
    const auto index = token.substr(bracket + 1, token.size() - bracket - 2);
    column = parameter_column(index, std::numeric_limits<int>::max() + 1LL);
    if (column < 0) {
      invalid_source();
    }
  }
  using Kind = ParameterReference::Kind;
  if (token[0] == 'v') {
    source = ParameterReference{Kind::Variable, source_id};
  } else {
    if (token[0] == 'c' && source_id == id) {
      error->all(FLERR, "compute deepmd/fparam/dedn cannot reference itself.");
    }
    source = ParameterReference{token[0] == 'c' ? Kind::Compute : Kind::Fix,
                                source_id, column};
  }
  if (narg == 5) {
    char* end = nullptr;
    errno = 0;
    delta = std::strtod(arg[4], &end);
    if (end == arg[4] || *end != '\0' || errno == ERANGE ||
        !std::isfinite(delta) || delta <= 0.) {
      error->all(FLERR,
                 "compute deepmd/fparam/dedn requires a finite positive "
                 "delta, got '" +
                     std::string(arg[4]) + "'.");
    }
  }
  scalar_flag = 1;
  extscalar = 1;
  timeflag = 1;
}

void ComputeDeepmdFparamDedn::init() {
  pair = dynamic_cast<PairDeepMDHost*>(force->pair);
  if (!pair || !pair->ordinary_host()) {
    error->all(FLERR,
               "compute deepmd/fparam/dedn requires the host neighbor list "
               "of pair_style deepmd.");
  }
  if (pair->get_dim_fparam() != 1) {
    error->all(FLERR, "compute deepmd/fparam/dedn requires a scalar fparam.");
  }
}

double ComputeDeepmdFparamDedn::compute_scalar() {
  if (!pair || pair != force->pair) {
    error->all(FLERR,
               "compute deepmd/fparam/dedn must be initialized with an active "
               "pair_style deepmd before evaluation.");
  }
  if (evaluating) {
    error->all(FLERR, "Circular reference to compute deepmd/fparam/dedn " +
                          std::string(id) + ".");
  }
  // Resolving a variable or compute can call this instance indirectly.
  struct Reset {
    bool& active;
    ~Reset() { active = false; }
  } reset{evaluating};
  evaluating = true;
  double local = pair->fparam_derivative(source, delta);
  MPI_Allreduce(&local, &scalar, 1, MPI_DOUBLE, MPI_SUM, world);
  invoked_scalar = update->ntimestep;
  return scalar;
}
