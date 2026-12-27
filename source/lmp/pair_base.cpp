// SPDX-License-Identifier: LGPL-3.0-or-later
#include <string.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>

#include "atom.h"
#ifdef LMP_KOKKOS
#include "atom_kokkos.h"
#include "atom_masks.h"
#endif
#include "comm.h"
#include "compute.h"
#include "domain.h"
#include "error.h"
#include "fix.h"
#include "force.h"
#include "lammps.h"
#include "memory.h"
#include "modify.h"
#include "neigh_list.h"
#include "neigh_request.h"
#include "neighbor.h"
#include "output.h"
#include "update.h"
#include "utils.h"
#if LAMMPS_VERSION_NUMBER >= 20210831
// in lammps #2902, fix_ttm members turns from private to protected
#define USE_TTM 1
#include "fix_ttm_dp.h"
#endif

#include "deepmd_version.h"
#include "modify_lookup.h"
#include "pair_base.h"

using namespace LAMMPS_NS;
using namespace std;

int PairDeepBaseModel::get_node_rank() {
  int rank = 0;
  MPI_Comm_rank(world, &rank);

#ifdef MPI_COMM_TYPE_SHARED
  // LAMMPS may run on a partition or an embedding-provided subcommunicator.
  // Split that communicator by shared-memory domain so independent LAMMPS
  // instances never enter collectives on MPI_COMM_WORLD.
  MPI_Comm node_comm;
  MPI_Comm_split_type(world, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL,
                      &node_comm);
  int node_rank = 0;
  MPI_Comm_rank(node_comm, &node_rank);
  MPI_Comm_free(&node_comm);
  return node_rank;
#else
  // LAMMPS's serial MPI stubs predate MPI-3 and do not provide
  // MPI_Comm_split_type.  Their only communicator contains one rank, so its
  // communicator rank is also the correct node-local rank.
  return rank;
#endif
}

std::string PairDeepBaseModel::get_file_content(const std::string& model) {
  // .pt2 (AOTInductor) models do not support in-memory loading.
  // Return empty so that init() loads from the file path directly.
  if (model.size() >= 4 && model.compare(model.size() - 4, 4, ".pt2") == 0) {
    return std::string();
  }
  int myrank = 0, root = 0;
  MPI_Comm_rank(world, &myrank);
  int nchar = 0;
  std::string file_content;
  if (myrank == root) {
    deepmd_compat::read_file_to_string(model, file_content);
    nchar = file_content.size();
  }
  MPI_Bcast(&nchar, 1, MPI_INT, root, world);
  char* buff = (char*)malloc(sizeof(char) * nchar);
  if (myrank == root) {
    memcpy(buff, file_content.c_str(), sizeof(char) * nchar);
  }
  MPI_Bcast(buff, nchar, MPI_CHAR, root, world);
  file_content.resize(nchar);
  for (unsigned ii = 0; ii < nchar; ++ii) {
    file_content[ii] = buff[ii];
  }
  free(buff);
  return file_content;
}

std::vector<std::string> PairDeepBaseModel::get_file_content(
    const std::vector<std::string>& models) {
  std::vector<std::string> file_contents(models.size());
  for (unsigned ii = 0; ii < models.size(); ++ii) {
    file_contents[ii] = get_file_content(models[ii]);
  }
  return file_contents;
}

void PairDeepBaseModel::parse_spin_vector_option(
    vector<double>& values,
    const string& option,
    int& iarg,
    int narg,
    char** arg,
    bool (*is_key)(const string&)) {
  // PairDeepMD and PairDeepSpin intentionally share this parser so their
  // bounds checks, keyword rejection, and numeric validation cannot drift.
  // The option takes one value per spin type the model declares; a model that
  // declares none, a model of the pt backend, takes no such option.
  if (numb_types_spin == 0) {
    error->all(FLERR, "Illegal " + option +
                          ", the model carries its spin parameters and takes "
                          "no " +
                          option + " option");
  }
  values.resize(numb_types_spin);
  for (int ii = 0; ii < numb_types_spin; ++ii) {
    if (iarg + ii + 1 >= narg || is_key(arg[iarg + ii + 1])) {
      error->all(FLERR, "Illegal " + option + ", the dimension should be " +
                            to_string(numb_types_spin));
    }
    values[ii] = utils::numeric(FLERR, arg[iarg + ii + 1], false, lmp);
  }
  iarg += numb_types_spin + 1;
}

// Inner rRESPA substeps can change positions without advancing ntimestep.
void LAMMPS_NS::prepare_parameter_computes(LAMMPS* lmp) {
  if (lmp->update->whichflag == 2) {
    lmp->error->all(
        FLERR,
        "Compute-derived model parameters are unsupported during minimization");
  }
  if (strncmp(lmp->update->integrate_style, "respa", 5) == 0) {
    lmp->modify->clearstep_compute();
    return;
  }
  const auto step = lmp->update->ntimestep;
  for (int i = 0; auto* c = deepmd_compute_by_index(lmp->modify, i); ++i) {
    if (c->invoked_scalar != step) {
      c->invoked_flag &= ~Compute::INVOKED_SCALAR;
    }
    if (c->invoked_vector != step) {
      c->invoked_flag &= ~Compute::INVOKED_VECTOR;
    }
    if (c->invoked_array != step) {
      c->invoked_flag &= ~Compute::INVOKED_ARRAY;
    }
    if (c->invoked_peratom != step) {
      c->invoked_flag &= ~Compute::INVOKED_PERATOM;
    }
    if (c->invoked_local != step) {
      c->invoked_flag &= ~Compute::INVOKED_LOCAL;
    }
  }
}

// A compute invoked directly by a pair can read a different execution space
// and different atom fields than the pair. Reuse of its result needs no sync.
void LAMMPS_NS::invoke_parameter_compute(LAMMPS* lmp,
                                         Compute* compute,
                                         int output) {
  if (compute->invoked_flag & output) {
    return;
  }
#ifdef LMP_KOKKOS
  if (lmp->atomKK) {
    lmp->atomKK->sync(compute->execution_space, compute->datamask_read);
  }
#endif
  switch (output) {
    case Compute::INVOKED_SCALAR:
      compute->compute_scalar();
      break;
    case Compute::INVOKED_VECTOR:
      compute->compute_vector();
      break;
    case Compute::INVOKED_PERATOM:
      compute->compute_peratom();
      break;
  }
  compute->invoked_flag |= output;
}

void LAMMPS_NS::make_fparam_from_compute(LAMMPS* lmp,
                                         const std::string& compute_fparam_id,
                                         int dim_fparam,
                                         std::vector<double>& fparam) {
  Compute* compute = deepmd_compute_by_id(lmp->modify, compute_fparam_id);
  if (!compute) {
    lmp->error->all(
        FLERR, "compute " + compute_fparam_id + " for fparam is not found");
  }
  fparam.resize(dim_fparam);

  if (dim_fparam == 1) {
    if (!compute->scalar_flag) {
      lmp->error->all(FLERR, "compute " + compute_fparam_id +
                                 " does not provide a scalar for fparam");
    }
    invoke_parameter_compute(lmp, compute, Compute::INVOKED_SCALAR);
    fparam[0] = compute->scalar;
  } else if (dim_fparam > 1) {
    if (!compute->vector_flag) {
      lmp->error->all(FLERR, "compute " + compute_fparam_id +
                                 " does not provide a vector for fparam");
    }
    invoke_parameter_compute(lmp, compute, Compute::INVOKED_VECTOR);
    // Variable-length computes update size_vector when they are invoked, so
    // validate the realized length rather than their initial zero capacity.
    if (compute->size_vector < dim_fparam) {
      lmp->error->all(FLERR, "compute " + compute_fparam_id +
                                 " vector is shorter than fparam dimension");
    }
    double* cvector = compute->vector;
    if (!cvector) {
      lmp->error->all(FLERR, "compute " + compute_fparam_id +
                                 " returned a null vector for fparam");
    }
    for (int jj = 0; jj < dim_fparam; ++jj) {
      fparam[jj] = cvector[jj];
    }
  }
}

void LAMMPS_NS::make_fparam_from_fix(LAMMPS* lmp,
                                     const std::string& fix_fparam_id,
                                     int dim_fparam,
                                     int fix_fparam_index,
                                     std::vector<double>& fparam) {
  Fix* fix = deepmd_fix_by_id(lmp->modify, fix_fparam_id);
  if (!fix) {
    lmp->error->all(FLERR, "fix id is not found: " + fix_fparam_id);
  }
  fparam.resize(dim_fparam);

  if (fix_fparam_index < 0) {
    if (dim_fparam == 1) {
      if (!fix->scalar_flag) {
        lmp->error->all(FLERR, "fix " + fix_fparam_id +
                                   " does not provide a scalar for fparam");
      }
      fparam[0] = fix->compute_scalar();
    } else if (dim_fparam > 1) {
      if (!fix->scalar_flag) {
        lmp->error->all(FLERR, "fix " + fix_fparam_id +
                                   " does not provide a scalar for fparam");
      }
      double value = fix->compute_scalar();
      for (int jj = 0; jj < dim_fparam; ++jj) {
        fparam[jj] = value;
      }
    }
  } else {
    if (!fix->vector_flag) {
      lmp->error->all(FLERR, "fix " + fix_fparam_id +
                                 " does not provide a vector for fparam");
    }
    if (fix_fparam_index > fix->size_vector - dim_fparam) {
      lmp->error->all(FLERR, "fix " + fix_fparam_id +
                                 " vector is shorter than fparam dimension");
    }
    for (int jj = 0; jj < dim_fparam; ++jj) {
      fparam[jj] = fix->compute_vector(fix_fparam_index + jj);
    }
  }
}

template <typename Source, typename Prepare>
static void copy_atomic_parameters(LAMMPS* lmp,
                                   Source* source,
                                   const std::string& label,
                                   int dim_aparam,
                                   std::vector<double>& aparam,
                                   Prepare prepare) {
  if (!source->peratom_flag) {
    lmp->error->all(FLERR,
                    label + " does not provide per-atom data for aparam");
  }
  // LAMMPS represents per-atom vectors with zero columns and per-atom
  // arrays with a positive column count. Validate that layout before
  // invoking the compute so the corresponding result pointer is safe to use.
  if (dim_aparam == 1 && source->size_peratom_cols != 0) {
    lmp->error->all(FLERR,
                    label + " does not provide a per-atom vector for aparam");
  }
  if (dim_aparam > 1 && source->size_peratom_cols < dim_aparam) {
    lmp->error->all(FLERR,
                    label + " array has fewer columns than aparam dimension");
  }
  prepare();
  int nlocal = lmp->atom->nlocal;
  aparam.resize(static_cast<size_t>(dim_aparam) * nlocal);

  // Empty MPI subdomains legitimately have no per-atom storage. The result is
  // already an empty vector, so do not require output pointers in that case.
  if (nlocal == 0) {
    return;
  }
  if (dim_aparam == 1) {
    double* cvector = source->vector_atom;
    if (!cvector) {
      lmp->error->one(FLERR,
                      label + " returned a null per-atom vector for aparam");
    }
    aparam.assign(cvector, cvector + nlocal);
  } else if (dim_aparam > 1) {
    double** carray = source->array_atom;
    if (!carray) {
      lmp->error->one(FLERR,
                      label + " returned a null per-atom array for aparam");
    }
    for (int ii = 0; ii < nlocal; ++ii) {
      if (!carray[ii]) {
        lmp->error->one(
            FLERR, label + " returned a null per-atom array row for aparam");
      }
      for (int jj = 0; jj < dim_aparam; ++jj) {
        aparam[ii * dim_aparam + jj] = carray[ii][jj];
      }
    }
  }
}

void LAMMPS_NS::make_aparam_from_fix(LAMMPS* lmp,
                                     const std::string& id,
                                     int dim_aparam,
                                     std::vector<double>& aparam) {
  auto* fix = deepmd_fix_by_id(lmp->modify, id);
  if (!fix || !fix->peratom_flag || fix->peratom_freq <= 0 ||
      lmp->update->ntimestep % fix->peratom_freq != 0) {
    lmp->error->all(
        FLERR,
        "Fix " + id + " does not provide per-atom data on this timestep");
  }
  copy_atomic_parameters(lmp, fix, "fix " + id, dim_aparam, aparam, [] {});
}

void LAMMPS_NS::make_aparam_from_compute(LAMMPS* lmp,
                                         const std::string& compute_aparam_id,
                                         int dim_aparam,
                                         std::vector<double>& aparam) {
  Compute* compute = deepmd_compute_by_id(lmp->modify, compute_aparam_id);
  if (!compute) {
    lmp->error->all(
        FLERR, "compute " + compute_aparam_id + " for aparam is not found");
  }
  copy_atomic_parameters(lmp, compute, "compute " + compute_aparam_id,
                         dim_aparam, aparam, [lmp, compute] {
                           invoke_parameter_compute(lmp, compute,
                                                    Compute::INVOKED_PERATOM);
                         });
}

#ifdef USE_TTM
static FixTTMDP::Grid ttm_grid(LAMMPS* lmp, const string& id) {
  const auto* fix = dynamic_cast<FixTTM*>(deepmd_fix_by_id(lmp->modify, id));
  if (!fix) {
    lmp->error->all(FLERR, "Expected a fix ttm with ID " + id);
  }
#if LAMMPS_VERSION_NUMBER >= 20221222
  // Distributed TTM fixes store only the local grid and its ghost cells.
  if (fix->pergrid_flag) {
    lmp->error->all(FLERR, "ttm requires a replicated grid, but fix " + id +
                               " uses " + fix->style);
  }
#endif
  return FixTTMDP::read(*fix);
}

void PairDeepBaseModel::make_ttm_fparam(vector<double>& fparam) {
  const auto grid = ttm_grid(lmp, ttm_fix_id);
  int count = 0;
  double total = 0.0;
  for (int iz = 0; iz < grid.nz; ++iz) {
    for (int iy = 0; iy < grid.ny; ++iy) {
      for (int ix = 0; ix < grid.nx; ++ix) {
        const double temperature = grid.at(ix, iy, iz);
        total += temperature;
        count += temperature != 0.0;
      }
    }
  }
  // The mean excludes zero-temperature cells and is zero for an empty set.
  fparam.assign(1, count ? total / count : 0.0);
}

static int ttm_cell(double offset, double inverse_width, int count) {
  // Between neighbor rebuilds an atom can cross the lower periodic boundary.
  // Floor assigns a negative fractional index to the cell below zero.
  const double cell = std::floor(offset * inverse_width);
  if (cell >= 0 && cell < count) {
    return static_cast<int>(cell);
  }
  const int wrapped = static_cast<int>(std::fmod(cell, count));
  return wrapped < 0 ? wrapped + count : wrapped;
}

void PairDeepBaseModel::make_ttm_aparam(vector<double>& daparam) {
  const auto grid = ttm_grid(lmp, ttm_fix_id);
#ifdef LMP_KOKKOS
  if (atomKK) {
    atomKK->sync(Host, X_MASK | MASK_MASK);
  }
#endif
  const double dxinv = grid.nx / domain->xprd;
  const double dyinv = grid.ny / domain->yprd;
  const double dzinv = grid.nz / domain->zprd;
  const auto* lo = domain->boxlo;
  daparam.assign(atom->nlocal, 0.0);
  for (int i = 0; i < atom->nlocal; ++i) {
    if (atom->mask[i] & grid.groupbit) {
      const auto* x = atom->x[i];
      const int ix = ttm_cell(x[0] - lo[0], dxinv, grid.nx);
      const int iy = ttm_cell(x[1] - lo[1], dyinv, grid.ny);
      const int iz = ttm_cell(x[2] - lo[2], dzinv, grid.nz);
      daparam[i] = grid.at(ix, iy, iz);
    }
  }
}
#endif

std::vector<double> PairDeepBaseModel::step_parameters(bool override_frame) {
  std::vector<double> atomic;
  if (!compute_aparam_id.empty() || !compute_fparam_id.empty()) {
    prepare_parameter_computes(lmp);
  }
  if (!compute_aparam_id.empty()) {
    make_aparam_from_compute(lmp, compute_aparam_id, dim_aparam, atomic);
  } else if (!fix_aparam_id.empty()) {
    make_aparam_from_fix(lmp, fix_aparam_id, dim_aparam, atomic);
  } else if (!aparam.empty()) {
    make_uniform_aparam(atomic, aparam, atom->nlocal);
#ifdef USE_TTM
  } else if (!ttm_fix_id.empty() && dim_aparam > 0) {
    make_ttm_aparam(atomic);
#endif
  }
  if (!override_frame) {
    if (!compute_fparam_id.empty()) {
      make_fparam_from_compute(lmp, compute_fparam_id, dim_fparam, fparam);
    } else if (!fix_fparam_id.empty()) {
      make_fparam_from_fix(lmp, fix_fparam_id, dim_fparam, fix_fparam_index,
                           fparam);
#ifdef USE_TTM
    } else if (!ttm_fix_id.empty() && dim_aparam == 0) {
      make_ttm_fparam(fparam);
#endif
    }
  }
  return atomic;
}

void PairDeepBaseModel::cum_sum(std::map<int, int>& sum,
                                std::map<int, int>& vec) {
  sum[0] = 0;
  for (int ii = 1; ii < vec.size(); ++ii) {
    sum[ii] = sum[ii - 1] + vec[ii - 1];
  }
}

PairDeepBaseModel::PairDeepBaseModel(LAMMPS* lmp, ModelStyle style)
    : Pair(lmp), model_style(style), model_deviation(lmp) {
  if (style == ModelStyle::DPA4Spin &&
      strcmp(update->unit_style, "metal") != 0) {
    error->all(FLERR, "Pair style dpa4spin requires units metal");
  }
  // Folded ghost forces no longer carry the periodic image offsets.
  no_virial_fdotr_compute = 1;
  if (strcmp(update->unit_style, "lj") == 0) {
    error->all(FLERR,
               "Pair deepmd does not support unit style lj. Please use other "
               "unit styles like metal or real unit instead. You may set it by "
               "\"units metal\" or \"units real\"");
  }
  ener_unit_cvt_factor = force->boltz / 8.617343e-5;
  dist_unit_cvt_factor = force->angstrom;
  force_unit_cvt_factor = ener_unit_cvt_factor / dist_unit_cvt_factor;

  restartinfo = 1;
  // Enable the compute centroid/stress/atom interface for the atomic virial.
#if LAMMPS_VERSION_NUMBER >= 20201130
  centroidstressflag = CENTROID_AVAIL;
#else
  centroidstressflag = 2;
#endif
  pppmflag = style != ModelStyle::DPA4Spin;
  respa_enable = 0;
  writedata = 0;

  cutoff = 0.;
  numb_types_spin = 0;
  scale = NULL;
  dim_fparam = 0;
  dim_aparam = 0;
  dim_chg_spin = 0;
  is_restart = false;
  // set comm size needed by this Pair
  comm_reverse = 1;

  print_summary("  ");
}

static bool parameter_keyword(const string& word) {
  return word == "fparam" || word == "aparam" || word == "charge_spin" ||
         word == "fparam_from_compute" || word == "aparam_from_compute" ||
         ModelDeviation::is_option(word);
}

static bool deepspin_keyword(const string& word) {
  return parameter_keyword(word) || word == "ttm" || word == "virtual_len" ||
         word == "spin_norm";
}

PairDeepBaseModel::Keyword PairDeepBaseModel::keywords() const {
  if (model_style == ModelStyle::DPA4Spin) {
    return [](const string& word) {
      return parameter_keyword(word) || word == "fparam_from_fix" ||
             word == "aparam_from_fix";
    };
  }
  if (model_style == ModelStyle::DeepMD) {
    return [](const string& word) {
      return word == "fparam_from_fix" || deepspin_keyword(word);
    };
  }
  return deepspin_keyword;
}

void PairDeepBaseModel::reset_options() {
  model_deviation.reset();
  fparam.clear();
  aparam.clear();
  charge_spin.clear();
  compute_fparam_id.clear();
  compute_aparam_id.clear();
  fix_fparam_id.clear();
  fix_aparam_id.clear();
  fix_fparam_index = -1;
  ttm_fix_id.clear();
  virtual_len.clear();
  spin_norm.clear();
  type_idx_map.clear();
}

void PairDeepBaseModel::parse_options(int narg,
                                      char** arg,
                                      int iarg,
                                      Keyword is_key) {
  string frame_source, atom_source;
  const auto set_source = [&](bool frame, const string& key) {
    auto& source = frame ? frame_source : atom_source;
    const string parameter = frame ? "fparam" : "aparam";
    if ((frame ? dim_fparam : dim_aparam) == 0) {
      error->all(FLERR, key + " requires a model with " + parameter);
    }
    if (!source.empty()) {
      error->all(FLERR, "Multiple sources for " + parameter + ": " + source +
                            " and " + key);
    }
    source = key;
  };
  const auto read_values = [&](vector<double>& values, int count) {
    const string key = arg[iarg++];
    for (int i = 0; i < count; ++i) {
      if (iarg == narg || is_key(arg[iarg])) {
        error->all(FLERR, "Illegal " + key + ", the dimension should be " +
                              to_string(count));
      }
      values.push_back(atof(arg[iarg++]));
    }
  };
  while (iarg < narg) {
    const string key(arg[iarg]);
    if (!is_key(key)) {
      error->all(FLERR,
                 "Illegal pair_style command\nwrong number of parameters\n");
    }
    if (const int used = model_deviation.parse(narg, arg, iarg, is_key)) {
      iarg += used;
    } else if (key == "fparam" || key == "aparam") {
      const bool frame = key == "fparam";
      set_source(frame, key);
      read_values(frame ? fparam : aparam, frame ? dim_fparam : dim_aparam);
    } else if (key == "charge_spin") {
      read_values(charge_spin, dim_chg_spin);
    } else if (key == "ttm") {
#ifdef USE_TTM
      if (iarg + 1 >= narg || is_key(arg[iarg + 1])) {
        error->all(FLERR, "invalid ttm key: should be ttm ttm_fix_id(str)");
      }
      // The electron temperature supplies one value per atom, or one
      // per frame when the model has no atom parameters.
      if ((dim_aparam > 0 ? dim_aparam : dim_fparam) != 1) {
        error->all(FLERR, "ttm requires a scalar atom or frame parameter");
      }
      set_source(dim_aparam == 0, key);
      ttm_fix_id = arg[iarg + 1];
      iarg += 2;
#else
      error->all(FLERR,
                 "The deepmd-kit was compiled without support for TTM, please "
                 "rebuild it with LAMMPS version >=20210831");
#endif
    } else if (key == "fparam_from_compute" || key == "aparam_from_compute") {
      if (iarg + 1 >= narg || is_key(arg[iarg + 1])) {
        error->all(FLERR, key + " expects a compute ID");
      }
      const bool frame = key == "fparam_from_compute";
      set_source(frame, key);
      auto& id = frame ? compute_fparam_id : compute_aparam_id;
      id = arg[iarg + 1];
      iarg += 2;
    } else if (key == "fparam_from_fix") {
      if (iarg + 1 >= narg || is_key(arg[iarg + 1])) {
        error->all(FLERR,
                   "invalid fparam_from_fix key: should be "
                   "fparam_from_fix fix_fparam_id(str) [fix_vector_index]");
      }
      set_source(true, key);
      fix_fparam_id = arg[iarg + 1];
      fix_fparam_index = -1;
      if (iarg + 2 < narg && !is_key(arg[iarg + 2])) {
        char* endptr = nullptr;
        errno = 0;
        long one_based = std::strtol(arg[iarg + 2], &endptr, 10);
        if (endptr == arg[iarg + 2] || *endptr != '\0' || errno == ERANGE ||
            one_based < 1 ||
            one_based > static_cast<long>(std::numeric_limits<int>::max())) {
          error->all(FLERR,
                     "invalid fparam_from_fix key: vector index must be a "
                     "positive 1-based integer");
        }
        fix_fparam_index = static_cast<int>(one_based - 1);
        iarg += 3;
      } else {
        iarg += 2;
      }
    } else if (key == "virtual_len" || key == "spin_norm") {
      auto& values = key == "virtual_len" ? virtual_len : spin_norm;
      parse_spin_vector_option(values, key, iarg, narg, arg, is_key);
    }
  }
}

void PairDeepBaseModel::print_settings(const vector<string>& models,
                                       int numb_types) const {
  if (comm->me != 0) {
    return;
  }
  std::ostringstream info;
  info << "  >>> Info of model(s):\n"
       << "  using " << model_deviation.models() << " model(s):";
  for (const auto& path : models) {
    info << " " << path;
  }
  info << "\n  rcut in model:      " << cutoff
       << "\n  ntypes in model:    " << numb_types << "\n";
  const auto values = [&](const string& label, const vector<double>& data) {
    if (!data.empty()) {
      info << "  using " << label << ":";
      for (double value : data) {
        info << "  " << value;
      }
      info << "\n";
    }
  };
  values("charge_spin", charge_spin);
  values("fparam(s)", fparam);
  values("aparam(s)", aparam);
  if (!compute_fparam_id.empty()) {
    info << "  using compute id (fparam): " << compute_fparam_id << "\n";
  }
  if (!fix_fparam_id.empty()) {
    info << "  using fix id (fparam): " << fix_fparam_id;
    if (fix_fparam_index >= 0) {
      info << "[" << fix_fparam_index + 1 << "]";
    }
    info << "\n";
  }
  if (!compute_aparam_id.empty()) {
    info << "  using compute id (aparam): " << compute_aparam_id << "\n";
  }
  if (!fix_aparam_id.empty()) {
    info << "  using fix id (aparam): " << fix_aparam_id << "\n";
  }
  if (!ttm_fix_id.empty()) {
    info << "  using ttm fix: " << ttm_fix_id
         << (dim_aparam > 0 ? " (aparam)\n" : " (fparam)\n");
  }
  utils::logmesg(lmp, info.str());
}

void PairDeepBaseModel::print_summary(const string pre) const {
  if (comm->me == 0) {
    // capture cout to a string, then call LAMMPS's utils::logmesg
    // https://stackoverflow.com/a/4043813/9567349
    std::stringstream buffer;
    std::streambuf* sbuf = std::cout.rdbuf();
    std::cout.rdbuf(buffer.rdbuf());

    cout << "Summary of lammps deepmd module ..." << endl;
    cout << pre << ">>> Info of deepmd-kit:" << endl;
#ifdef DP_USE_CXX_API
    deepmd::print_summary(pre);
#else
    DP_PrintSummary(pre.c_str());
#endif
    cout << pre << ">>> Info of lammps module:" << endl;
    cout << pre << "use deepmd-kit at:  " << STR_DEEPMD_ROOT << endl;
    cout << pre << "source:             " << STR_GIT_SUMM << endl;
    cout << pre << "source branch:      " << STR_GIT_BRANCH << endl;
    cout << pre << "source commit:      " << STR_GIT_HASH << endl;
    cout << pre << "source commit at:   " << STR_GIT_DATE << endl;
    cout << pre << "build with inc:     " << STR_BACKEND_INCLUDE_DIRS << endl;
    cout << pre << "build with lib:     " << STR_BACKEND_LIBRARY_PATH << endl;

    std::cout.rdbuf(sbuf);
    utils::logmesg(lmp, buffer.str());
  }
}

PairDeepBaseModel::~PairDeepBaseModel() {
  if (allocated) {
    memory->destroy(setflag);
    memory->destroy(cutsq);
    memory->destroy(scale);
  }
}

void PairDeepBaseModel::allocate() {
  allocated = 1;
  int n = atom->ntypes;

  memory->create(setflag, n + 1, n + 1, "pair:setflag");
  memory->create(cutsq, n + 1, n + 1, "pair:cutsq");
  memory->create(scale, n + 1, n + 1, "pair:scale");
}

void PairDeepBaseModel::set_coefficients(int narg, char** arg) {
  if (narg < 2) {
    error->all(FLERR, "Incorrect args for pair coefficients");
  }
  const int n = atom->ntypes;
  int ilo, ihi, jlo, jhi;
  utils::bounds(FLERR, arg[0], 1, n, ilo, ihi, error);
  utils::bounds(FLERR, arg[1], 1, n, jlo, jhi, error);
  if (ilo != 1 || jlo != 1 || ihi != n || jhi != n) {
    error->all(FLERR, "Set the scale for all atom types with pair_coeff * *.");
  }
  if (model_style == ModelStyle::DPA4Spin && narg - 2 > n) {
    error->all(FLERR,
               "pair_coeff lists more elements than the system has atom "
               "types.");
  }
  type_names.assign(arg + 2, arg + narg);
  if (!allocated) {
    allocate();
  }
  for (int i = 1; i <= n; ++i) {
    for (int j = i; j <= n; ++j) {
      setflag[i][j] = 1;
      scale[i][j] = 1.;
    }
  }
}

void PairDeepBaseModel::map_types(const vector<string>& model_types) {
  const int n = atom->ntypes;
  const int count = static_cast<int>(model_types.size());
  type_idx_map.assign(n, -1);
  if (type_names.empty()) {
    if (model_style == ModelStyle::DPA4Spin && count < n) {
      error->all(
          FLERR,
          "pair_coeff * * maps atom type i onto model element i, but "
          "the system has " +
              to_string(n) + " atom types and the model only " +
              to_string(count) +
              "; list the elements explicitly, e.g. pair_coeff * * Fe C.");
    }
    if (count > n) {
      error->warning(
          FLERR, "pair_coeff * * maps the system atom types onto the first " +
                     to_string(n) + " of the model's " + to_string(count) +
                     " element types; list the elements explicitly to avoid "
                     "a possible mislabeling.");
    }
    // Check every positional index against the ensemble before treating
    // indices outside all models as NULL.
    for (int i = 0; i < n; ++i) {
      type_idx_map[i] = i;
    }
    return;
  }
  for (std::size_t i = 0; i < type_names.size(); ++i) {
    const auto& name = type_names[i];
    if (name == "NULL") {
      continue;
    }
    const auto found = std::find(model_types.begin(), model_types.end(), name);
    if (found == model_types.end()) {
      error->all(FLERR,
                 "pair_coeff: element " + name + " not found in the model");
    }
    if (i < type_idx_map.size()) {
      type_idx_map[i] = static_cast<int>(found - model_types.begin());
    }
  }
}

void PairDeepBaseModel::read_restart(FILE*) { is_restart = true; }

void PairDeepBaseModel::write_restart(FILE*) {
  // No pair state is stored in the restart; the model is reloaded from its
  // path.
}

double PairDeepBaseModel::memory_usage() {
  return Pair::memory_usage() + global_atoms.memory_usage() +
         model_deviation.memory_usage() + sizeof(int) * type_idx_map.capacity();
}

void PairDeepBaseModel::init_style() {
  model_deviation.invalidate_neighbors();
#if LAMMPS_VERSION_NUMBER >= 20220324
  neighbor->add_request(this, NeighConst::REQ_FULL);
#else
  int irequest = neighbor->request(this, instance_me);
  neighbor->requests[irequest]->half = 0;
  neighbor->requests[irequest]->full = 1;
  // neighbor->requests[irequest]->newton = 2;
#endif
}

double PairDeepBaseModel::init_one(int i, int j) {
  if (setflag[i][j] == 0) {
    scale[i][j] = 1.0;
  }
  scale[j][i] = scale[i][j];

  return cutoff;
}

void* PairDeepBaseModel::extract(const char* str, int& dim) {
  if (pppmflag && strcmp(str, "cut_coul") == 0) {
    dim = 0;
    return (void*)&cutoff;
  }
  if (strcmp(str, "scale") == 0) {
    dim = 2;
    return (void*)scale;
  }
  return NULL;
}

void make_uniform_aparam(vector<double>& daparam,
                         const vector<double>& aparam,
                         const int& nlocal) {
  unsigned dim_aparam = aparam.size();
  daparam.resize(static_cast<size_t>(dim_aparam) * nlocal);
  for (int ii = 0; ii < nlocal; ++ii) {
    for (int jj = 0; jj < dim_aparam; ++jj) {
      daparam[ii * dim_aparam + jj] = aparam[jj];
    }
  }
}
