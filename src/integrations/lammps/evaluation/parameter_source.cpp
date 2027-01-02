// SPDX-License-Identifier: LGPL-3.0-or-later
#include "parameter_source.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <optional>

#include "atom.h"
#include "comm.h"
#ifdef LMP_KOKKOS
#include "atom_kokkos.h"
#include "atom_masks.h"
#endif
#include "compute.h"
#include "domain.h"
#include "error.h"
#include "fix.h"
#include "input.h"
#include "lammps.h"
#include "modify.h"
#include "pair_deepmd.h"
#include "update.h"
#include "variable.h"
#ifdef DEEPMD_LMP_TTM
#include "fix_ttm_dp.h"
#endif

using namespace LAMMPS_NS;
using namespace std;

int LAMMPS_NS::parameter_column(const std::string& token, long long upper) {
  char* end = nullptr;
  errno = 0;
  const auto value = std::strtoll(token.c_str(), &end, 10);
  if (end == token.c_str() || *end != '\0' || errno == ERANGE || value < 1 ||
      value > upper) {
    return -1;
  }
  return static_cast<int>(value - 1);
}

// Restore compute invocation records after mid-step Pair::compute() lookups so
// post-final_integrate consumers (including pressure/stress computes and
// lammps_extract_compute, which inspect invoked_* timestamps directly, and
// dumps/fixes that omit clearstep_compute) recompute from full-step state.
class ComputeInvocationGuard {
 public:
  explicit ComputeInvocationGuard(LAMMPS* lmp) {
    for (int i = 0; auto* c = lmp->modify->get_compute_by_index(i); ++i) {
      saved.push_back({c, c->invoked_flag, c->invoked_scalar, c->invoked_vector,
                       c->invoked_array, c->invoked_peratom, c->invoked_local});
    }
  }

  ~ComputeInvocationGuard() {
    for (const auto& entry : saved) {
      entry.compute->invoked_flag = entry.flag;
      entry.compute->invoked_scalar = entry.scalar;
      entry.compute->invoked_vector = entry.vector;
      entry.compute->invoked_array = entry.array;
      entry.compute->invoked_peratom = entry.peratom;
      entry.compute->invoked_local = entry.local;
    }
  }

 private:
  struct Record {
    Compute* compute;
    int flag;
    bigint scalar, vector, array, peratom, local;
  };
  std::vector<Record> saved;
};

// Inner rRESPA substeps can change positions without advancing ntimestep.
static void prepare_parameter_computes(LAMMPS* lmp) {
  if (strncmp(lmp->update->integrate_style, "respa", 5) == 0) {
    lmp->modify->clearstep_compute();
    return;
  }
  const auto step = lmp->update->ntimestep;
  for (int i = 0; auto* c = lmp->modify->get_compute_by_index(i); ++i) {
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
static void invoke_parameter_compute(LAMMPS* lmp,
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

void ParameterReference::read_frame(LAMMPS* lmp,
                                    double* values,
                                    int width) const {
  if (kind == Kind::Variable) {
    auto* variable = lmp->input->variable;
    const int index = variable->find(id.c_str());
    if (index < 0) {
      lmp->error->all(FLERR, "Variable source not found: " + id);
    }
    if (!variable->equalstyle(index)) {
      lmp->error->all(
          FLERR, "Variable source '" + id +
                     "' for compute deepmd/fparam/dedn must be an equal-style "
                     "variable.");
    }
    values[0] = variable->compute_equal(index);
    return;
  }
  const auto check_slice = [&](const string& source, int size) {
    if (column > size - width) {
      const auto count = [](int n) {
        return to_string(n) + (n == 1 ? " value" : " values");
      };
      lmp->error->all(FLERR, source + " '" + id + "' provides " + count(size) +
                                 ". fparam needs " + count(width) +
                                 " starting at index " +
                                 to_string(column + 1LL) + ".");
    }
  };
  if (kind == Kind::Compute) {
    auto* compute = lmp->modify->get_compute_by_id(id);
    if (!compute) {
      lmp->error->all(FLERR, "compute " + id + " for fparam is not found");
    }
    if (column < 0) {
      if (!compute->scalar_flag) {
        lmp->error->all(
            FLERR, "compute " + id + " does not provide a scalar for fparam");
      }
      invoke_parameter_compute(lmp, compute, Compute::INVOKED_SCALAR);
      values[0] = compute->scalar;
      return;
    }
    if (!compute->vector_flag) {
      lmp->error->all(
          FLERR, "compute " + id + " does not provide a vector for fparam");
    }
    // Variable-length computes set size_vector when they are invoked.
    invoke_parameter_compute(lmp, compute, Compute::INVOKED_VECTOR);
    check_slice("Compute", compute->size_vector);
    if (!compute->vector) {
      lmp->error->all(FLERR,
                      "compute " + id + " returned a null vector for fparam");
    }
    std::copy_n(compute->vector + column, width, values);
    return;
  }

  auto* fix = lmp->modify->get_fix_by_id(id);
  if (!fix) {
    lmp->error->all(FLERR, "Unknown fix ID '" + id + "' for fparam.");
  }
  const auto check_fix_step = [&] {
    if (fix->global_freq <= 0) {
      lmp->error->all(FLERR, "Fix '" + id +
                                 "' has an invalid global frequency of " +
                                 to_string(fix->global_freq) + ".");
    }
    const auto step = lmp->update->ntimestep;
    if (step % fix->global_freq != 0) {
      lmp->error->all(FLERR, "Fix '" + id +
                                 "' does not provide fparam at step " +
                                 to_string(step) + ".");
    }
  };
  if (column < 0) {
    if (!fix->scalar_flag) {
      lmp->error->all(FLERR,
                      "fix " + id + " does not provide a scalar for fparam");
    }
    check_fix_step();
    std::fill_n(values, width, fix->compute_scalar());
    return;
  }
  if (!fix->vector_flag) {
    lmp->error->all(FLERR,
                    "fix " + id + " does not provide a vector for fparam");
  }
  check_slice("Fix", fix->size_vector);
  check_fix_step();
  for (int j = 0; j < width; ++j) {
    values[j] = fix->compute_vector(column + j);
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
  const int nlocal = lmp->atom->nlocal;
  // A rank without owned atoms may have no per-atom storage.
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
  } else {
    aparam.resize(static_cast<size_t>(dim_aparam) * nlocal);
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
      std::copy_n(carray[ii], dim_aparam,
                  aparam.data() + static_cast<size_t>(ii) * dim_aparam);
    }
  }
}

static void read_atomic_parameters(LAMMPS* lmp,
                                   const ParameterReference& source,
                                   int width,
                                   vector<double>& values) {
  const auto& id = source.id;
  if (source.kind == ParameterReference::Kind::Compute) {
    auto* compute = lmp->modify->get_compute_by_id(id);
    if (!compute) {
      lmp->error->all(FLERR, "compute " + id + " for aparam is not found");
    }
    copy_atomic_parameters(lmp, compute, "compute " + id, width, values, [&] {
      invoke_parameter_compute(lmp, compute, Compute::INVOKED_PERATOM);
    });
    return;
  }
  auto* fix = lmp->modify->get_fix_by_id(id);
  if (!fix) {
    lmp->error->all(FLERR, "Unknown fix ID '" + id + "' for aparam.");
  }
  copy_atomic_parameters(lmp, fix, "fix " + id, width, values, [&] {
    if (fix->peratom_freq <= 0) {
      lmp->error->all(FLERR, "Fix '" + id +
                                 "' has an invalid per-atom frequency of " +
                                 to_string(fix->peratom_freq) + ".");
    }
    const auto step = lmp->update->ntimestep;
    if (step % fix->peratom_freq != 0) {
      lmp->error->all(FLERR, "Fix '" + id +
                                 "' does not provide aparam at step " +
                                 to_string(step) + ".");
    }
  });
}

#ifdef DEEPMD_LMP_TTM
static FixTTMDP::Grid ttm_grid(LAMMPS* lmp, const string& id) {
  const auto* fix = dynamic_cast<FixTTM*>(lmp->modify->get_fix_by_id(id));
  if (!fix) {
    lmp->error->all(FLERR, "Expected a fix ttm with ID " + id);
  }
  // Distributed TTM fixes store only the local grid and its ghost cells.
  if (fix->pergrid_flag) {
    lmp->error->all(FLERR, "ttm requires a replicated grid, but fix " + id +
                               " uses " + fix->style);
  }
  return FixTTMDP::read(*fix);
}

static double mean_temperature(const FixTTMDP::Grid& grid) {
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
  return count ? total / count : 0.0;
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

static void atomic_temperatures(LAMMPS* lmp,
                                const FixTTMDP::Grid& grid,
                                double factor,
                                vector<double>& daparam) {
#ifdef LMP_KOKKOS
  if (lmp->atomKK) {
    lmp->atomKK->sync(Host, X_MASK | MASK_MASK);
  }
#endif
  auto* atom = lmp->atom;
  auto* domain = lmp->domain;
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
      daparam[i] = factor * grid.at(ix, iy, iz);
    }
  }
}
#endif

int PairDeepMD::first_atom_type() const {
#ifdef LMP_KOKKOS
  if (lmp->atomKK) {
    lmp->atomKK->sync(Host, TAG_MASK | TYPE_MASK);
  }
#endif
  // Only an owner can supply the type. Ghost replicas, even on an empty
  // domain, carry the same ID. Ownership and types can change between calls.
  bigint match[2]{};
  for (int i = 0; i < atom->nlocal; ++i) {
    if (atom->tag[i] == first_atom_id) {
      ++match[0];
      match[1] = atom->type[i];
    }
  }
  if (comm->nprocs > 1 && MPI_Allreduce(MPI_IN_PLACE, match, 2, MPI_LMP_BIGINT,
                                        MPI_SUM, world) != MPI_SUCCESS) {
    error->one(FLERR, "Could not resolve first_atom_id on all domains.");
  }
  if (match[0] != 1) {
    error->all(FLERR, "Expected one owner for first_atom_id {}, found {}.",
               first_atom_id, match[0]);
  }
  if (type_idx_map[match[1] - 1] < 0) {
    error->all(FLERR, "first_atom_id {} maps to NULL.", first_atom_id);
  }
  return static_cast<int>(match[1]);
}

StepParameters PairDeepMD::step_parameters(
    const ParameterReference* frame_override) {
  StepParameters params;
  if (first_atom_id &&
      (models.front().needs_first_atom() || model_deviation.due())) {
    params.first_atom_type = first_atom_type();
  }
  params.charge_spin.assign(charge_spin.begin(), charge_spin.end());
  if (!std::holds_alternative<std::monostate>(atom_source)) {
    params.atomic_width = dim_aparam;
  }
  const auto* local = std::get_if<ParameterReference>(&atom_source);
  const auto* frame = frame_override
                          ? frame_override
                          : std::get_if<ParameterReference>(&frame_source);
  using Kind = ParameterReference::Kind;
  const bool uses_compute = (local && local->kind == Kind::Compute) ||
                            (frame && frame->kind == Kind::Compute);
  if (uses_compute && update->whichflag == 2) {
    error->all(
        FLERR,
        "Compute-derived model parameters are unsupported during minimization");
  }
  // An equal-style variable can itself read a compute. Refresh its dependencies
  // and those of the atomic parameters once for the entire pair of evaluations.
  std::optional<ComputeInvocationGuard> guard;
  if (uses_compute || (frame && frame->kind == Kind::Variable)) {
    prepare_parameter_computes(lmp);
    if (!frame_override) {
      guard.emplace(lmp);
    }
  }
  if (local) {
    read_atomic_parameters(lmp, *local, dim_aparam, params.atomic);
  } else if (const auto* values = std::get_if<vector<double>>(&atom_source)) {
    params.atomic.resize(values->size() * atom->nlocal);
    for (int i = 0; i < atom->nlocal; ++i) {
      std::copy(values->begin(), values->end(),
                params.atomic.data() + i * values->size());
    }
#ifdef DEEPMD_LMP_TTM
  } else if (const auto* ttm = std::get_if<TemperatureSource>(&atom_source)) {
    atomic_temperatures(lmp, ttm_grid(lmp, ttm->fix_id), ttm->factor,
                        params.atomic);
#endif
  }
  if (frame) {
    params.frame.resize(dim_fparam);
    frame->read_frame(lmp, params.frame.data(), dim_fparam);
  } else if (const auto* values = std::get_if<vector<double>>(&frame_source)) {
    params.frame = *values;
#ifdef DEEPMD_LMP_TTM
  } else if (const auto* ttm = std::get_if<TemperatureSource>(&frame_source)) {
    params.frame = {ttm->factor * mean_temperature(ttm_grid(lmp, ttm->fix_id))};
#endif
  }
  check_frame(params);
  return params;
}
