// SPDX-License-Identifier: LGPL-3.0-or-later
#include "pair_deepmd.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string_view>
#include <utility>

#include "atom.h"
#include "citeme.h"
#include "comm.h"
#include "deepmd_citations.h"
#include "error.h"
#include "force.h"
#include "lammps.h"
#include "memory.h"
#include "neigh_request.h"
#include "neighbor.h"
#include "update.h"
#include "utils.h"

using namespace LAMMPS_NS;
using namespace std;

PairDeepMD::PairDeepMD(LAMMPS* lmp, ModelStyle style)
    : Pair(lmp), model_style(style), model_deviation(lmp) {
  // Folded ghost forces no longer carry the periodic image offsets.
  no_virial_fdotr_compute = 1;
  restartinfo = 1;
  // Enable the compute centroid/stress/atom interface for the atomic virial.
  centroidstressflag = CENTROID_AVAIL;
  pppmflag = style != ModelStyle::DPA4Spin;
  respa_enable = 0;
  writedata = 0;

  if (lmp->citeme) {
    cite_deepmd(lmp->citeme, software_key);
  }
}

PairDeepMD::~PairDeepMD() {
  if (allocated) {
    memory->destroy(setflag);
    memory->destroy(cutsq);
    memory->destroy(scale);
  }
}

void PairDeepMD::read_restart(FILE*) { is_restart = true; }

void PairDeepMD::write_restart(FILE*) {
  // No pair state is stored in the restart; the model is reloaded from its
  // path.
}

double PairDeepMD::memory_usage() {
  return Pair::memory_usage() + model_deviation.memory_usage() +
         sizeof(int) * type_idx_map.capacity();
}

// LAMMPS permits a units command after pair_style until the box is created.
// Every run uses the final conversion factors and the original model cutoff.
void PairDeepMD::set_units() {
  if (model_style == ModelStyle::DPA4Spin &&
      strcmp(update->unit_style, "metal") != 0) {
    error->all(FLERR, "Pair style dpa4spin requires units metal");
  }
  if (strcmp(update->unit_style, "lj") == 0) {
    error->all(FLERR,
               "Pair deepmd does not support unit style lj. Use a physical "
               "unit style such as metal or real.");
  }
  ener_unit_cvt_factor = force->boltz / 8.617343e-5;
  dist_unit_cvt_factor = force->angstrom;
  force_unit_cvt_factor = ener_unit_cvt_factor / dist_unit_cvt_factor;
  // SPIN stores |S| (-dE/dS) / hbar in inverse LAMMPS time units. The
  // model derivative is in eV per unit moment, so only time is converted.
  constexpr double kSpinHBar = 6.5821191e-04;  // eV ps
  precession_unit_cvt_factor = 1. / (kSpinHBar * (1000. * force->femtosecond));
  cutoff = model_cutoff * dist_unit_cvt_factor;
}

void PairDeepMD::setup() {
  check_neighbor_coverage(lmp, list, type_idx_map);
  // Every substyle and compute has finished initialization before any
  // deviation report can truncate a file.
  if (model_deviation.report.enabled()) {
    // The prefix matches deepmd, deepspin and dpa4spin with any suffix.
    // With a unique match LAMMPS returns that style for every index.
    vector<DeviationReport*> group{&model_deviation.report};
    if (force->pair != this && !force->pair_match("^d", 0)) {
      for (int n = 1; auto* style = force->pair_match("^d", 0, n); ++n) {
        auto* pair = dynamic_cast<PairDeepMD*>(style);
        if (pair && pair != this) {
          group.push_back(&pair->model_deviation.report);
        }
      }
    }
    model_deviation.report.open_reports(group);
  }
}

double PairDeepMD::init_one(int i, int j) {
  if (setflag[i][j] == 0) {
    scale[i][j] = 1.0;
  }
  scale[j][i] = scale[i][j];

  return cutoff;
}

void* PairDeepMD::extract(const char* str, int& dim) {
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

double PairDeepMD::max_virtual_offset() const {
  double largest = 0.;
  for (const auto& model : models) {
    for (int i = 0; i < atom->nlocal; ++i) {
      const int type = model.types[atom->type[i] - 1];
      if (type < 0) {
        continue;
      }
      const double* s = atom->sp[i];
      const auto displacement =
          std::abs(model.info().virtual_scale[type] * s[3]) *
          std::hypot(s[0], s[1], s[2]);
      if (!std::isfinite(displacement)) {
        error->one(FLERR, "Nonfinite virtual spin displacement");
      }
      largest = std::max(largest, displacement);
    }
  }
  if (comm->nprocs > 1) {
    MPI_Allreduce(MPI_IN_PLACE, &largest, 1, MPI_DOUBLE, MPI_MAX, world);
  }
  return largest;
}

void PairDeepMD::stage_scalars(const OutputRequest& request) {
  const auto convert = [&](const char* name, std::vector<double>& values) {
    if (!request.has(name)) {
      return;
    }
    for (double& value : values) {
      value = scale[1][1] * value * ener_unit_cvt_factor;
      if (!std::isfinite(value)) {
        throw deepmd::Error(
            DP_INVALID_PROGRAM,
            fmt::format("Nonfinite DeePMD {} in LAMMPS units", name).c_str());
      }
    }
  };
  convert("energy", driver.energy);
  convert("virial", driver.virial);
  convert("atom_energy", driver.atom_energy);
  convert("atom_virial", driver.atom_virial);
}

void PairDeepMD::add_virial(double* target,
                            const double* source,
                            int count) const {
  for (int k = 0; k < count; ++k) {
    target[k] += source[virial_order[k]];
  }
}

void PairDeepMD::tally_scalars(const HostOutput& out) {
  if (eflag_global) {
    eng_vdwl += out.energy[0];
  }
  if (vflag_global) {
    add_virial(virial, out.virial.data(), 6);
  }
  if (!eflag_atom && !cvflag_atom) {
    return;
  }
  for (int i = 0; i < atom->nlocal; ++i) {
    if (eflag_atom) {
      eatom[i] += out.atom_energy[i];
    }
    if (cvflag_atom) {
      add_virial(cvatom[i], out.atom_virial.data() + 9 * static_cast<size_t>(i),
                 9);
    }
  }
}

void PairDeepMD::accept_member(int index,
                               deepmd::Result& result,
                               const OutputRequest& request,
                               bool report) {
  // Values, masks and the conversion to host units can still fail on one
  // domain after the model has completed its transfers.
  std::string failure;
  int rejected = -1;
  try {
    const auto& out = read_member(index, result, request, report);
    if (report) {
      model_deviation.store(index, out.force, out.virial, out.magnetic,
                            out.magnetic_valid);
    }
    if (index == 0) {
      // Reports compare the model values before scaling or accumulation.
      stage_forces();
      stage_scalars(request);
    }
  } catch (const deepmd::Error& e) {
    if (e.status == DP_RUNTIME_ERROR) {
      throw;
    }
    failure = e.what();
    rejected = comm->me;
  }
  if (comm->nprocs > 1 && MPI_Allreduce(MPI_IN_PLACE, &rejected, 1, MPI_INT,
                                        MPI_MAX, world) != MPI_SUCCESS) {
    error->one(FLERR, "Failed to confirm the DeePMD result on all domains.");
  }
  if (rejected >= 0) {
    int length = static_cast<int>(failure.size());
    MPI_Bcast(&length, 1, MPI_INT, rejected, world);
    failure.resize(length);
    MPI_Bcast(failure.data(), length, MPI_CHAR, rejected, world);
    error->all(FLERR, "DeePMD model {} at step {} on rank {}: {}", index + 1,
               update->ntimestep, rejected, failure);
  }
}

void PairDeepMD::compute(int eflag, int vflag) {
  if (vflag & VIRIAL_ATOM) {
    error->all(FLERR,
               "Six-component atomic virials are unsupported. Use compute "
               "centroid/stress/atom NULL pair.");
  }
  if (model_style == ModelStyle::DeepSpin &&
      max_virtual_offset() > offset_limit) {
    error->all(FLERR,
               "Virtual spin displacement exceeds the neighbor cutoff "
               "allowance. After changing moments, use run ... pre yes to "
               "rebuild the neighbor list and ghost atoms.");
  }
  const auto params = step_parameters();
  const bool report = model_deviation.due();
  const int count = report ? static_cast<int>(models.size()) : 1;
  try {
    const auto slots = prepare_frame(params);
    // Device force views borrow their result through the scatter. Keep the
    // lease local to this attempt, including rejection by another domain.
    std::optional<deepmd::Result> driving_result;
    for (int i = 0; i < count; ++i) {
      OutputRequest request;
      request.add("force");
      if (model_style != ModelStyle::DeepMD) {
        request.add("force_mag");
      }
      if (report || (vflag & (VIRIAL_PAIR | VIRIAL_FDOTR))) {
        request.add("virial");
      }
      if (i == 0 && (eflag & ENERGY_GLOBAL)) {
        request.add("energy");
      }
      if (i == 0 && (eflag & ENERGY_ATOM)) {
        request.add("atom_energy");
      }
      if (i == 0 && (vflag & VIRIAL_CENTROID)) {
        request.add("atom_virial");
      }
      models[i].bind(stream.device, domain->nonperiodic ? DP_OPEN : DP_PERIODIC,
                     request, slots);
      auto result = submit_member(i, request, params);
      accept_member(i, result, request, report);
      if (i == 0 && stream.device.kind == DP_CUDA) {
        driving_result.emplace(std::move(result));
      }
    }
    // ev_init clears the pair's global and per-atom accumulators. Defer it
    // until all domains have accepted both the results and any report.
    if (report) {
      model_deviation.write(ener_unit_cvt_factor, force_unit_cvt_factor);
    }
    ev_init(eflag, vflag);
    tally();
    if (driving_result) {
      driving_result->release(&stream);
    }
  } catch (const deepmd::Error& e) {
    error->one(FLERR, e.what());
  }
}
