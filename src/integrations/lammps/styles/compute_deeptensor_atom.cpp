// SPDX-License-Identifier: LGPL-3.0-or-later
#include "compute_deeptensor_atom.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>

#include "atom.h"
#include "comm.h"
#include "deviation_report.h"
#include "error.h"
#include "force.h"
#include "lammps.h"
#include "memory.h"
#include "neigh_request.h"
#include "neighbor.h"
#include "pair.h"
#include "update.h"

using namespace LAMMPS_NS;

namespace {

// Pair::init has populated cutsq, but Neighbor::init has not yet computed
// the minimum neighbor cutoff for this run.
bool pair_covers_cutoff(const Pair* pair, int ntypes, double cutoff) {
  if (!pair || pair->cutforce < cutoff) {
    return false;
  }
  const double cutsq = cutoff * cutoff;
  for (int i = 1; i <= ntypes; ++i) {
    for (int j = i; j <= ntypes; ++j) {
      if (pair->cutsq[i][j] < cutsq) {
        return false;
      }
    }
  }
  return true;
}

// LAMMPS releases with distinct maximum and fixed cutoffs require a
// uniform analysis radius even when pair cutoffs depend on the types.
template <typename Request>
auto set_tensor_cutoff(Request* request, double radius, int)
    -> decltype(request->set_cutoff_fixed(radius)) {
  request->set_cutoff_fixed(radius);
}

template <typename Request>
void set_tensor_cutoff(Request* request, double radius, long) {
  request->set_cutoff(radius);
}

}  // namespace

ComputeDeeptensorAtom::ComputeDeeptensorAtom(LAMMPS* lmp, int narg, char** arg)
    : Compute(lmp, narg, arg), frame(lmp) {
  if (narg != 4) {
    error->all(FLERR, "Compute deeptensor/atom expects one tensor model file");
  }
  if (std::strcmp(update->unit_style, "lj") == 0) {
    error->all(FLERR, "Compute deeptensor/atom does not support units lj");
  }
  try {
    model.emplace(arg[3]);
  } catch (const deepmd::Error& e) {
    error->one(FLERR, e.what());
  }
  input_path = DeviationReport::resolve_input_path(lmp, arg[3]);
  peratom_flag = 1;
  const auto& info = model->info();
  if (lmp->citeme) {
    for (uint64_t i = 0; i < info.citation_count; ++i) {
      cite_deepmd(lmp->citeme, info.citations[i]);
    }
  }
  model->layout = comm->nprocs > 1 ? DP_DOMAIN : DP_CANDIDATES;
  for (uint64_t i = 0; i < info.entry_count; ++i) {
    const auto& entry = info.entries[i];
    if (entry.layout != model->layout || entry.device_kind != DP_CPU) {
      continue;
    }
    for (const char* name : {"dipole", "polar"}) {
      if (!quantity(entry.outputs, entry.output_count, name)) {
        continue;
      }
      if (request.count && std::strcmp(name, request.fields[0].name) != 0) {
        error->all(
            FLERR,
            "Ambiguous tensor model with both dipole and polar outputs.");
      }
      if (!request.count) {
        request.add(name);
      }
    }
  }
  if (!request.count) {
    error->all(FLERR, "Expected an external-neighbor dipole or polar model.");
  }
  size_peratom_cols =
      std::strcmp(request.fields[0].name, "dipole") == 0 ? 3 : 9;
}

ComputeDeeptensorAtom::~ComputeDeeptensorAtom() { memory->destroy(array_atom); }

void ComputeDeeptensorAtom::init() {
  if (domain->nonperiodic &&
      (domain->xperiodic || domain->yperiodic || domain->zperiodic)) {
    error->all(FLERR,
               "A tensor entry requires entirely periodic or open boundaries.");
  }
  // LAMMPS type i addresses model element i - 1 independently of pair_coeff.
  if (atom->ntypes > static_cast<int>(model->info().type_count)) {
    error->all(FLERR, "The tensor model does not define all LAMMPS types.");
  }
  model->types.resize(atom->ntypes);
  std::iota(model->types.begin(), model->types.end(), 0);
  model->radius = model->info().cutoff;
  try {
    model->bind({DP_CPU, 0}, domain->nonperiodic ? DP_OPEN : DP_PERIODIC,
                request, atom->natoms);
  } catch (const deepmd::Error& e) {
    error->one(FLERR, e.what());
  }
  const auto* field =
      quantity(model->entry->outputs, model->entry->output_count,
               request.fields[0].name);
  const std::string_view label = field->unit ? field->unit : "";
  unit = label == "Å³"  ? std::pow(force->angstrom, 3)
         : label == "Å" ? force->angstrom
                        : 1.;

  const double cutoff = model->radius * force->angstrom;
  const double radius = cutoff + neighbor->skin;
  const double pair_range =
      force->pair ? force->pair->cutforce + neighbor->skin : 0.;
  if (std::max(pair_range, comm->cutghostuser) < radius) {
    error->all(FLERR,
               "Compute deeptensor/atom requires a ghost range covering the "
               "model cutoff plus skin. Increase comm_modify cutoff");
  }
  if (neighbor->style != Neighbor::BIN && neighbor->style != Neighbor::NSQ) {
    error->all(FLERR,
               "Compute deeptensor/atom requires neighbor style bin or nsq");
  }
  // A list first built at an intermittent output step would use a
  // different displacement origin from the global skin check.
  auto* request = neighbor->add_request(this, NeighConst::REQ_FULL);
  // LAMMPS compares requests before adding the skin or deciding whether
  // the pair list covers every type pair. Both affect list reuse across runs.
  const auto coverage =
      std::pair{radius, pair_covers_cutoff(force->pair, atom->ntypes, cutoff)};
  if (coverage != list_coverage) {
    list_coverage = coverage;
    request_id = 1 - request_id;
  }
  request->set_id(request_id);
  set_tensor_cutoff(request, cutoff, 0);
}

void ComputeDeeptensorAtom::setup() {
  check_neighbor_coverage(lmp, list, model->types);
}

void ComputeDeeptensorAtom::init_list(int, NeighList* ptr) { list = ptr; }

void ComputeDeeptensorAtom::compute_peratom() {
  if (!list) {
    error->all(FLERR,
               "Compute deeptensor/atom requires run 0 before extraction");
  }
  if (atom->nmax > nmax) {
    nmax = atom->nmax;
    memory->destroy(array_atom);
    memory->create(array_atom, nmax, size_peratom_cols,
                   "deeptensor/atom:tensor");
  }

  try {
    frame.prepare(list, model->types, force->angstrom, {});
    auto result = frame.evaluate(*model, request, {});
    frame.read(result, request.fields[0].name, size_peratom_cols, values,
               &valid);
    result.release();
  } catch (const deepmd::Error& e) {
    error->one(FLERR, e.what());
  }

  // The group restricts output rows only. Undeclared units retain the
  // original label values regardless of the host's geometry conversion.
  for (int i = 0; i < atom->nlocal; ++i) {
    const auto offset = static_cast<size_t>(i) * size_peratom_cols;
    const bool selected = (atom->mask[i] & groupbit) && valid[i];
    for (int j = 0; j < size_peratom_cols; ++j) {
      array_atom[i][j] = selected ? values[offset + j] * unit : 0.;
    }
  }
  invoked_peratom = update->ntimestep;
}

double ComputeDeeptensorAtom::memory_usage() {
  return static_cast<double>(nmax) * size_peratom_cols * sizeof(double) +
         model->types.capacity() * sizeof(int) +
         values.capacity() * sizeof(double) + valid.capacity();
}
