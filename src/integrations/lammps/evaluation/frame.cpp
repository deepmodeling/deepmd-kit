// SPDX-License-Identifier: LGPL-3.0-or-later
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <unordered_map>

#include "atom.h"
#include "comm.h"
#include "error.h"
#include "lammps.h"
#include "neigh_list.h"
#include "neighbor.h"
#ifdef LMP_KOKKOS
#include "atom_kokkos.h"
#include "atom_masks.h"
#endif
#include "force.h"
#include "frame.h"

using namespace LAMMPS_NS;

// Neighbor::init resolves hybrid skip tables and special-bond flags after
// pair and compute initialization. Check the effective selection at setup,
// before any model or report can consume an incomplete neighborhood.
void LAMMPS_NS::check_neighbor_coverage(LAMMPS* lmp,
                                        const NeighList* list,
                                        const std::vector<int>& mapping) {
  const auto* neighbor = lmp->neighbor;
  auto* atom = lmp->atom;
  auto* error = lmp->error;
  if (!list || neighbor->includegroup) {
    error->all(
        FLERR,
        "DeePMD requires a full neighbor list without neigh_modify include.");
  }
  if (neighbor->nex_group || neighbor->nex_mol) {
    error->all(
        FLERR,
        "Group and molecule exclusions can remove required DeePMD neighbors.");
  }
  for (int k = 0; k < neighbor->nex_type; ++k) {
    const int i = neighbor->ex1_type[k], j = neighbor->ex2_type[k];
    if (mapping[i - 1] >= 0 && mapping[j - 1] >= 0) {
      error->all(
          FLERR,
          "neigh_modify exclude removes required DeePMD type pair {} {}.", i,
          j);
    }
  }
  if (list->ijskip) {
    for (int i = 1; i <= atom->ntypes; ++i) {
      if (mapping[i - 1] < 0) {
        continue;
      }
      for (int j = 1; j <= atom->ntypes; ++j) {
        if (mapping[j - 1] >= 0 && list->ijskip[i][j]) {
          error->all(
              FLERR,
              "Hybrid coefficients omit required DeePMD type pair {} {}.", i,
              j);
        }
      }
    }
  }
  if (!atom->nbonds) {
    return;
  }
#ifdef LMP_KOKKOS
  if (lmp->atomKK) {
    lmp->atomKK->sync(Host, TYPE_MASK | SPECIAL_MASK);
  }
#endif
  for (int level = 1; level <= 3; ++level) {
    if (neighbor->special_flag[level]) {
      continue;
    }
    if (atom->molecular == Atom::TEMPLATE) {
      error->all(FLERR,
                 "Template molecules require nonzero special_bonds weights for "
                 "DeePMD.");
    }
    for (int i = 0; i < atom->nlocal; ++i) {
      if (mapping[atom->type[i] - 1] < 0) {
        continue;
      }
      const int first = level == 1 ? 0 : atom->nspecial[i][level - 2];
      for (int k = first; k < atom->nspecial[i][level - 1]; ++k) {
        const int j = atom->map(atom->special[i][k]);
        if (j < 0 || mapping[atom->type[j] - 1] >= 0) {
          error->one(FLERR,
                     "Zero special_bonds weights can remove required DeePMD "
                     "neighbors at level {}.",
                     level);
        }
      }
    }
  }
}

void AtomMapping::index_atoms(const std::vector<int>& mapping) {
  const bool compact =
      std::find(mapping.begin(), mapping.end(), -1) != mapping.end();
  const bool distributed = comm->nprocs > 1;
  const int n = atom->nlocal + atom->nghost;
  rows.clear();
  slots.assign(n, -1);
  const auto append = [&](int i) {
    if (!compact || mapping[atom->type[i] - 1] >= 0) {
      slots[i] = static_cast<int>(rows.size());
      rows.push_back(i);
    }
  };
  for (int i = 0; i < atom->nlocal; ++i) {
    append(i);
  }
  owned = rows.size();
  if (distributed) {
    // Ghost positions already include their lattice translations. Preserve
    // the brick receive order so the reverse swaps return each image once.
    for (int i = atom->nlocal; i < n; ++i) {
      append(i);
    }
    exchange.bind(comm, world, slots, owned);
    return;
  }
  std::unordered_map<tagint, int> lookup;
  if (atom->map_style == Atom::MAP_NONE && atom->nghost) {
    lookup.reserve(rows.size());
    for (int i : rows) {
      lookup.emplace(atom->tag[i], i);
    }
  }
  // A periodic ghost already includes its lattice translation. Recover
  // the owner by tag, independent of whether the host maintains an atom map.
  for (int j = atom->nlocal; j < atom->nlocal + atom->nghost; ++j) {
    if (compact && mapping[atom->type[j] - 1] < 0) {
      continue;
    }
    const tagint tag = atom->tag[j];
    const auto it = lookup.find(tag);
    const int owner = atom->map_style == Atom::MAP_NONE
                          ? (it == lookup.end() ? -1 : it->second)
                          : atom->map(tag);
    if (owner < 0 || owner >= atom->nlocal) {
      error->one(FLERR, "Missing local owner of a periodic image.");
    }
    slots[j] = slots[owner];
  }
}

// Both CPU results and downloaded device fields have the model's row order.
// An absent optional row has no value to inspect, even if its storage is NaN.
void AtomMapping::unpack(const DP_OutputView& output,
                         int width,
                         const void* values,
                         const uint8_t* mask,
                         std::vector<double>& destination,
                         std::vector<uint8_t>* valid) const {
  const bool atomic = output.distribution == DP_OWNED_ROWS;
  const auto* name = output.definition.name;
  const size_t size = atomic ? owned : 1;
  destination.assign((atomic ? static_cast<size_t>(atom->nlocal) : 1) * width,
                     0.);
  // A replicated frame contributes exactly once to the simulation group.
  if (output.distribution == DP_WHOLE_FRAME && comm->me != 0) {
    return;
  }
  if (valid) {
    valid->assign(atom->nlocal, 0);
  }
  for (size_t k = 0; k < size; ++k) {
    if (mask && !mask[k]) {
      if (!valid) {
        throw deepmd::Error(
            DP_INVALID_PROGRAM,
            fmt::format("Invalid DeePMD output {} at row {}", name, k).c_str());
      }
      continue;
    }
    const size_t i = atomic ? rows[k] : 0;
    if (valid) {
      (*valid)[i] = 1;
    }
    for (int d = 0; d < width; ++d) {
      const auto index = k * width + d;
      const double value = output.values.layout.dtype == DP_FLOAT64
                               ? static_cast<const double*>(values)[index]
                               : static_cast<const float*>(values)[index];
      if (!std::isfinite(value)) {
        throw deepmd::Error(
            DP_INVALID_PROGRAM,
            fmt::format("Nonfinite DeePMD output {} at row {}, component {}",
                        name, k, d)
                .c_str());
      }
      destination[i * width + d] = value;
    }
  }
}

deepmd::Result FrameInputs::evaluate(Model& model,
                                     const OutputRequest& request,
                                     const DP_Neighbors& neighbors,
                                     const DP_Partition* partition,
                                     const DP_Stream* stream) const {
  DP_Input inputs[5]{};
  DP_Call call{};
  const auto add = [&](const char* name, const DP_View& field) {
    if (field.layout.rank) {
      inputs[call.frames.input_count++] = {name, field, nullptr, nullptr};
    }
  };
  add("first_atom_type", first_type);
  add("spin", spin);
  add("fparam", frame);
  add("aparam", atomic);
  add("charge_spin", charge);
  const uint8_t periodic = cell.layout.rank != 0;
  const uint8_t flags[] = {periodic, periodic, periodic};
  const int64_t axes = 3;
  call.frames.inputs = inputs;
  call.frames.positions = &positions;
  call.frames.atom_types = types;
  call.frames.pbc = {flags, {{DP_CPU, 0}, DP_BOOL, 1, &axes, nullptr, 3}};
  call.frames.cell = periodic ? &cell : nullptr;
  call.neighbors = &neighbors;
  call.partition = partition;
  call.outputs = request.fields.data();
  call.output_count = request.count;
  call.stream = stream;
  return stream ? model.session->submit(call) : model.session->evaluate(call);
}
