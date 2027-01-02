// SPDX-License-Identifier: LGPL-3.0-or-later
#include <cmath>
#include <limits>
#include <numeric>

#include "atom.h"
#include "comm.h"
#include "error.h"
#include "frame.h"
#include "neigh_list.h"

using namespace LAMMPS_NS;

namespace {
constexpr DP_Device cpu{DP_CPU, 0};

template <typename T>
DP_View array_view(const T* values,
                   int dtype,
                   uint32_t rank,
                   const int64_t* shape) {
  uint64_t bytes = sizeof(T);
  for (uint32_t i = 0; i < rank; ++i) {
    bytes *= shape[i];
  }
  return {values, {cpu, dtype, rank, shape, nullptr, bytes}};
}

DP_View real_view(const std::vector<double>& values,
                  std::vector<float>& converted,
                  int dtype,
                  uint32_t rank,
                  const int64_t* shape) {
  if (dtype == DP_FLOAT64) {
    return array_view(values.data(), dtype, rank, shape);
  }
  if (dtype != DP_FLOAT32) {
    throw deepmd::Error(DP_INVALID_PROGRAM, "Expected floating point inputs.");
  }
  converted.assign(values.begin(), values.end());
  return array_view(converted.data(), dtype, rank, shape);
}
}  // namespace

int64_t HostFrame::prepare(NeighList* list,
                           const std::vector<int>& mapping,
                           double unit,
                           const StepParameters& parameters) {
  if (!list) {
    error->all(
        FLERR,
        "DeePMD requires an up-to-date neighbor list for all local centers.");
  }
  if (!atom->tag_enable && atom->nghost && comm->nprocs == 1) {
    error->all(FLERR, "DeePMD requires stable atom IDs.");
  }
  neighbors = list;
  length = unit;
  cell = model_cell(*domain, length);
  index_atoms(mapping);
  candidate_radius = 0.;
  if (parameters.atomic_width) {
    atomic = exchange.copy_conditions(parameters.atomic,
                                      parameters.atomic_width, rows);
  }
  positions.resize(3 * rows.size());
  ids.resize(rows.size());
  for (size_t k = 0; k < rows.size(); ++k) {
    const int i = rows[k];
    if (atom->tag_enable) {
      ids[k] = atom->tag[i];
    }
    for (int d = 0; d < 3; ++d) {
      positions[3 * k + d] = (atom->x[i][d] - domain->boxlo[d]) / length;
    }
  }
  // Exclusive hybrid lists may omit centers outside this potential.
  if (list->inum != atom->nlocal) {
    size_t present = 0;
    for (int k = 0; k < list->inum; ++k) {
      present += slots[list->ilist[k]] >= 0;
    }
    if (present != owned) {
      error->one(FLERR, "The neighbor list omits a mapped DeePMD center.");
    }
  }
  return static_cast<int64_t>(rows.size());
}

void HostFrame::candidates(double radius) {
  if (candidate_radius == radius) {
    return;
  }
  candidate_radius = radius;
  const double limit = radius * length;
  offsets.resize(owned + 1);
  sources.clear();
  images.clear();
  const auto* inv = domain->h_inv;
  for (size_t k = 0; k < owned; ++k) {
    const int i = rows[k];
    offsets[k] = sources.size();
    const auto* center = atom->x[i];
    for (int p = 0; p < neighbors->numneigh[i]; ++p) {
      const int j = neighbors->firstneigh[i][p] & NEIGHMASK;
      if (slots[j] < 0) {
        continue;
      }
      const auto* x = atom->x[j];
      const double dx = x[0] - center[0], dy = x[1] - center[1],
                   dz = x[2] - center[2];
      if (dx * dx + dy * dy + dz * dz >= limit * limit) {
        continue;
      }
      sources.push_back(slots[j]);
      if (j < atom->nlocal || exchange.partition()) {
        images.insert(images.end(), {0, 0, 0});
      } else {
        const auto* origin = atom->x[rows[slots[j]]];
        const double a = x[0] - origin[0], b = x[1] - origin[1],
                     c = x[2] - origin[2];
        images.push_back(std::llround(a * inv[0] + b * inv[5] + c * inv[4]));
        images.push_back(std::llround(b * inv[1] + c * inv[3]));
        images.push_back(std::llround(c * inv[2]));
      }
    }
  }
  offsets.back() = sources.size();
}

deepmd::Result HostFrame::evaluate(Model& model,
                                   const OutputRequest& request,
                                   const StepParameters& parameters) {
  if (model.input("stable_ids") && !atom->tag_enable) {
    error->all(FLERR, "Ranked DeePMD neighborhoods require atom IDs.");
  }
  // A dynamic program applies its own precision and selection to every
  // candidate, including the skin. A fixed edge axis admits only the
  // active search radius and the SDK checks the resulting edge count.
  candidates(model.entry->edge_count ? model.radius
                                     : std::numeric_limits<double>::infinity());
  const auto n = static_cast<int64_t>(rows.size());
  const int64_t xyz[] = {n, 3}, box[] = {3, 3},
                edges[] = {static_cast<int64_t>(sources.size()), 3};
  const int64_t row_count = owned + 1;
  FrameInputs inputs;
  inputs.positions = real_view(positions, positions32,
                               model.input("positions")->dtype, 2, xyz);
  std::array<float, 9> cell32;
  if (const auto* box_spec = model.input("cell")) {
    if (box_spec->dtype == DP_FLOAT32) {
      std::copy(cell.begin(), cell.end(), cell32.begin());
      inputs.cell = array_view(cell32.data(), DP_FLOAT32, 2, box);
    } else {
      inputs.cell = array_view(cell.data(), DP_FLOAT64, 2, box);
    }
  }
  types.resize(rows.size());
  inputs.types = array_view(types.data(), DP_INT64, 1, &n);
  const auto* moments = model.input("spin");
  if (moments) {
    spin.resize(3 * rows.size());
  }
  const int64_t na = parameters.atomic_width;
  for (size_t k = 0; k < rows.size(); ++k) {
    const int i = rows[k];
    types[k] = model.types[atom->type[i] - 1];
    if (moments) {
      const auto* s = atom->sp[i];
      for (int d = 0; d < 3; ++d) {
        spin[3 * k + d] = s[d] * s[3];
      }
    }
  }
  const auto stable_ids = array_view(ids.data(), DP_INT64, 1, &n);
  const DP_Neighbors list{array_view(offsets.data(), DP_INT64, 1, &row_count),
                          array_view(sources.data(), DP_INT64, 1, edges),
                          array_view(images.data(), DP_INT64, 2, edges),
                          model.input("stable_ids") ? &stable_ids : nullptr};
  const int64_t nf = parameters.frame.size(), ap[] = {n, na},
                nc = parameters.charge_spin.size();
  int64_t first_type;
  const int64_t one = 1;
  if (parameters.first_atom_type && model.input("first_atom_type")) {
    first_type = model.types[parameters.first_atom_type - 1];
    inputs.first_type = array_view(&first_type, DP_INT64, 1, &one);
  }
  if (moments) {
    inputs.spin = real_view(spin, spin32, moments->dtype, 2, xyz);
  }
  if (nf) {
    inputs.frame = real_view(parameters.frame, frame32,
                             model.input("fparam")->dtype, 1, &nf);
  }
  if (na) {
    inputs.atomic =
        real_view(atomic, atomic32, model.input("aparam")->dtype, 2, ap);
  }
  if (nc) {
    inputs.charge = array_view(parameters.charge_spin.data(), DP_INT64, 1, &nc);
  }
  return inputs.evaluate(*model.session, request, list, exchange.partition());
}

void HostFrame::read(const deepmd::Result& result,
                     const char* name,
                     int width,
                     std::vector<double>& destination,
                     std::vector<uint8_t>* valid) const {
  const auto output = result.get_output(name);
  const auto& layout = output.values.layout;
  const bool atomic = output.distribution == DP_OWNED_ROWS;
  const size_t size = atomic ? owned : 1;
  if (layout.device.kind != DP_CPU ||
      (layout.dtype != DP_FLOAT32 && layout.dtype != DP_FLOAT64) ||
      layout.rank < 1 || layout.shape[0] != 1 || output.row_map ||
      (atomic &&
       (layout.rank < 2 || layout.shape[1] != static_cast<int64_t>(size)))) {
    throw deepmd::Error(
        DP_INVALID_PROGRAM,
        fmt::format("Unexpected layout for DeePMD output {}", name).c_str());
  }
  const auto channels = std::accumulate(layout.shape + (atomic ? 2 : 1),
                                        layout.shape + layout.rank, int64_t{1},
                                        std::multiplies<>());
  if (channels != width) {
    throw deepmd::Error(
        DP_INVALID_PROGRAM,
        fmt::format("Unexpected channel count for DeePMD output {}", name)
            .c_str());
  }
  const auto* mask =
      output.valid ? static_cast<const uint8_t*>(output.valid->data) : nullptr;
  unpack(output, width, output.values.data, mask, destination, valid);
}
