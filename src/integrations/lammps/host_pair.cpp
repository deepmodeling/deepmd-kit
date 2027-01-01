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
#include "pair_deepmd.h"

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

void AtomMapping::check_frame(const std::vector<double>& parameters) const {
  if (exchange.partition() && !parameters.empty()) {
    // A variable or compute may depend on rank-local data. A frame
    // parameter must describe the same physical state on all domains.
    auto expected = parameters;
    MPI_Bcast(expected.data(), static_cast<int>(expected.size()), MPI_DOUBLE, 0,
              world);
    if (expected != parameters) {
      error->one(FLERR, "Different fparam values on the simulation ranks.");
    }
  }
}

void HostFrame::prepare(NeighList* list,
                        const std::vector<int>& mapping,
                        double unit) {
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
}

void HostFrame::candidates(double radius) {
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
  const auto dtype = model.entry->inputs[0].dtype;
  const auto positions_view = real_view(positions, positions32, dtype, 2, xyz);
  std::array<float, 9> cell32;
  const uint8_t periodic = domain->nonperiodic ? 0 : 1;
  const uint8_t pbc[] = {periodic, periodic, periodic};
  DP_View box_view{};
  if (periodic) {
    if (dtype == DP_FLOAT32) {
      std::copy(cell.begin(), cell.end(), cell32.begin());
      box_view = array_view(cell32.data(), dtype, 2, box);
    } else {
      box_view = array_view(cell.data(), dtype, 2, box);
    }
  }
  types.resize(rows.size());
  const auto* moments = model.input("spin");
  if (moments) {
    spin.resize(3 * rows.size());
  }
  const int64_t na = parameters.atomic_width;
  if (na) {
    atomic = exchange.copy_conditions(parameters.atomic, na, rows);
  }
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
  DP_Input inputs[5]{};
  DP_Call call{};
  auto add = [&](const char* name, DP_View values) {
    inputs[call.frames.input_count++] = {name, values, nullptr, nullptr};
  };
  int64_t first_type;
  const int64_t one = 1;
  if (parameters.first_atom_type && model.input("first_atom_type")) {
    first_type = model.types[parameters.first_atom_type - 1];
    add("first_atom_type", array_view(&first_type, DP_INT64, 1, &one));
  }
  if (moments) {
    add("spin", real_view(spin, spin32, moments->dtype, 2, xyz));
  }
  if (nf) {
    add("fparam", real_view(parameters.frame, frame32,
                            model.input("fparam")->dtype, 1, &nf));
  }
  if (na) {
    add("aparam",
        real_view(atomic, atomic32, model.input("aparam")->dtype, 2, ap));
  }
  if (nc) {
    add("charge_spin",
        array_view(parameters.charge_spin.data(), DP_INT64, 1, &nc));
  }
  call.frames.inputs = inputs;
  check_frame(parameters.frame);
  call.frames.positions = &positions_view;
  call.frames.atom_types = array_view(types.data(), DP_INT64, 1, &n);
  call.frames.pbc = array_view(pbc, DP_BOOL, 1, box);
  call.frames.cell = periodic ? &box_view : nullptr;
  call.neighbors = &list;
  call.partition = exchange.partition();
  call.outputs = request.fields.data();
  call.output_count = request.count;
  return model.session->evaluate(call);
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

void PairDeepMDHost::prepare_frame() {
  frame.prepare(list, type_idx_map, dist_unit_cvt_factor);
}

deepmd::Result PairDeepMDHost::submit_member(int index,
                                             const OutputRequest& request,
                                             const StepParameters& params) {
  return frame.evaluate(models[index], request, params);
}

const HostOutput& PairDeepMDHost::read_member(int index,
                                              deepmd::Result& result,
                                              const OutputRequest& request,
                                              bool) {
  auto& out = index == 0 ? driver : comparison;
  frame.read(result, "force", 3, out.force);
  if (request.has("force_mag")) {
    frame.read(result, "force_mag", 3, out.magnetic, &out.magnetic_valid);
  }
  if (request.has("virial")) {
    frame.read(result, "virial", 9, out.virial);
  }
  if (request.has("energy")) {
    frame.read(result, "energy", 1, out.energy);
  }
  if (request.has("atom_energy")) {
    frame.read(result, "atom_energy", 1, out.atom_energy);
  }
  if (request.has("atom_virial")) {
    frame.read(result, "atom_virial", 9, out.atom_virial);
  }
  result.release();
  return out;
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

void PairDeepMDHost::stage_forces() {
  const double factor = scale[1][1];
  for (int i = 0; i < atom->nlocal; ++i) {
    if (type_idx_map[atom->type[i] - 1] < 0) {
      continue;
    }
    const bool magnetic = !driver.magnetic.empty() && driver.magnetic_valid[i];
    for (int k = 0; k < 3; ++k) {
      const size_t offset = 3 * static_cast<size_t>(i) + k;
      auto& f = driver.force[offset];
      f = atom->f[i][k] + factor * f * force_unit_cvt_factor;
      if (!std::isfinite(f)) {
        throw deepmd::Error(DP_INVALID_PROGRAM,
                            "Nonfinite DeePMD force in LAMMPS units");
      }
      if (magnetic) {
        auto& fm = driver.magnetic[offset];
        fm = atom->fm[i][k] +
             factor * fm * atom->sp[i][3] * precession_unit_cvt_factor;
        if (!std::isfinite(fm)) {
          throw deepmd::Error(DP_INVALID_PROGRAM,
                              "Nonfinite DeePMD force_mag in LAMMPS units");
        }
      }
    }
  }
}

void PairDeepMDHost::tally() {
  for (int i = 0; i < atom->nlocal; ++i) {
    if (type_idx_map[atom->type[i] - 1] < 0) {
      continue;
    }
    const size_t offset = 3 * static_cast<size_t>(i);
    std::copy_n(driver.force.data() + offset, 3, atom->f[i]);
    if (!driver.magnetic.empty() && driver.magnetic_valid[i]) {
      std::copy_n(driver.magnetic.data() + offset, 3, atom->fm[i]);
    }
  }
  tally_scalars(driver);
}

double PairDeepMDHost::fparam_derivative(const ParameterReference& source,
                                         double delta) {
  if (models.size() != 1) {
    error->all(
        FLERR,
        "compute deepmd/fparam/dedn requires one model in pair_style deepmd.");
  }
  if (!initialized || !list) {
    error->all(
        FLERR,
        "deepmd/fparam/dedn requires run 0 after pair_style or pair_coeff");
  }
  auto params = step_parameters(&source);
  try {
    auto& model = models.front();
    OutputRequest request;
    request.add("energy");
    model.bind(stream.device, domain->nonperiodic ? DP_OPEN : DP_PERIODIC,
               request);
    const bool fp32 = model.input("fparam")->dtype == DP_FLOAT32;
    const auto rounded = [fp32](double x) -> double {
      return fp32 ? static_cast<float>(x) : x;
    };
    const auto x = params.frame[0];
    const double lower = rounded(x - delta), center = rounded(x),
                 upper = rounded(x + delta);
    const auto width = upper - lower;
    if (!(lower < center && center < upper && std::isfinite(width))) {
      error->all(
          FLERR,
          "compute deepmd/fparam/dedn requires distinct finite perturbations "
          "on both sides of the source. Check the source and adjust delta.");
    }
    prepare_frame();
    const auto energy = [&](double value) {
      params.frame[0] = value;
      auto result = frame.evaluate(model, request, params);
      std::vector<double> e;
      frame.read(result, "energy", 1, e);
      result.release();
      return e[0];
    };
    const auto plus = energy(upper);
    return (plus - energy(lower)) * scale[1][1] * ener_unit_cvt_factor / width;
  } catch (const deepmd::Error& e) {
    error->one(FLERR, e.what());
  }
}
