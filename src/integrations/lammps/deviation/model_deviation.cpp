// SPDX-License-Identifier: LGPL-3.0-or-later
#include "model_deviation.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <deepmd/deepmd.hpp>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

#include "atom.h"
#ifdef LMP_KOKKOS
#include "atom_kokkos.h"
#include "atom_masks.h"
#endif
#include "comm.h"
#include "error.h"
#include "lammps.h"
#include "update.h"
#include "utils.h"

using namespace LAMMPS_NS;

namespace {
constexpr DP_Device cpu{DP_CPU, 0};

constexpr double missing = std::numeric_limits<double>::quiet_NaN();

// A version mismatch leaves DP_Error untouched. Every failed call needs a
// nonempty diagnostic so all ranks reject the same step.
bool compare_members(const DP_Comparison& comparison,
                     const DP_Destination& result,
                     char (&diagnostic)[256]) {
  DP_Error details{diagnostic, sizeof diagnostic, 0, 0};
  const auto status =
      dp_deviation(DP_ABI_VERSION, &comparison, &result, &details);
  if (status != DP_OK && !diagnostic[0]) {
    std::snprintf(diagnostic, sizeof diagnostic,
                  "dp_deviation failed with status %d",
                  static_cast<int>(status));
  }
  return status == DP_OK;
}

std::optional<double> model_level(std::optional<double> level, double unit) {
  if (level) {
    *level /= unit;
  }
  return level;
}
}  // namespace

ModelDeviation::ModelDeviation(LAMMPS* lmp) : Pointers(lmp), report(lmp) {}

void ModelDeviation::setup(Options options_,
                           const std::vector<std::string>& models,
                           bool magnetic_,
                           bool append_) {
  report.setup(std::move(options_), models, magnetic_, append_);
  rows_.clear();
  virials.assign(9 * static_cast<std::size_t>(report.nmodels), 0.0);
}

void ModelDeviation::select_types(const std::vector<int>& mapping) {
  force_types.resize(mapping.size());
  for (std::size_t i = 0; i < mapping.size(); ++i) {
    force_types[i] = mapping[i] >= 0;
  }
}

bool ModelDeviation::due() const {
  return report.enabled() && update->ntimestep % report.options.out_freq == 0;
}

void ModelDeviation::store(int model,
                           const std::vector<double>& force,
                           const std::vector<double>& virial,
                           const std::vector<double>& force_mag,
                           const std::vector<uint8_t>& magnetic_valid) {
  const std::size_t nall = force.size() / 3;
  if (model == 0) {
    rows_.resize(nall * width());
    magnetic_rows = magnetic_valid;
  } else if (magnetic_rows != magnetic_valid) {
    throw deepmd::Error(
        DP_INVALID_PROGRAM,
        "Incompatible magnetic force validity across ensemble members.");
  }
  for (std::size_t ii = 0; ii < nall; ++ii) {
    double* row = rows_.data() + ii * width() + model * model_width();
    for (int dd = 0; dd < 3; ++dd) {
      row[dd] = force[3 * ii + dd];
      if (report.magnetic) {
        row[3 + dd] = force_mag[3 * ii + dd];
      }
    }
  }
  std::copy_n(virial.begin(), 9, virials.begin() + 9 * model);
}

void ModelDeviation::gather_atoms(std::vector<double>& local) {
#ifdef LMP_KOKKOS
  if (atomKK) {
    atomKK->sync(Host, TAG_MASK);
  }
#endif
  // The serial LAMMPS MPI stubs accept mutable send buffers.
  int nlocal = atom->nlocal;
  const int nprocs = comm->nprocs;
  const bool root = comm->me == 0;
  // Every rank must accept the layout before entering either gather.
  std::vector<int> counts(nprocs), displacements(nprocs);
  MPI_Allgather(&nlocal, 1, MPI_INT, counts.data(), 1, MPI_INT, world);
  std::int64_t total = 0;
  for (int i = 0; i < nprocs; ++i) {
    if (total > std::numeric_limits<int>::max()) {
      error->all(FLERR,
                 "Atomic model deviation exceeds MPI displacement range");
    }
    displacements[i] = static_cast<int>(total);
    total += counts[i];
  }
  if (total != atom->natoms) {
    error->all(FLERR, "Atomic model deviation requires one row per atom");
  }
  std::vector<tagint> tags(root ? atom->natoms : 0);
  std::vector<double> deviation(tags.size());
  MPI_Gatherv(atom->tag, nlocal, MPI_LMP_TAGINT, tags.data(), counts.data(),
              displacements.data(), MPI_LMP_TAGINT, 0, world);
  MPI_Gatherv(local.data(), nlocal, MPI_DOUBLE, deviation.data(), counts.data(),
              displacements.data(), MPI_DOUBLE, 0, world);
  if (root) {
    // Sort by atom ID because IDs can have gaps after deletion.
    std::vector<bigint> order(tags.size());
    std::iota(order.begin(), order.end(), bigint{0});
    std::sort(order.begin(), order.end(),
              [&](bigint a, bigint b) { return tags[a] < tags[b]; });
    local.resize(order.size());
    std::transform(order.begin(), order.end(), local.begin(),
                   [&](bigint i) { return deviation[i]; });
  }
}

// Each member borrows three adjacent components of a fully returned row.
// Magnetic and spatial forces have independent units and valid sites.
ForceStatistics ModelDeviation::force_statistics(
    bool moment,
    std::optional<double> level,
    std::vector<double>& values,
    char (&diagnostic)[256]) const {
  const int64_t nlocal = atom->nlocal;
  const int64_t shape[] = {nlocal, 3};
  const int64_t strides[] = {width(), 1};
  std::vector<DP_View> members(report.nmodels);
  std::vector<uint8_t> mask(nlocal), valid(nlocal);
  const DP_Layout flags{cpu, DP_BOOL, 1, shape, nullptr, mask.size()};
  const DP_View selection{mask.data(), flags};
  const DP_Destination output{
      {values.data(),
       {cpu, DP_FLOAT64, 1, shape, nullptr, values.size() * sizeof(double)}},
      {valid.data(), flags},
      nullptr};

  for (int64_t i = 0; i < nlocal; ++i) {
    mask[i] = moment ? magnetic_rows[i] : force_types[atom->type[i] - 1];
  }
  for (int m = 0; m < report.nmodels; ++m) {
    const auto start = nlocal ? m * model_width() + (moment ? 3 : 0) : 0;
    members[m] = {nlocal ? rows_.data() + start : nullptr,
                  {cpu, DP_FLOAT64, 2, shape, strides,
                   (rows_.size() - start) * sizeof(double)}};
  }
  const DP_Comparison comparison{moment ? "force_mag" : "force",
                                 members.data(),
                                 members.size(),
                                 &selection,
                                 nullptr,
                                 level ? &*level : nullptr,
                                 nullptr};
  ForceStatistics stats;
  if (!compare_members(comparison, output, diagnostic)) {
    return stats;
  }
  for (int64_t i = 0; i < nlocal; ++i) {
    if (!valid[i]) {
      values[i] = missing;
      continue;
    }
    stats.maximum = std::max(stats.maximum, values[i]);
    stats.minimum = std::min(stats.minimum, values[i]);
    stats.sum += values[i];
    ++stats.count;
  }
  return stats;
}

double ModelDeviation::virial_deviation(int64_t atoms,
                                        double energy_unit) const {
  std::vector<DP_View> members(report.nmodels);
  char diagnostic[256]{};
  const int64_t tensor[] = {1, 3, 3};
  const DP_View counts{&atoms,
                       {cpu, DP_INT64, 1, tensor, nullptr, sizeof atoms}};
  for (int m = 0; m < report.nmodels; ++m) {
    members[m] = {virials.data() + 9 * m,
                  {cpu, DP_FLOAT64, 3, tensor, nullptr, 9 * sizeof(double)}};
  }
  const auto level = model_level(report.options.relative_v, energy_unit);
  const DP_Comparison comparison{"virial",       members.data(),
                                 members.size(), nullptr,
                                 &counts,        level ? &*level : nullptr,
                                 nullptr};
  double virial;
  uint8_t present;
  const DP_Destination result{
      {&virial, {cpu, DP_FLOAT64, 1, tensor, nullptr, sizeof virial}},
      {&present, {cpu, DP_BOOL, 1, tensor, nullptr, sizeof present}},
      nullptr};
  if (!compare_members(comparison, result, diagnostic)) {
    error->all(FLERR, "Model deviation: {}", diagnostic);
  }
  return present ? virial * (level ? 1. : energy_unit) : missing;
}

void ModelDeviation::write(double ener_unit, double force_unit) {
  if (report.options.atomic && !atom->tag_enable) {
    error->all(FLERR, "Atomic model deviation requires atom IDs");
  }
#ifdef LMP_KOKKOS
  if (atomKK) {
    atomKK->sync(Host, TYPE_MASK);
  }
#endif
  // Compare spatial forces last so optional per-site output reuses the
  // same buffer as the magnetic reduction.
  std::vector<double> values(atom->nlocal);
  char diagnostic[256]{};
  ForceStatistics force, spin;
  if (report.magnetic) {
    spin = force_statistics(true,
                            model_level(report.options.relative_mag, ener_unit),
                            values, diagnostic);
  }
  if (!diagnostic[0]) {
    force = force_statistics(false,
                             model_level(report.options.relative, force_unit),
                             values, diagnostic);
  }

  // All ranks, including empty ones, reach the same collectives before
  // rejecting a failed member or gathering individual deviations.
  if (comm->nprocs > 1) {
    double limits[] = {diagnostic[0] ? static_cast<double>(comm->me) : -1.,
                       force.maximum, -force.minimum, spin.maximum,
                       -spin.minimum};
    MPI_Allreduce(MPI_IN_PLACE, limits, report.magnetic ? 5 : 3, MPI_DOUBLE,
                  MPI_MAX, world);
    if (limits[0] >= 0) {
      MPI_Bcast(diagnostic, sizeof diagnostic, MPI_CHAR,
                static_cast<int>(limits[0]), world);
    }
    double sums[] = {force.sum, spin.sum};
    bigint counts[] = {force.count, spin.count};
    MPI_Allreduce(MPI_IN_PLACE, sums, report.magnetic ? 2 : 1, MPI_DOUBLE,
                  MPI_SUM, world);
    MPI_Allreduce(MPI_IN_PLACE, counts, report.magnetic ? 2 : 1, MPI_LMP_BIGINT,
                  MPI_SUM, world);
    force = {limits[1], -limits[2], sums[0], counts[0]};
    spin = {limits[3], -limits[4], sums[1], counts[1]};
    MPI_Allreduce(MPI_IN_PLACE, virials.data(),
                  static_cast<int>(virials.size()), MPI_DOUBLE, MPI_SUM, world);
  }
  if (diagnostic[0]) {
    error->all(FLERR, "Model deviation at step {}: {}", update->ntimestep,
               diagnostic);
  }

  // Gather and validate the entire row before writing any of its columns.
  if (report.options.atomic) {
    gather_atoms(values);
  }
  report.write(virial_deviation(force.count, ener_unit), force, spin, values,
               force_unit, ener_unit);
}
