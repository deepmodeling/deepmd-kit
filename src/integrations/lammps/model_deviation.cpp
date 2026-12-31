// SPDX-License-Identifier: LGPL-3.0-or-later
#include "model_deviation.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iomanip>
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
#include "compute_deeptensor_atom.h"
#include "error.h"
#include "lammps.h"
#include "model_common.h"
#include "modify.h"
#include "update.h"
#include "utils.h"

using namespace LAMMPS_NS;

namespace {
namespace fs = std::filesystem;

// A report may be a dangling symlink whose target will be created on open.
// Resolve its parent and final link before comparing two absent targets.
fs::path creation_path(fs::path path) {
  while (fs::is_symlink(path)) {
    path = path.parent_path() / fs::read_symlink(path);
  }
  return fs::weakly_canonical(path);
}

// Only the writer touches the filesystem. Report its errors on every rank
// before the caller can start another collective or return to the host.
template <class Operation>
void report_io(LAMMPS* lmp, Operation operation) {
  std::string failure;
  if (lmp->comm->me == 0) {
    try {
      operation();
    } catch (const std::runtime_error& e) {
      failure = e.what();
    }
  }
  int length = static_cast<int>(failure.size());
  if (lmp->comm->nprocs > 1) {
    MPI_Bcast(&length, 1, MPI_INT, 0, lmp->world);
  }
  if (length) {
    failure.resize(length);
    MPI_Bcast(failure.data(), length, MPI_CHAR, 0, lmp->world);
    lmp->error->all(FLERR, failure);
  }
}

// Width of a column of the output file.
constexpr int kColumn = 18;

// A zero denominator invalidates the entire report. All ranks finish their
// reductions before diagnosing it, even if a single atom has zero mean force.
double relative_deviation(double value, double divisor, int& undefined) {
  if (divisor == 0.) {
    undefined = 1;
    return 0.;
  }
  return value / divisor;
}

void protect_input_paths(const std::string& output,
                         const std::vector<std::string>& paths) {
  for (const auto& model : paths) {
    if (fs::exists(model) && fs::equivalent(output, model)) {
      throw std::runtime_error("Model deviation output " + output +
                               " refers to input model " + model);
    }
  }
}
}  // namespace

ModelDeviation::ModelDeviation(LAMMPS* lmp) : Pointers(lmp) {}

std::string ModelDeviation::resolve_input_path(LAMMPS* lmp,
                                               const std::string& path) {
  std::string resolved;
  report_io(lmp, [&] { resolved = fs::absolute(path).string(); });
  return resolved;
}

void ModelDeviation::setup(Options options_,
                           const std::vector<std::string>& models,
                           bool magnetic_,
                           bool append_) {
  options = std::move(options_);
  // The virial reduction sends nine components per model in one message.
  if (models.size() > std::numeric_limits<int>::max() / 9) {
    error->all(FLERR, "Model ensemble exceeds the MPI count range");
  }
  nmodels = options.out_freq > 0 ? static_cast<int>(models.size()) : 1;
  append = append_;
  magnetic = magnetic_;
  rows_.clear();
  virials.assign(9 * static_cast<std::size_t>(nmodels), 0.0);
  if (fp.is_open()) {
    fp.close();
  }
  // All pair styles open their reports at run initialization. Resolve relative
  // names in the directory in which the pair_style command loaded the models.
  report_io(lmp, [&] {
    inputs.clear();
    for (const auto& model : models) {
      inputs.push_back(fs::absolute(model).string());
    }
    if (enabled()) {
      options.out_file = fs::absolute(options.out_file).string();
      if (fs::exists(options.out_file)) {
        protect_input_paths(options.out_file, inputs);
      }
    }
  });
}

// Validate every report against every active model, including pair substyles
// without reports and standalone model computes. No file may be truncated
// until all names have been checked.
void ModelDeviation::check_paths(
    const std::vector<ModelDeviation*>& group) const {
  std::vector<std::string> models;
  for (const auto* member : group) {
    models.insert(models.end(), member->inputs.begin(), member->inputs.end());
  }
  for (int i = 0; auto* compute = modify->get_compute_by_index(i); ++i) {
    if (const auto* tensor =
            dynamic_cast<const ComputeDeeptensorAtom*>(compute)) {
      models.push_back(tensor->model_path());
    }
  }
  std::vector<fs::path> outputs;
  for (const auto* report : group) {
    if (!report->enabled()) {
      continue;
    }
    const auto& output = report->options.out_file;
    const bool exists = fs::exists(output);
    if (exists) {
      protect_input_paths(output, models);
    }
    const auto target = exists ? fs::path(output) : creation_path(output);
    for (const auto& other : outputs) {
      if (target == other ||
          (exists && fs::exists(other) && fs::equivalent(target, other))) {
        throw std::runtime_error("Multiple model deviation reports refer to " +
                                 output + ". Specify distinct out_file paths.");
      }
    }
    outputs.push_back(target);
  }
}

void ModelDeviation::open_reports(const std::vector<ModelDeviation*>& group) {
  report_io(lmp, [&] {
    if (fp.is_open()) {
      return;
    }
    check_paths(group);
    for (auto* report : group) {
      if (report->enabled() && !report->fp.is_open()) {
        report->open_file();
      }
    }
  });
}

void ModelDeviation::open_file() {
  if (lmp->citeme) {
    cite_deepmd(lmp->citeme, "Zhang_PhysRevMater_2019_v3_p23804");
    if (options.atomic || options.relative || options.relative_v) {
      cite_deepmd(lmp->citeme, "Zeng_EnergyFuels_2021_v35_p762");
    }
  }
  fp.open(options.out_file, append ? std::ios::app : std::ios::trunc);
  if (!fp) {
    throw std::runtime_error("Cannot open model deviation file " +
                             options.out_file);
  }
  fp << std::scientific;
  if (append) {
    return;
  }
  // A spin model reports the deviation of the force on the atom ("fr") and
  // of the magnetic force ("fm").
  std::vector<std::string> quantities = {"v", magnetic ? "fr" : "f"};
  if (magnetic) {
    quantities.push_back("fm");
  }
  fp << "#" << std::setw(12 - 1) << "step";
  for (const std::string& quantity : quantities) {
    for (const char* statistic : {"max", "min", "avg"}) {
      fp << std::setw(kColumn + 1)
         << std::string(statistic) + "_devi_" + quantity;
    }
  }
  if (options.atomic) {
    // The atom count is not known when the header is written.
    fp << std::setw(kColumn + 1) << "atm_devi_f(N)";
  }
  finish_row();
}

void ModelDeviation::finish_row() {
  if (!(fp << std::endl)) {
    throw std::runtime_error("Cannot write model deviation file " +
                             options.out_file);
  }
}

bool ModelDeviation::due() const {
  return enabled() && update->ntimestep % options.out_freq == 0;
}

void ModelDeviation::store(int model,
                           const std::vector<double>& force,
                           const std::vector<double>& virial,
                           const std::vector<double>& force_mag) {
  const std::size_t nall = force.size() / 3;
  if (model == 0) {
    rows_.resize(nall * width());
  }
  for (std::size_t ii = 0; ii < nall; ++ii) {
    double* row = rows_.data() + ii * width() + model * model_width();
    for (int dd = 0; dd < 3; ++dd) {
      row[dd] = force[3 * ii + dd];
      if (magnetic) {
        row[3 + dd] = force_mag[3 * ii + dd];
      }
    }
  }
  store_virial(model, virial);
}

void ModelDeviation::store_virial(int model,
                                  const std::vector<double>& virial) {
  std::copy_n(virial.begin(), 9, virials.begin() + 9 * model);
}

void ModelDeviation::driving_forces(std::vector<double>& force,
                                    std::vector<double>& force_mag) const {
  for (std::size_t i = 0; i < static_cast<std::size_t>(atom->nlocal); ++i) {
    const double* row = rows_.data() + i * width();
    std::copy_n(row, 3, force.data() + 3 * i);
    if (magnetic) {
      std::copy_n(row + 3, 3, force_mag.data() + 3 * i);
    }
  }
}

// The deviation of a three-vector is the RMS distance from its mean over
// models. Relative deviations divide by the norm of that mean plus the level.
std::array<double, 3> ModelDeviation::force_statistics(
    int offset,
    double level,
    int& undefined,
    std::vector<double>* atomic) const {
  // An empty rank contributes no extremum and zero to the sum.
  std::array<double, 3> stats = {0.0, std::numeric_limits<double>::max(), 0.0};
  if (atomic) {
    atomic->resize(atom->nlocal);
  }
  for (std::size_t i = 0; i < static_cast<std::size_t>(atom->nlocal); ++i) {
    const double* row = rows_.data() + i * width() + offset;
    double average[3] = {};
    for (int model = 0; model < nmodels; ++model) {
      for (int d = 0; d < 3; ++d) {
        average[d] += row[model * model_width() + d] / nmodels;
      }
    }
    double variance = 0.0;
    for (int model = 0; model < nmodels; ++model) {
      for (int d = 0; d < 3; ++d) {
        const double diff = row[model * model_width() + d] - average[d];
        variance += diff * diff;
      }
    }
    double deviation = std::sqrt(variance / nmodels);
    if (options.relative) {
      const double norm = std::hypot(average[0], average[1], average[2]);
      deviation = relative_deviation(deviation, norm + level, undefined);
    }
    if (atomic) {
      (*atomic)[i] = deviation;
    }
    stats[0] = std::max(stats[0], deviation);
    stats[1] = std::min(stats[1], deviation);
    stats[2] += deviation;
  }
  return stats;
}

std::array<double, 3> ModelDeviation::virial_statistics(
    const std::vector<double>& values, double level, int& undefined) const {
  std::array<double, 3> stats = {0.0, std::numeric_limits<double>::max(), 0.0};
  for (int i = 0; i < 9; ++i) {
    double average = 0.0;
    for (int model = 0; model < nmodels; ++model) {
      average += values[9 * model + i] / nmodels;
    }
    double variance = 0.0;
    for (int model = 0; model < nmodels; ++model) {
      const double diff = values[9 * model + i] - average;
      variance += diff * diff;
    }
    double deviation = std::sqrt(variance / nmodels);
    if (options.relative_v) {
      deviation =
          relative_deviation(deviation, std::abs(average) + level, undefined);
    }
    stats[0] = std::max(stats[0], deviation);
    stats[1] = std::min(stats[1], deviation);
    stats[2] += deviation * deviation;
  }
  stats[2] = std::sqrt(stats[2] / 9);
  return stats;
}

void ModelDeviation::write_atoms(std::vector<double>& local,
                                 double force_unit) {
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
    for (const bigint i : order) {
      fp << " " << std::setw(kColumn) << deviation[i] * force_unit;
    }
  }
}

void ModelDeviation::write(double ener_unit, double force_unit) {
  const bigint natoms = atom->natoms;
  if (!natoms) {
    error->all(FLERR, "Model deviation requires at least one atom");
  }
  if (options.atomic && !atom->tag_enable) {
    error->all(FLERR, "Atomic model deviation requires atom IDs");
  }
  const double force_level = options.relative.value_or(0.) / force_unit;
  int undefined = 0;
  std::vector<double> force_deviation;
  auto force_stats = force_statistics(
      0, force_level, undefined, options.atomic ? &force_deviation : nullptr);
  std::array<double, 3> magnetic_stats{};
  if (magnetic) {
    magnetic_stats = force_statistics(3, force_level, undefined, nullptr);
  }

  // Every rank must detect an invalid report before the optional atom gather.
  // Combine the spatial and magnetic statistics for each reduction.
  const double count = static_cast<double>(natoms);
  for (double& value : virials) {
    value /= count;
  }
  if (comm->nprocs > 1) {
    // max(-x) = -min(x), so both extrema and the zero-denominator
    // flag travel in one reduction. Nonnegative sums retain NaNs.
    double limits[] = {static_cast<double>(undefined), force_stats[0],
                       -force_stats[1], magnetic_stats[0], -magnetic_stats[1]};
    double sums[] = {force_stats[2], magnetic_stats[2]};
    MPI_Allreduce(MPI_IN_PLACE, limits, magnetic ? 5 : 3, MPI_DOUBLE, MPI_MAX,
                  world);
    MPI_Allreduce(MPI_IN_PLACE, sums, magnetic ? 2 : 1, MPI_DOUBLE, MPI_SUM,
                  world);
    MPI_Allreduce(MPI_IN_PLACE, virials.data(),
                  static_cast<int>(virials.size()), MPI_DOUBLE, MPI_SUM, world);
    undefined = limits[0] != 0.;
    force_stats = {limits[1], -limits[2], sums[0]};
    magnetic_stats = {limits[3], -limits[4], sums[1]};
  }
  force_stats[2] /= count;
  magnetic_stats[2] /= count;
  const double level = options.relative_v.value_or(0.) / ener_unit;
  const auto virial_stats = virial_statistics(virials, level, undefined);

  // A NaN may leave both extrema unchanged, but propagates through the
  // nonnegative sum or sum of squares. Validate before emitting any column.
  const auto check = [&](const auto& stats, const char* quantity) {
    if (!std::isfinite(stats[2])) {
      error->all(FLERR, "Non-finite {} deviation at step {}", quantity,
                 update->ntimestep);
    }
  };
  check(force_stats, "force");
  if (magnetic) {
    check(magnetic_stats, "magnetic force");
  }
  check(virial_stats, "virial");
  if (undefined) {
    error->all(FLERR,
               "Zero denominator in relative model deviation. Specify a "
               "positive relative or relative_v level.");
  }
  if (comm->me == 0) {
    fp << std::setw(12) << update->ntimestep;
    const auto write_stats = [&](const auto& stats, double unit) {
      for (const double value : stats) {
        fp << " " << std::setw(kColumn) << value * unit;
      }
    };
    write_stats(virial_stats, ener_unit);
    write_stats(force_stats, force_unit);
    if (magnetic) {
      // The magnetic force is an energy per unit of the moment.
      write_stats(magnetic_stats, ener_unit);
    }
  }
  if (options.atomic) {
    write_atoms(force_deviation, force_unit);
  }
  report_io(lmp, [&] { finish_row(); });
}
