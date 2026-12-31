// SPDX-License-Identifier: LGPL-3.0-or-later
#include "model_deviation.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <numeric>
#include <utility>

#include "atom.h"
#ifdef LMP_KOKKOS
#include "atom_kokkos.h"
#include "atom_masks.h"
#endif
#include "comm.h"
#include "error.h"
#include "model_common.h"
#include "update.h"
#include "utils.h"

using namespace LAMMPS_NS;

namespace {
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

// Maximum, minimum and average over all atoms of a per-atom deviation, on
// rank 0. A rank without atoms contributes no extremum.
void reduce_deviation(const std::vector<double>& deviation,
                      const bigint natoms,
                      MPI_Comm world,
                      double reduced[3]) {
  double max = 0.0;
  double min = std::numeric_limits<double>::max();
  double sum = 0.0;
  for (const double value : deviation) {
    max = std::max(max, value);
    min = std::min(min, value);
    sum += value;
  }
  MPI_Reduce(&max, &reduced[0], 1, MPI_DOUBLE, MPI_MAX, 0, world);
  MPI_Reduce(&min, &reduced[1], 1, MPI_DOUBLE, MPI_MIN, 0, world);
  MPI_Reduce(&sum, &reduced[2], 1, MPI_DOUBLE, MPI_SUM, 0, world);
  reduced[2] /= static_cast<double>(natoms);
}
}  // namespace

ModelDeviation::ModelDeviation(LAMMPS* lmp) : Pointers(lmp) {}

void ModelDeviation::setup(Options options_,
                           const std::vector<std::string>& models,
                           bool magnetic_,
                           bool append) {
  options = std::move(options_);
  // The virial reduction sends nine components per model in one message.
  if (models.size() > std::numeric_limits<int>::max() / 9) {
    error->all(FLERR, "Model ensemble exceeds the MPI count range");
  }
  nmodels = static_cast<int>(models.size());
  magnetic = magnetic_;
  rows_.clear();
  virials.assign(9 * static_cast<std::size_t>(nmodels), 0.0);
  if (fp.is_open()) {
    fp.close();
  }
  if (comm->me != 0 || nmodels < 2 || options.out_freq == 0) {
    return;
  }
  // Both truncation and restart append must preserve every input archive,
  // including hard links and symbolic links to the same file.
  try {
    if (std::filesystem::exists(options.out_file)) {
      for (const auto& model : models) {
        if (std::filesystem::equivalent(options.out_file, model)) {
          error->one(FLERR, "Model deviation output " + options.out_file +
                                " refers to input model " + model);
        }
      }
    }
  } catch (const std::filesystem::filesystem_error& e) {
    error->one(FLERR,
               std::string("Cannot check model deviation output: ") + e.what());
  }
  if (lmp->citeme) {
    cite_deepmd(lmp->citeme, "Zhang_PhysRevMater_2019_v3_p23804");
    if (options.atomic || options.relative || options.relative_v) {
      cite_deepmd(lmp->citeme, "Zeng_EnergyFuels_2021_v35_p762");
    }
  }
  fp.open(options.out_file, append ? std::ios::app : std::ios::trunc);
  if (!fp) {
    error->one(FLERR, "Cannot open model deviation file " + options.out_file);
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
    error->one(FLERR, "Cannot write model deviation file " + options.out_file);
  }
}

bool ModelDeviation::due() const {
  return nmodels > 1 && options.out_freq > 0 &&
         update->ntimestep % options.out_freq == 0;
}

void ModelDeviation::store(int model,
                           const std::vector<double>& force,
                           const std::vector<double>& virial,
                           const std::vector<double>& force_mag) {
  const std::size_t nall = force.size() / 3;
  if (model == 0) {
    rows_.assign(nall * width(), 0.0);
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
std::vector<double> ModelDeviation::atom_deviation(int offset,
                                                   double level,
                                                   int& undefined) const {
  std::vector<double> deviation(atom->nlocal);
  for (std::size_t i = 0; i < deviation.size(); ++i) {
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
    deviation[i] = std::sqrt(variance / nmodels);
    if (options.relative) {
      const double norm = std::hypot(average[0], average[1], average[2]);
      deviation[i] = relative_deviation(deviation[i], norm + level, undefined);
    }
  }
  return deviation;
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
  auto force_deviation = atom_deviation(0, force_level, undefined);
  double force_stats[3] = {};
  reduce_deviation(force_deviation, natoms, world, force_stats);
  double magnetic_stats[3] = {};
  if (magnetic) {
    reduce_deviation(atom_deviation(3, force_level, undefined), natoms, world,
                     magnetic_stats);
  }

  // Each rank contributes its share of the per-atom virial of every model.
  std::vector<double> send(virials.size()), recv(virials.size());
  for (std::size_t i = 0; i < virials.size(); ++i) {
    send[i] = virials[i] / static_cast<double>(natoms);
  }
  MPI_Reduce(send.data(), recv.data(), static_cast<int>(send.size()),
             MPI_DOUBLE, MPI_SUM, 0, world);
  const double level = options.relative_v.value_or(0.) / ener_unit;
  std::array<double, 3> virial_stats;
  if (comm->me == 0) {
    virial_stats = virial_statistics(recv, level, undefined);
  }
  if ((options.relative && force_level == 0.) ||
      (options.relative_v && level == 0.)) {
    MPI_Allreduce(MPI_IN_PLACE, &undefined, 1, MPI_INT, MPI_MAX, world);
    if (undefined) {
      error->all(FLERR,
                 "Zero denominator in relative model deviation. Specify a "
                 "positive relative or relative_v level.");
    }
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
  if (comm->me == 0) {
    finish_row();
  }
}
