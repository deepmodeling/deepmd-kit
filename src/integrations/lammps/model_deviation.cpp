// SPDX-License-Identifier: LGPL-3.0-or-later
#include "model_deviation.h"

#include <deepmd/c_api.h>
#include <sys/stat.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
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
#include "frame.h"
#include "lammps.h"
#include "modify.h"
#include "universe.h"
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

// A log may be redirected or opened through another hard link. Compare
// the open file identities while the prospective report is still intact.
void protect_streams(const std::string& output, LAMMPS* lmp) {
  struct stat target;
  if (stat(output.c_str(), &target) != 0) {
    throw std::runtime_error("Cannot inspect model deviation output " + output);
  }
  for (FILE* stream : {lmp->logfile, lmp->screen, lmp->universe->ulogfile,
                       lmp->universe->uscreen}) {
    if (!stream) {
      continue;
    }
    struct stat active;
    if (fstat(fileno(stream), &active) != 0) {
      throw std::runtime_error("Cannot inspect active LAMMPS output streams.");
    }
    if (active.st_dev == target.st_dev && active.st_ino == target.st_ino) {
      throw std::runtime_error("Model deviation output " + output +
                               " refers to an active LAMMPS output stream.");
    }
  }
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

void ModelDeviation::select_types(const std::vector<int>& mapping) {
  force_types.resize(mapping.size());
  for (std::size_t i = 0; i < mapping.size(); ++i) {
    force_types[i] = mapping[i] >= 0;
  }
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
      protect_streams(output, lmp);
      if (report->append && fs::file_size(output)) {
        std::ifstream file(output);
        std::string line;
        if (!std::getline(file, line) || line != report->header()) {
          throw std::runtime_error("Incompatible model deviation header in " +
                                   output);
        }
        file.seekg(-1, std::ios::end);
        if (file.get() != '\n') {
          throw std::runtime_error("Incomplete model deviation row in " +
                                   output);
        }
      }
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
    check_paths(group);
    for (auto* report : group) {
      if (report->enabled() && !report->fp.is_open()) {
        report->open_file();
      }
    }
  });
}

std::string ModelDeviation::header() const {
  std::ostringstream line;
  line << "# step " << (options.relative_v ? "relative_devi_v" : "devi_v");
  const auto add_field = [&](const char* name, bool relative) {
    for (const char* statistic : {"max", "min", "avg"}) {
      line << " " << statistic << (relative ? "_relative_devi_" : "_devi_")
           << name;
    }
  };
  add_field(magnetic ? "fr" : "f", options.relative.has_value());
  if (magnetic) {
    add_field("fm", options.relative_mag.has_value());
  }
  if (options.atomic) {
    line << " atm_devi_f(N)";
  }
  line << " | units=" << update->unit_style << " members=" << nmodels
       << " virial=frobenius/atom" << std::setprecision(17);
  if (options.relative_v) {
    line << " relative_v=" << *options.relative_v;
  }
  if (options.relative) {
    line << " relative=" << *options.relative;
  }
  if (options.relative_mag) {
    line << " relative_mag=" << *options.relative_mag;
  }
  return line.str();
}

void ModelDeviation::open_file() {
  if (lmp->citeme) {
    cite_deepmd(lmp->citeme, "Zhang_PhysRevMater_2019_v3_p23804");
    if (options.atomic || options.relative || options.relative_v ||
        options.relative_mag) {
      cite_deepmd(lmp->citeme, "Zeng_EnergyFuels_2021_v35_p762");
    }
  }
  fp.open(options.out_file, append ? std::ios::app : std::ios::trunc);
  if (!fp) {
    throw std::runtime_error("Cannot open model deviation file " +
                             options.out_file);
  }
  fp << std::scientific;
  if (!append || !fs::file_size(options.out_file)) {
    fp << header();
    finish_row();
  }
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
      if (magnetic) {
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

struct ModelDeviation::ForceStatistics {
  double maximum = 0.;
  double minimum = std::numeric_limits<double>::infinity();
  double sum = 0.;
  bigint count = 0;

  void write(std::ofstream& file, double unit) const {
    const double mean = count ? sum / count : missing;
    for (double value : {maximum, minimum, mean}) {
      file << " " << std::setw(kColumn) << (count ? value * unit : missing);
    }
  }
};

// Each member borrows three adjacent components of a fully returned row.
// Magnetic and spatial forces have independent units and valid sites.
ModelDeviation::ForceStatistics ModelDeviation::force_statistics(
    bool moment,
    std::optional<double> level,
    std::vector<double>& values,
    char (&diagnostic)[256]) const {
  const int64_t nlocal = atom->nlocal;
  const int64_t shape[] = {nlocal, 3};
  const int64_t strides[] = {width(), 1};
  std::vector<DP_View> members(nmodels);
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
  for (int m = 0; m < nmodels; ++m) {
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
  std::vector<DP_View> members(nmodels);
  char diagnostic[256]{};
  const int64_t tensor[] = {1, 3, 3};
  const DP_View counts{&atoms,
                       {cpu, DP_INT64, 1, tensor, nullptr, sizeof atoms}};
  for (int m = 0; m < nmodels; ++m) {
    members[m] = {virials.data() + 9 * m,
                  {cpu, DP_FLOAT64, 3, tensor, nullptr, 9 * sizeof(double)}};
  }
  const auto level = model_level(options.relative_v, energy_unit);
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
    throw std::runtime_error(diagnostic);
  }
  return present ? virial * (level ? 1. : energy_unit) : missing;
}

void ModelDeviation::write(double ener_unit, double force_unit) {
  if (options.atomic && !atom->tag_enable) {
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
  if (magnetic) {
    spin = force_statistics(true, model_level(options.relative_mag, ener_unit),
                            values, diagnostic);
  }
  if (!diagnostic[0]) {
    force = force_statistics(false, model_level(options.relative, force_unit),
                             values, diagnostic);
  }

  // All ranks, including empty ones, reach the same collectives before
  // rejecting a failed member or gathering individual deviations.
  if (comm->nprocs > 1) {
    double limits[] = {diagnostic[0] ? static_cast<double>(comm->me) : -1.,
                       force.maximum, -force.minimum, spin.maximum,
                       -spin.minimum};
    MPI_Allreduce(MPI_IN_PLACE, limits, magnetic ? 5 : 3, MPI_DOUBLE, MPI_MAX,
                  world);
    if (limits[0] >= 0) {
      MPI_Bcast(diagnostic, sizeof diagnostic, MPI_CHAR,
                static_cast<int>(limits[0]), world);
    }
    double sums[] = {force.sum, spin.sum};
    bigint counts[] = {force.count, spin.count};
    MPI_Allreduce(MPI_IN_PLACE, sums, magnetic ? 2 : 1, MPI_DOUBLE, MPI_SUM,
                  world);
    MPI_Allreduce(MPI_IN_PLACE, counts, magnetic ? 2 : 1, MPI_LMP_BIGINT,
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
  if (options.atomic) {
    gather_atoms(values);
  }
  // Only the writer compares the complete per-model frame tensors.
  const double force_scale = options.relative ? 1. : force_unit;
  report_io(lmp, [&] {
    const double virial = virial_deviation(force.count, ener_unit);
    if (!std::isfinite(force.sum) || !std::isfinite(spin.sum)) {
      throw std::runtime_error("Non-finite force deviation sum");
    }
    fp << std::setw(12) << update->ntimestep << " " << std::setw(kColumn)
       << virial;
    force.write(fp, force_scale);
    if (magnetic) {
      spin.write(fp, options.relative_mag ? 1. : ener_unit);
    }
    if (options.atomic) {
      for (double value : values) {
        fp << " " << std::setw(kColumn) << value * force_scale;
      }
    }
    finish_row();
  });
}
