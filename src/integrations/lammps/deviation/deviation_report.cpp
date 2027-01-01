// SPDX-License-Identifier: LGPL-3.0-or-later
#include "deviation_report.h"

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
#include "lammps.h"
#include "model.h"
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

constexpr double missing = std::numeric_limits<double>::quiet_NaN();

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

std::string DeviationReport::resolve_input_path(LAMMPS* lmp,
                                                const std::string& path) {
  std::string resolved;
  report_io(lmp, [&] { resolved = fs::absolute(path).string(); });
  return resolved;
}

void DeviationReport::setup(Options options_,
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
void DeviationReport::check_paths(
    const std::vector<DeviationReport*>& group) const {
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

void DeviationReport::open_reports(const std::vector<DeviationReport*>& group) {
  report_io(lmp, [&] {
    check_paths(group);
    for (auto* report : group) {
      if (report->enabled() && !report->fp.is_open()) {
        report->open_file();
      }
    }
  });
}

std::string DeviationReport::header() const {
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

void DeviationReport::open_file() {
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

void DeviationReport::finish_row() {
  if (!(fp << std::endl)) {
    throw std::runtime_error("Cannot write model deviation file " +
                             options.out_file);
  }
}

void DeviationReport::write(double virial,
                            const ForceStatistics& force,
                            const ForceStatistics& spin,
                            const std::vector<double>& values,
                            double force_unit,
                            double energy_unit) {
  const double force_scale = options.relative ? 1. : force_unit;
  report_io(lmp, [&] {
    const auto write_stats = [&](const ForceStatistics& stats, double unit) {
      const double mean = stats.count ? stats.sum / stats.count : missing;
      for (double value : {stats.maximum, stats.minimum, mean}) {
        fp << " " << std::setw(kColumn)
           << (stats.count ? value * unit : missing);
      }
    };
    if (!std::isfinite(force.sum) || !std::isfinite(spin.sum)) {
      throw std::runtime_error("Non-finite force deviation sum");
    }
    fp << std::setw(12) << update->ntimestep << " " << std::setw(kColumn)
       << virial;
    write_stats(force, force_scale);
    if (magnetic) {
      write_stats(spin, options.relative_mag ? 1. : energy_unit);
    }
    if (options.atomic) {
      for (double value : values) {
        fp << " " << std::setw(kColumn) << value * force_scale;
      }
    }
    finish_row();
  });
}
