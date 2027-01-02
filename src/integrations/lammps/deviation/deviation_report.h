// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cstdint>
#include <fstream>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "pointers.h"

namespace LAMMPS_NS {

struct ForceStatistics {
  double maximum = 0.;
  double minimum = std::numeric_limits<double>::infinity();
  double sum = 0.;
  bigint count = 0;
};

class DeviationReport : protected Pointers {
 public:
  explicit DeviationReport(LAMMPS* lmp) : Pointers(lmp) {}

  struct Options {
    int out_freq = 100;
    std::string out_file = "model_devi.out";
    bool atomic = false;
    // Relative deviation levels use LAMMPS units.
    std::optional<double> relative, relative_v, relative_mag;
  };

  void setup(Options options,
             const std::vector<std::string>& models,
             bool magnetic,
             bool append);
  bool enabled() const { return nmodels > 1; }
  void open_reports(const std::vector<DeviationReport*>& group);
  static std::string resolve_input_path(LAMMPS* lmp, const std::string& path);
  void write(double virial,
             const ForceStatistics& force,
             const ForceStatistics& spin,
             const std::vector<double>& values,
             double force_unit,
             double energy_unit);

  Options options;
  int nmodels = 1;
  bool magnetic = false;

 private:
  std::string header() const;
  void check_paths(const std::vector<DeviationReport*>& group) const;
  void open_file();
  void finish_row();

  std::vector<std::string> inputs;
  bool append = false;
  std::ofstream fp;
};

}  // namespace LAMMPS_NS
