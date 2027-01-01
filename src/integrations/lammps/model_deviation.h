// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cstdint>
#include <fstream>
#include <optional>
#include <string>
#include <vector>

#include "pointers.h"

namespace LAMMPS_NS {

// The first model drives the dynamics. The remaining models run only on
// reporting steps, every out_freq timesteps. A zero frequency disables output.
class ModelDeviation : protected Pointers {
 public:
  explicit ModelDeviation(LAMMPS* lmp);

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
  void select_types(const std::vector<int>& mapping);
  bool enabled() const { return nmodels > 1; }
  void open_reports(const std::vector<ModelDeviation*>& group);
  static std::string resolve_input_path(LAMMPS* lmp, const std::string& path);
  bool due() const;
  int width() const { return nmodels * model_width(); }

  // Forces have shape (nlocal, 3) after owner reduction. Store the
  // nine-component virial share and compare magnetic validity by host row.
  void store(int model,
             const std::vector<double>& force,
             const std::vector<double>& virial,
             const std::vector<double>& force_mag,
             const std::vector<uint8_t>& magnetic_valid);
  std::size_t memory_usage() const {
    return (rows_.capacity() + virials.capacity()) * sizeof(double) +
           force_types.capacity() + magnetic_rows.capacity();
  }

  // Reduce owner forces, optional magnetic forces, then per-model virials.
  // Rank zero writes one tensor deviation, max/min/mean per force field
  // and optional spatial force deviations in increasing atom ID order.
  void write(double ener_unit, double force_unit);

 private:
  struct ForceStatistics;
  ForceStatistics force_statistics(bool moment,
                                   std::optional<double> level,
                                   std::vector<double>& values,
                                   char (&diagnostic)[256]) const;
  double virial_deviation(int64_t atoms, double energy_unit) const;
  int model_width() const { return magnetic ? 6 : 3; }
  std::string header() const;
  void gather_atoms(std::vector<double>& local);
  void check_paths(const std::vector<ModelDeviation*>& group) const;
  void open_file();
  void finish_row();

  Options options;
  std::vector<std::string> inputs;
  bool append = false;
  int nmodels = 1;
  bool magnetic = false;
  std::vector<uint8_t> force_types, magnetic_rows;
  std::vector<double> rows_;
  std::vector<double> virials;
  std::ofstream fp;
};

}  // namespace LAMMPS_NS
