// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <array>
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
    std::optional<double> relative, relative_v;
  };

  void setup(Options options,
             const std::vector<std::string>& models,
             bool magnetic,
             bool append);
  bool enabled() const { return nmodels > 1; }
  void open_reports(const std::vector<ModelDeviation*>& group);
  static std::string resolve_input_path(LAMMPS* lmp, const std::string& path);
  bool due() const;
  int width() const { return nmodels * model_width(); }

  // Store model-unit forces of shape (nall, 3), optional magnetic forces of
  // the same shape and this rank's virial of shape (9). Each local or ghost
  // row holds all models in order for reverse communication.
  void store(int model,
             const std::vector<double>& force,
             const std::vector<double>& virial,
             const std::vector<double>& force_mag = {});
  // Device evaluations assemble force rows during the reverse exchange.
  // The rank-local virial requires no atom mapping.
  void store_virial(int model, const std::vector<double>& virial);
  std::size_t memory_usage() const {
    return (rows_.capacity() + virials.capacity()) * sizeof(double);
  }
  std::vector<double>& rows() { return rows_; }

  // Copy the first model's owner rows after reverse communication.
  void driving_forces(std::vector<double>& force,
                      std::vector<double>& force_mag) const;

  // Reduce owner forces, optional magnetic forces, then per-model virials.
  // Gather tags and atomic deviations last if requested. Rank zero writes
  // max/min/RMS across nine virial components, max/min/mean across atoms for
  // each force field and optional force deviations in atom ID order.
  void write(double ener_unit, double force_unit);

 private:
  int model_width() const { return magnetic ? 6 : 3; }
  std::array<double, 3> force_statistics(int offset,
                                         double level,
                                         int& undefined,
                                         std::vector<double>* atomic) const;
  std::array<double, 3> virial_statistics(const std::vector<double>& values,
                                          double level,
                                          int& undefined) const;
  void write_atoms(std::vector<double>& local, double force_unit);
  void check_paths(const std::vector<ModelDeviation*>& group) const;
  void open_file();
  void finish_row();

  Options options;
  std::vector<std::string> inputs;
  bool append = false;
  int nmodels = 1;
  bool magnetic = false;
  std::vector<double> rows_;
  std::vector<double> virials;
  std::ofstream fp;
};

}  // namespace LAMMPS_NS
