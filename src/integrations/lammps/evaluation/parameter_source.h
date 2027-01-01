// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cstdint>
#include <string>
#include <variant>
#include <vector>

namespace LAMMPS_NS {
class LAMMPS;

// Resolve variables, computes and fixes at evaluation time. A frame reference
// selects either a scalar or a contiguous slice of a global vector.
struct ParameterReference {
  enum class Kind { Compute, Fix, Variable };
  Kind kind;
  std::string id;
  int column = -1;

  void read_frame(LAMMPS* lmp, double* values, int width) const;
};

// Return the zero-based column or -1 for an invalid one-based index.
int parameter_column(const std::string& token, long long upper);

struct TemperatureSource {
  std::string fix_id;
  double factor;
};

using ParameterSource = std::variant<std::monostate,
                                     std::vector<double>,
                                     ParameterReference,
                                     TemperatureSource>;

struct StepParameters {
  std::vector<double> frame, atomic;
  std::vector<int64_t> charge_spin;
  int first_atom_type = 0;  // One-based LAMMPS type shared by ensemble members.
  int atomic_width = 0;
};

}  // namespace LAMMPS_NS
