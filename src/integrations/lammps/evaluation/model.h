// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <array>
#include <cstdint>
#include <deepmd/deepmd.hpp>
#include <optional>
#include <string_view>
#include <vector>

#include "pointers.h"

namespace LAMMPS_NS {

void cite_deepmd(CiteMe*, const std::string& key);
int parameter_width(const DP_EntryInfo& entry, std::string_view name);
bool compatible_conditions(const DP_EntryInfo& left, const DP_EntryInfo& right);
bool same_default(const DP_EntryInfo& a,
                  const DP_EntryInfo& b,
                  std::string_view name);

inline const DP_Quantity* quantity(const DP_Quantity* definitions,
                                   uint64_t count,
                                   std::string_view name) {
  for (uint64_t i = 0; i < count; ++i) {
    if (name == definitions[i].name) {
      return definitions + i;
    }
  }
  return nullptr;
}

struct OutputRequest {
  std::array<DP_OutputRequest, 6> fields{};
  size_t count = 0;

  void add(const char* name) { fields[count++] = {name, nullptr, nullptr}; }

  bool has(std::string_view name) const {
    for (size_t i = 0; i < count; ++i) {
      if (name == fields[i].name) {
        return true;
      }
    }
    return false;
  }
};

struct Model {
  explicit Model(const std::string& path) : program(path) {}
  deepmd::Program program;
  std::vector<int> types;
  const DP_EntryInfo* entry = nullptr;
  const DP_EntryInfo* conditions = nullptr;
  std::optional<deepmd::Session> session;
  double radius = 0.;
  int layout = DP_CANDIDATES;

  const DP_ProgramInfo& info() const { return program.describe(); }
  const DP_Quantity* input(std::string_view name) const {
    return quantity(entry->inputs, entry->input_count, name);
  }
  bool needs_first_atom() const {
    return quantity(conditions->inputs, conditions->input_count,
                    "first_atom_type");
  }
  void bind(DP_Device device,
            int boundary,
            const OutputRequest& outputs,
            int64_t slots);
};

}  // namespace LAMMPS_NS
