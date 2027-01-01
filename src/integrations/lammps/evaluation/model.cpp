// SPDX-License-Identifier: LGPL-3.0-or-later
#include "model.h"

#include <algorithm>
#include <charconv>

#include "citeme.h"
#include "deepmd_citations.h"

using namespace LAMMPS_NS;

// Unknown keys from a newer archive do not affect model compatibility.
void LAMMPS_NS::cite_deepmd(CiteMe* citeme, const std::string& key) {
  for (const auto& entry : citations) {
    if (key == entry.key) {
      citeme->add(entry.text);
      return;
    }
  }
}

namespace LAMMPS_NS {
int parameter_width(const DP_EntryInfo& entry, std::string_view name) {
  const auto* spec = quantity(entry.inputs, entry.input_count, name);
  if (!spec) {
    return 0;
  }
  const std::string_view width = spec->axes[spec->rank - 1];
  int result = 0;
  const auto parsed =
      std::from_chars(width.data(), width.data() + width.size(), result);
  if (parsed.ec != std::errc{} || parsed.ptr != width.data() + width.size() ||
      result <= 0) {
    throw deepmd::Error(DP_INVALID_PROGRAM,
                        "Expected a fixed positive parameter width.");
  }
  return result;
}

namespace {
std::string_view unit_of(const DP_Quantity& spec) {
  return spec.unit ? spec.unit : "";
}

bool compatible_output(const DP_Quantity& spec) {
  using Names = std::initializer_list<std::string_view>;
  const auto axes = [&](Names expected) {
    return spec.rank == expected.size() &&
           std::equal(expected.begin(), expected.end(), spec.axes);
  };
  const std::string_view name = spec.name;
  const auto unit = unit_of(spec);
  if (spec.dtype != DP_FLOAT64 && spec.dtype != DP_FLOAT32) {
    return false;
  }
  if (name == "energy") {
    return unit == "eV" && axes({});
  }
  if (name == "force") {
    return unit == "eV/Å" && axes({"atom", "xyz"});
  }
  if (name == "force_mag") {
    return unit == "eV/μB" && axes({"atom", "xyz"});
  }
  if (name == "virial") {
    return unit == "eV" && axes({"xyz", "xyz"});
  }
  if (name == "atom_energy") {
    return unit == "eV" && axes({"atom"});
  }
  if (name == "atom_virial") {
    return unit == "eV" && axes({"atom", "xyz", "xyz"});
  }
  if (name == "dipole") {
    return axes({"atom", "xyz"});
  }
  if (name == "polar") {
    return axes({"atom", "xyz", "xyz"});
  }
  return false;
}

}  // namespace

bool compatible_conditions(const DP_EntryInfo& left,
                           const DP_EntryInfo& right) {
  for (std::string_view name : {"fparam", "aparam", "charge_spin"}) {
    const auto* a = quantity(left.inputs, left.input_count, name);
    const auto* b = quantity(right.inputs, right.input_count, name);
    if (bool(a) != bool(b) ||
        (a && (unit_of(*a) != unit_of(*b) ||
               parameter_width(left, name) != parameter_width(right, name)))) {
      return false;
    }
  }
  return true;
}

bool same_default(const DP_EntryInfo& a,
                  const DP_EntryInfo& b,
                  std::string_view name) {
  const auto* left = quantity(a.inputs, a.input_count, name);
  const auto* right = quantity(b.inputs, b.input_count, name);
  const auto* x =
      left->fixed_values ? left->fixed_values : left->default_values;
  const auto* y =
      right->fixed_values ? right->fixed_values : right->default_values;
  return x && y && std::equal(x, x + parameter_width(a, name), y);
}
}  // namespace LAMMPS_NS

void Model::bind(DP_Device device,
                 int boundary,
                 const OutputRequest& outputs,
                 int64_t slots) {
  const auto& program_info = info();
  const DP_EntryInfo* selected = nullptr;
  for (uint64_t i = 0; i < program_info.entry_count; ++i) {
    const auto& candidate = program_info.entries[i];
    if (candidate.layout != layout || candidate.device_kind != device.kind ||
        candidate.boundary != boundary || candidate.frame_count > 1 ||
        candidate.frame_min > 1 || candidate.slot_min > slots ||
        (candidate.slot_count && candidate.slot_count != slots)) {
      continue;
    }
    if (conditions && !compatible_conditions(*conditions, candidate)) {
      continue;
    }
    if (!conditions &&
        (quantity(candidate.inputs, candidate.input_count, "first_atom_type") ||
         quantity(candidate.inputs, candidate.input_count, "spin") ||
         quantity(candidate.inputs, candidate.input_count, "aparam") ||
         quantity(candidate.inputs, candidate.input_count, "fparam") ||
         quantity(candidate.inputs, candidate.input_count, "charge_spin"))) {
      continue;
    }
    bool matched = true;
    for (size_t k = 0; k < outputs.count; ++k) {
      const auto* spec = quantity(candidate.outputs, candidate.output_count,
                                  outputs.fields[k].name);
      if (!spec || !compatible_output(*spec)) {
        matched = false;
        break;
      }
    }
    if (matched) {
      selected = &candidate;
      break;
    }
  }
  if (!selected) {
    throw deepmd::Error(DP_UNSUPPORTED,
                        "No external-neighbor entry supports the device, "
                        "boundary and requested outputs.");
  }
  if (selected != matched_entry) {
    // A single Kokkos rank packs one physical frame without padding.
    // Match the caller's request first, then reuse the distributed arithmetic
    // only when the program declares an equivalent domain calculation.
    const auto* domain = layout == DP_CANDIDATES && device.kind == DP_CUDA
                             ? program.single_domain(selected->entry_id)
                             : nullptr;
    const auto* bound = domain ? domain : selected;
    auto next = deepmd::Session(program, bound->entry_id, device);
    session.emplace(std::move(next));
    matched_entry = selected;
    entry = bound;
  }
}
