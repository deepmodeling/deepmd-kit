// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <c10/core/ScalarType.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <json.hpp>
#include <limits>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "canonical_graph.h"
#include "errors.h"

namespace deepmd::runtime {

using JsonValue = nlohmann::json;

constexpr char kCanonicalLowerKind[] = "dpa_canonical";

// The compiled target determines device placement even when the host has
// other devices available. The SDK does not infer it from the input layout.
inline bool read_cuda_target(const JsonValue& metadata) {
  const auto layout = metadata.find("program_layout");
  if (layout != metadata.end() && layout->is_object()) {
    const auto device = layout->find("device");
    if (device != layout->end() && (*device == "cpu" || *device == "cuda")) {
      return *device == "cuda";
    }
  }
  throw deepmd_exception(
      "Expected program_layout.device 'cpu' or 'cuda' in .pt2 metadata. "
      "Regenerate the package with dp freeze.");
}

inline bool read_flag(const JsonValue& metadata, const char* key) {
  const auto value = metadata.find(key);
  if (value == metadata.end() || !value->is_boolean()) {
    throw deepmd_exception(std::string("Expected a boolean '") + key +
                           "' in .pt2 metadata.");
  }
  return value->get<bool>();
}

inline int read_width(const JsonValue& metadata, const char* key) {
  const auto value = metadata.find(key);
  if (value == metadata.end() || !value->is_number_integer() || *value < 0 ||
      *value > std::numeric_limits<int>::max()) {
    throw deepmd_exception(std::string("Expected a nonnegative integer '") +
                           key + "' in .pt2 metadata.");
  }
  return value->get<int>();
}

inline bool read_canonical_layout(const JsonValue& metadata) {
  const auto kind = metadata.find("lower_input_kind");
  if (kind == metadata.end() ||
      (*kind != "graph" && *kind != kCanonicalLowerKind)) {
    throw deepmd_exception(
        "Expected lower_input_kind 'graph' or 'dpa_canonical' in .pt2 "
        "metadata, got " +
        (kind == metadata.end() ? std::string("no value") : kind->dump()) +
        ".");
  }
  return *kind == kCanonicalLowerKind;
}

inline bool read_fp32(const JsonValue& metadata, const char* key) {
  const auto dtype = metadata.find(key);
  if (dtype == metadata.end() || (*dtype != "float32" && *dtype != "float64")) {
    throw deepmd_exception(
        std::string("Expected 'float32' or 'float64' for '") + key +
        "' in .pt2 metadata.");
  }
  return *dtype == "float32";
}

inline double read_cutoff(const JsonValue& metadata) {
  const auto cutoff = metadata.find("rcut");
  if (cutoff == metadata.end() || !cutoff->is_number() || *cutoff < 0) {
    throw deepmd_exception("Expected a nonnegative 'rcut' in .pt2 metadata.");
  }
  return cutoff->get<double>();
}

inline std::string read_type_map(const JsonValue& metadata, int ntypes) {
  const auto names = metadata.find("type_map");
  if (names == metadata.end() || !names->is_array() ||
      names->size() != static_cast<std::size_t>(ntypes)) {
    throw deepmd_exception("Model type_map length differs from ntypes.");
  }
  std::string result;
  for (const auto& name : *names) {
    if (!result.empty()) {
      result += " ";
    }
    result += name.get_ref<const std::string&>();
  }
  return result;
}

enum class SpinScheme { None, Native, Virtual };

// The input layout does not determine whether a moment displaces a site.
inline SpinScheme read_spin_scheme(const JsonValue& metadata,
                                   int ntypes,
                                   std::vector<double>& virtual_scale) {
  const auto scheme = metadata.find("spin_scheme");
  const auto scale = metadata.find("virtual_scale");
  if (!read_flag(metadata, "is_spin")) {
    if (scheme != metadata.end() || scale != metadata.end() ||
        metadata.contains("use_spin") || metadata.contains("ntypes_spin")) {
      throw deepmd_exception(
          "Only spin models can declare magnetic atom types or virtual sites.");
    }
    return SpinScheme::None;
  }
  if (scheme == metadata.end() ||
      (*scheme != "native" && *scheme != "deepspin")) {
    throw deepmd_exception(
        "A spin model must declare spin_scheme 'native' or 'deepspin'.");
  }
  const auto& flags = metadata.at("use_spin");
  if (!flags.is_array() || flags.size() != static_cast<std::size_t>(ntypes) ||
      !std::all_of(flags.begin(), flags.end(),
                   [](const JsonValue& item) { return item.is_boolean(); }) ||
      std::count(flags.begin(), flags.end(), true) !=
          read_width(metadata, "ntypes_spin")) {
    throw deepmd_exception(
        "Spin type flags disagree with ntypes or ntypes_spin.");
  }
  if (*scheme == "native") {
    if (scale != metadata.end()) {
      throw deepmd_exception("Native spin has no virtual_scale.");
    }
    return SpinScheme::Native;
  }
  if (scale == metadata.end() || !scale->is_array() ||
      scale->size() != static_cast<std::size_t>(ntypes) ||
      !std::all_of(scale->begin(), scale->end(),
                   [](const JsonValue& value) { return value.is_number(); })) {
    throw deepmd_exception(
        "DeepSpin requires one numeric virtual_scale per real atom type.");
  }
  virtual_scale = scale->get<std::vector<double>>();
  for (int i = 0; i < ntypes; ++i) {
    if (!std::isfinite(virtual_scale[i]) ||
        (!flags[i].get<bool>() && virtual_scale[i] != 0)) {
      throw deepmd_exception("Invalid virtual_scale for spin type " +
                             std::to_string(i) + ".");
    }
  }
  return SpinScheme::Virtual;
}

// Subdivision is optional. An invalid workspace estimate cannot size a safe
// partition, so only a complete, representable profile enables it.
inline DP_CanonicalSlab read_canonical_slab(const JsonValue& metadata) {
  const auto slab = metadata.find("canonical_slab");
  if (slab == metadata.end() || !slab->is_object()) {
    return {};
  }
  const auto extent = [&](const char* key) -> std::int64_t {
    const auto value = slab->find(key);
    if (value == slab->end() || !value->is_number_unsigned() ||
        value->get<std::uint64_t>() >
            std::numeric_limits<std::int64_t>::max()) {
      return -1;
    }
    return value->get<std::int64_t>();
  };
  const auto hops = extent("hops");
  const auto nodes = extent("node_bytes");
  const auto fixed = extent("fixed_bytes");
  if (hops <= 0 || hops > std::numeric_limits<int>::max() || nodes <= 0 ||
      fixed < 0) {
    return {};
  }
  return {static_cast<int>(hops), nodes, fixed};
}

// The ordered output names belong to the primary program. Communication
// and memory-saving variants have the same physical results.
inline std::vector<std::string> read_output_keys(const JsonValue& metadata) {
  auto keys = metadata.at("output_keys").get<std::vector<std::string>>();
  if (keys.empty()) {
    throw deepmd_exception("Expected nonempty .pt2 output_keys.");
  }
  std::unordered_set<std::string> names;
  for (const auto& key : keys) {
    if (key.empty() || !names.insert(key).second) {
      throw deepmd_exception(
          "Expected nonempty, unique names in .pt2 output_keys.");
    }
  }
  return keys;
}

// Optional fields use the end position as a sentinel. Each requested
// field must have exactly one source in the program's positional results.
inline std::size_t output_slot(const std::vector<std::string>& keys,
                               const std::string& name,
                               bool required = true) {
  const auto found = std::find(keys.begin(), keys.end(), name);
  if ((found != keys.end()) != required) {
    throw deepmd_exception("Expected " + std::string(required ? "one" : "no") +
                           " output named '" + name + "' in output_keys.");
  }
  return static_cast<std::size_t>(found - keys.begin());
}

// The two table indices follow dpmodel.charge_state.CHARGE_STATE_TABLE_RANGES.
// A wider interval in the archive would permit an unchecked out-of-bounds
// gather. Fixed tables have neither a condition input nor a rebuild program.
inline constexpr std::array<std::pair<int, int>, 2> kChargeSpinTableRanges{
    {{-100, 100}, {0, 100}}};

inline int read_charge_spin_width(const JsonValue& metadata, int input_width) {
  const bool folded = metadata.contains("charge_state_constants");
  if (!input_width && !folded) {
    return 0;
  }
  constexpr int width = kChargeSpinTableRanges.size();
  const auto ranges = metadata.find("chg_spin_table_ranges");
  if ((input_width && input_width != width) || ranges == metadata.end() ||
      !ranges->is_array() || ranges->size() != width) {
    throw deepmd_exception(
        "A variable charge state requires two chg_spin_table_ranges.");
  }
  for (int i = 0; i < width; ++i) {
    const auto& bounds = (*ranges)[i];
    const auto [low, high] = kChargeSpinTableRanges[i];
    if (!bounds.is_array() || bounds.size() != 2 ||
        !bounds[0].is_number_integer() || !bounds[1].is_number_integer() ||
        bounds[0].get<double>() != low || bounds[1].get<double>() != high) {
      throw deepmd_exception("Expected chg_spin_table_ranges[" +
                             std::to_string(i) + "] = [" + std::to_string(low) +
                             ", " + std::to_string(high) + "].");
    }
  }
  return width;
}

inline std::vector<std::pair<int, int>> read_pair_exclusions(
    const JsonValue& metadata, int ntypes) {
  const auto pairs = metadata.find("pair_exclude_types");
  if (pairs == metadata.end()) {
    return {};
  }
  if (!pairs->is_array()) {
    throw deepmd_exception("Expected an array of pair_exclude_types.");
  }
  const auto valid = [ntypes](const JsonValue& type) {
    return type.is_number_integer() && type >= 0 && type < ntypes;
  };
  for (const auto& pair : *pairs) {
    if (!pair.is_array() || pair.size() != 2 || !valid(pair[0]) ||
        !valid(pair[1])) {
      throw deepmd_exception(
          "Each pair_exclude_types entry requires two integer types in [0, " +
          std::to_string(ntypes) + ").");
    }
  }
  return pairs->get<std::vector<std::pair<int, int>>>();
}

// The primary program declares its positional inputs independently of the
// descriptor's message passing and any separate communication program.
struct ProgramMetadata {
  explicit ProgramMetadata(const JsonValue& metadata)
      : cuda(read_cuda_target(metadata)),
        canonical(read_canonical_layout(metadata)),
        ntypes(read_width(metadata, "ntypes")),
        type_map(read_type_map(metadata, ntypes)),
        rcut(read_cutoff(metadata)),
        spin_scheme(read_spin_scheme(metadata, ntypes, virtual_scale)),
        has_message_passing(read_flag(metadata, "has_message_passing")),
        has_comm_artifact(read_flag(metadata, "has_comm_artifact")),
        do_atomic_virial(read_flag(metadata, "do_atomic_virial")),
        charge_spin_input_width(read_width(metadata, "dim_chg_spin")),
        charge_spin_width(
            read_charge_spin_width(metadata, charge_spin_input_width)),
        main_halo(read_flag(metadata, "graph_main_halo")),
        edge_fp32(read_fp32(metadata, "graph_edge_dtype")),
        bounded(read_flag(metadata, "bounded_neighbors")),
        reads_owner(read_flag(metadata, "graph_reads_owner")) {
    if (metadata.contains("virtual_site_wrap")) {
      if (spin_scheme != SpinScheme::Virtual) {
        throw deepmd_exception("Only DeepSpin can declare virtual_site_wrap.");
      }
      virtual_site_wrap = read_flag(metadata, "virtual_site_wrap");
    }
    if (metadata.contains("graph_reads_n_global") &&
        read_flag(metadata, "graph_reads_n_global")) {
      neutral_requires_count =
          read_flag(metadata, "graph_neutral_requires_n_global");
    }
    if (main_halo && !canonical && spin_scheme != SpinScheme::Native) {
      throw deepmd_exception(
          "Primary halo inputs require a compact graph or native spin.");
    }
    if (has_comm_artifact &&
        (main_halo || canonical || spin_scheme == SpinScheme::Native)) {
      throw deepmd_exception("Conflicting primary and separate halo programs.");
    }
    if (bounded && (canonical || (metadata.contains("full_neighbor_list") &&
                                  read_flag(metadata, "full_neighbor_list")))) {
      throw deepmd_exception("Incompatible bounded graph declaration.");
    }
    if (!bounded && (reads_owner || spin_scheme == SpinScheme::Virtual)) {
      throw deepmd_exception(
          "Owner indices and virtual sites require a bounded neighborhood.");
    }
    long_range = metadata.contains("topologies");
    if (long_range) {
      if (spin_scheme != SpinScheme::None) {
        throw deepmd_exception(
            "Spin inference does not accept long-range topologies.");
      }
      const auto& names = metadata.at("topologies");
      if (names != JsonValue::array({"all_pairs"}) &&
          names != JsonValue::array({"all_pairs", "pme_mesh"})) {
        throw deepmd_exception(
            "Expected all_pairs followed by an optional pme_mesh topology.");
      }
    }
    if (!canonical) {
      source_csr = read_flag(metadata, "graph_source_csr");
      if (bounded) {
        read_geometry(metadata);
      }
      return;
    }
    if (!edge_fp32 || metadata.at("canonical_index_dtype") != "auto" ||
        metadata.at("canonical_index_storage") != "byte_words") {
      throw deepmd_exception(
          "Compact canonical graphs require float32 edge vectors and "
          "automatic-width byte indices.");
    }
    source_csr = read_flag(metadata, "canonical_requires_source_csr");
    reciprocal = read_flag(metadata, "canonical_requires_reciprocal");
    if (long_range != read_flag(metadata, "canonical_has_long_range")) {
      throw deepmd_exception(
          "Canonical long-range and topology declarations disagree.");
    }
    replicated_domain = read_flag(metadata, "graph_replicated_domain");
    if (replicated_domain) {
      if (long_range || !source_csr || !main_halo ||
          !neutral_requires_count.has_value()) {
        throw deepmd_exception(
            "Replicated neighborhoods require a short-range graph with "
            "source CSR, halo inputs and a global atom count.");
      }
      slab = read_canonical_slab(metadata);
    }
  }

  void check_layout(const JsonValue& metadata, const std::string& key) const;

  bool needs_source_csr(bool atomic_virial) const {
    return source_csr || (canonical && atomic_virial);
  }

  c10::ScalarType coord_dtype() const {
    return coord_fp32 ? c10::ScalarType::Float : c10::ScalarType::Double;
  }

  bool cuda;
  bool canonical;
  int ntypes;
  std::string type_map;
  double rcut;
  std::vector<double> virtual_scale;
  SpinScheme spin_scheme;
  bool virtual_site_wrap = false;
  bool has_message_passing;
  bool has_comm_artifact;
  bool do_atomic_virial;
  // Compression can fold a condition into the program constants. Its
  // positional width is then zero even if the condition remains settable.
  int charge_spin_input_width;
  int charge_spin_width;
  // A missing slot differs from a slot unused for the neutral singlet.
  std::optional<bool> neutral_requires_count;
  bool main_halo;
  bool edge_fp32;
  bool bounded;
  bool reads_owner;
  bool coord_fp32 = false;
  bool molecular = false;
  int min_frame_size = 0;
  std::optional<int> max_frame_size;
  // Purely molecular programs have coordinates but no ranked edge slots.
  int selection_limit = -1;
  bool reads_displacements = false;
  bool reads_sources = false;
  // A canonical lower may need source order only for atomic virials.
  bool source_csr = false;
  // A reciprocal lower requires the reverse of every edge.
  bool reciprocal = false;
  bool long_range = false;
  bool replicated_domain = false;
  DP_CanonicalSlab slab{};

 private:
  void read_geometry(const JsonValue& metadata) {
    if (source_csr || main_halo) {
      throw deepmd_exception(
          "Bounded graphs accept neither source CSR nor primary halo inputs.");
    }
    coord_fp32 = read_fp32(metadata, "graph_coord_dtype");
    molecular = read_flag(metadata, "graph_reads_coord");
    if (molecular) {
      min_frame_size = read_width(metadata, "min_frame_size");
      const auto maximum = metadata.find("max_frame_size");
      if (maximum == metadata.end() || !maximum->is_null()) {
        max_frame_size = read_width(metadata, "max_frame_size");
        if (*max_frame_size < min_frame_size) {
          throw deepmd_exception("max_frame_size is below min_frame_size.");
        }
      }
    }
    if (!molecular || metadata.contains("graph_selection_limit")) {
      selection_limit = read_width(metadata, "graph_selection_limit");
      reads_displacements = read_flag(metadata, "graph_reads_displacements");
      reads_sources = read_flag(metadata, "graph_reads_sources");
    }
    if (spin_scheme == SpinScheme::Virtual && !reads_displacements) {
      throw deepmd_exception(
          "Virtual sites require physical strain displacements.");
    }
  }
};

// An inactive table contributes an empty tensor and has no constant to update.
inline void check_charge_constants(const JsonValue& names,
                                   const JsonValue& outputs) {
  std::unordered_set<std::string> constants;
  for (std::size_t i = 0; i < outputs.size(); ++i) {
    const auto& name = names[i].get_ref<const std::string&>();
    const auto& shape = outputs[i].at("shape");
    const bool empty = std::find(shape.begin(), shape.end(), 0) != shape.end();
    if (!shape.is_array() || name.empty() != empty ||
        (!empty && !constants.insert(name).second)) {
      throw deepmd_exception(
          "Invalid or repeated charge_state_constants entry.");
    }
  }
  if (constants.empty()) {
    throw deepmd_exception("The charge rebuild has no active constants.");
  }
}

// Graph assembly omits absent tensors at submission. Their explicit null
// slots still belong to the positional signature of an ordinary program.
inline void ProgramMetadata::check_layout(const JsonValue& metadata,
                                          const std::string& key) const {
  const auto& layout = metadata.at(key);
  const auto& inputs = layout.at("inputs");
  const auto& outputs = layout.at("outputs");
  const bool rebuild = key == "charge_state_layout";
  const auto& names =
      metadata.at(rebuild ? "charge_state_constants" : "output_keys");
  const char* target = cuda ? "cuda" : "cpu";
  if (layout.at("device") != target) {
    throw deepmd_exception("Inconsistent device in .pt2 " + key + ".");
  }
  if (!outputs.is_array() || !names.is_array() || names.empty() ||
      outputs.size() != names.size()) {
    throw deepmd_exception("Incorrect output count in .pt2 " + key + ".");
  }
  for (const auto& output : outputs) {
    if (!output.is_object() || output.at("device") != target ||
        !output.at("dtype").is_string()) {
      throw deepmd_exception("Invalid output in .pt2 " + key + ".");
    }
  }

  std::size_t position = 0;
  const auto slot = [&](const std::string& name, const char* dtype,
                        std::size_t width = 0, bool host = false) {
    if (!inputs.is_array() || position >= inputs.size() ||
        !inputs[position].is_object() || inputs[position].at("name") != name) {
      throw deepmd_exception("Expected input " + name + " in .pt2 " + key +
                             ".");
    }
    const auto& tensor = inputs[position++].at("tensor");
    if (dtype ? !tensor.is_object() || tensor.at("dtype") != dtype ||
                    tensor.at("device") != (host ? "cpu" : target)
              : !tensor.is_null()) {
      throw deepmd_exception("Incorrect tensor for " + name + " in .pt2 " +
                             key + ".");
    }
    // Compiled kernels index parameters using their frozen row stride.
    if (width != 0) {
      const auto& shape = tensor.at("shape");
      if (!shape.is_array() || shape.size() != 2 ||
          !shape[1].is_number_integer() || shape[1] != width) {
        throw deepmd_exception("Incorrect row width for " + name + " in .pt2 " +
                               key + ".");
      }
    }
  };
  const auto host = [&](const char* name, const char* dtype) {
    slot(name, dtype, 0, true);
  };
  if (rebuild) {
    const auto& condition = metadata.at("default_chg_spin");
    if (charge_spin_input_width || !condition.is_array() ||
        condition.size() != static_cast<std::size_t>(charge_spin_width) ||
        has_comm_artifact || metadata.contains("canonical_checkpoint")) {
      throw deepmd_exception(
          "A folded charge state requires a default condition and a single "
          "prediction program without a charge input.");
    }
    check_charge_constants(names, outputs);
    slot("charge_spin", "float32", condition.size());
  } else {
    const char* edge = edge_fp32 ? "float32" : "float64";
    const bool exchange = key == "comm_layout";
    slot("atype", "int64");
    slot("n_node", "int64");
    slot("n_local", "int64");
    slot(canonical ? "source" : "edge_index", canonical ? "uint8" : "int64");
    slot("edge_vec", edge, 3);
    if (canonical) {
      slot("destination_row_ptr", "int64");
      slot("source_row_ptr", "int64");
      slot("source_order", "int64");
      if (spin_scheme != SpinScheme::None) {
        slot("spin", "float32", 3);
      }
      if (charge_spin_input_width) {
        slot("charge_spin", "float64", charge_spin_input_width);
      }
      if (long_range) {
        slot("coord", "float64");
      }
    } else {
      const char* coord = coord_fp32 ? "float32" : "float64";
      slot("edge_mask", "bool");
      for (const auto* name : {"destination_order", "destination_row_ptr",
                               "source_order", "source_row_ptr"}) {
        slot(name, bounded ? nullptr : "int64");
      }
      if (spin_scheme != SpinScheme::None) {
        slot("spin", coord, 3);
      }
      const auto parameter = [&](const char* name, int width) {
        slot(name, width ? coord : nullptr, width);
      };
      parameter("fparam", read_width(metadata, "dim_fparam"));
      parameter("aparam", read_width(metadata, "dim_aparam"));
      parameter("charge_spin", charge_spin_input_width);
      if (selection_limit >= 0) {
        slot("centers", coord);
        slot("displacements", reads_displacements ? coord : nullptr);
        slot("sources", reads_sources ? coord : nullptr);
      }
      if (molecular) {
        slot("coord", coord);
        slot("token_mask", "bool");
      }
      if (reads_owner && !exchange) {
        slot("owner_index", "int64");
      }
    }
    if (main_halo || (canonical && long_range)) {
      host("communicator", "int64");
    }
    if (long_range && !exchange) {
      if (canonical) {
        host("box", "float64");
      } else {
        slot("all_pairs_index", "int64");
        slot("all_pairs_vec", edge);
        slot("all_pairs_mask", "bool");
        if (metadata.at("topologies").size() == 2) {
          slot("pme_mesh_box", edge);
          slot("pme_mesh_volume", edge);
          slot("pme_mesh_coord", edge);
          slot("pme_mesh_strain", edge);
          slot("pme_mesh_mask", "bool");
          slot("pme_mesh_mode_1", edge);
          slot("pme_mesh_mode_2", edge);
          slot("pme_mesh_mode_3", edge);
        }
      }
    }
    if (main_halo) {
      slot("halo_send", "int32");
      host("halo_swaps", "int32");
    }
    if (exchange) {
      host("send_list", "int64");
      host("send_proc", "int32");
      host("recv_proc", "int32");
      host("send_num", "int32");
      host("recv_num", "int32");
      host("communicator", "int64");
      host("nlocal", "int32");
      host("nghost", "int32");
    }
    if (neutral_requires_count.has_value()) {
      slot("n_global", "int64");
    }
  }
  if (position != inputs.size()) {
    throw deepmd_exception("Unexpected input in .pt2 " + key + ".");
  }
}

inline std::vector<double> read_default_chg_spin(const JsonValue& metadata,
                                                 int width) {
  if (!width) {
    return {};
  }
  const auto value = metadata.find("default_chg_spin");
  if (value == metadata.end() || !(value->is_array() || value->is_null())) {
    throw deepmd_exception(
        "A charge-conditioned model requires default_chg_spin in metadata.");
  }
  if (value->is_null()) {
    return {};
  }
  auto values = value->get<std::vector<double>>();
  if (values.size() != static_cast<std::size_t>(width)) {
    throw deepmd_exception(
        "default_chg_spin length (" + std::to_string(values.size()) +
        ") does not match dim_chg_spin (" + std::to_string(width) + ").");
  }
  return values;
}

}  // namespace deepmd::runtime
