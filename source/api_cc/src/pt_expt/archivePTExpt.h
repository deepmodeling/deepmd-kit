// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <c10/core/ScalarType.h>
#include <c10/util/tempfile.h>
#include <caffe2/serialize/inline_container.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "../../../3rdparty/json.hpp"
#include "errors.h"

namespace deepmd::ptexpt {

using ArchiveReader = caffe2::serialize::PyTorchStreamReader;
using JsonValue = nlohmann::json;

constexpr char kCanonicalLowerKind[] = "dpa_canonical";

// PyTorchStreamReader resolves records relative to the archive root. Only
// deployment metadata and the requested nested programs enter host memory.
inline JsonValue read_metadata(ArchiveReader& archive) {
  const auto [data, size] = archive.getRecord("extra/metadata.json");
  if (!size) {
    throw deepmd_exception("Empty .pt2 record 'extra/metadata.json'.");
  }
  const auto* begin = static_cast<const char*>(data.get());
  return JsonValue::parse(begin, begin + size);
}

// AOTInductor takes a path. Keep the extracted program alive with its loader
// and bound the staging buffer independently of the size of the model.
class TempFile {
 public:
  TempFile(ArchiveReader& archive, const std::string& name)
      : file_(c10::make_tempfile("deepmd-pt2-")) {
    const auto entry = "data/deepmd/" + name;
    const auto size = archive.getRecordSize(entry);
    if (!size) {
      throw deepmd_exception("Empty nested .pt2 program: " + entry);
    }
    std::vector<char> buffer(std::min<std::size_t>(size, 1 << 20));
    auto chunks = archive.createChunkReaderIter(entry, size, buffer.size());
    std::size_t remaining = size;
    while (remaining) {
      const auto count = chunks.next(buffer.data());
      if (!count || count > remaining) {
        throw deepmd_exception("Incomplete nested .pt2 program: " + entry);
      }
      write_chunk(buffer.data(), count);
      remaining -= count;
    }
  }

  const std::string& path() const { return file_.name; }

 private:
  c10::TempFile file_;

  void write_chunk(const char* data, std::size_t size) const {
    while (size) {
      const auto written = ::write(file_.fd, data, size);
      if (written < 0 && errno == EINTR) {
        continue;
      }
      if (written <= 0) {
        throw deepmd_exception("Failed to write nested .pt2 program to " +
                               file_.name);
      }
      data += written;
      size -= written;
    }
  }
};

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

inline std::string read_lower_kind(const JsonValue& metadata) {
  const auto kind = metadata.find("lower_input_kind");
  if (kind == metadata.end() ||
      (*kind != "graph" && *kind != kCanonicalLowerKind)) {
    throw deepmd_exception(
        "Expected lower_input_kind 'graph' or 'dpa_canonical' in .pt2 "
        "metadata, got " +
        (kind == metadata.end() ? std::string("no value") : kind->dump()) +
        ".");
  }
  return kind->get<std::string>();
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

enum class SpinScheme { None, Native, Virtual };

// The input layout does not determine whether a moment displaces a site.
inline SpinScheme read_spin_scheme(const JsonValue& metadata, int ntypes) {
  const auto scheme = metadata.find("spin_scheme");
  const auto scale = metadata.find("virtual_scale");
  if (!read_flag(metadata, "is_spin")) {
    if (scheme != metadata.end() || scale != metadata.end()) {
      throw deepmd_exception(
          "Only spin models can declare spin_scheme or virtual_scale.");
    }
    return SpinScheme::None;
  }
  if (scheme == metadata.end() ||
      (*scheme != "native" && *scheme != "deepspin")) {
    throw deepmd_exception(
        "A spin model must declare spin_scheme 'native' or 'deepspin'.");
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
  return SpinScheme::Virtual;
}

// The primary program declares its positional inputs independently of the
// descriptor's message passing and any separate communication program.
struct ProgramMetadata {
  explicit ProgramMetadata(const JsonValue& metadata)
      : kind(read_lower_kind(metadata)),
        ntypes(read_width(metadata, "ntypes")),
        rcut(read_cutoff(metadata)),
        spin_scheme(read_spin_scheme(metadata, ntypes)),
        has_message_passing(read_flag(metadata, "has_message_passing")),
        has_comm_artifact(read_flag(metadata, "has_comm_artifact")),
        do_atomic_virial(read_flag(metadata, "do_atomic_virial")),
        dim_chg_spin(read_width(metadata, "dim_chg_spin")),
        main_halo(read_flag(metadata, "graph_main_halo")),
        edge_fp32(read_fp32(metadata, "graph_edge_dtype")),
        bounded(read_flag(metadata, "bounded_neighbors")),
        reads_owner(read_flag(metadata, "graph_reads_owner")) {
    if (main_halo && has_comm_artifact) {
      throw deepmd_exception("Conflicting primary and separate halo programs.");
    }
    if (bounded &&
        (kind != "graph" || (metadata.contains("full_neighbor_list") &&
                             read_flag(metadata, "full_neighbor_list")))) {
      throw deepmd_exception("Incompatible bounded graph declaration.");
    }
    if (!bounded && (reads_owner || spin_scheme == SpinScheme::Virtual)) {
      throw deepmd_exception(
          "Owner indices and virtual sites require a bounded neighborhood.");
    }
    if (kind == "graph") {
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
    long_range = read_flag(metadata, "canonical_has_long_range");
    replicated_domain = read_flag(metadata, "graph_replicated_domain");
    if (replicated_domain && (long_range || !source_csr || !main_halo ||
                              !read_flag(metadata, "graph_reads_n_global"))) {
      throw deepmd_exception(
          "Replicated neighborhoods require a short-range graph with "
          "source CSR, halo inputs and a global atom count.");
    }
  }

  c10::ScalarType coord_dtype() const {
    return coord_fp32 ? c10::ScalarType::Float : c10::ScalarType::Double;
  }

  std::string kind;
  int ntypes;
  double rcut;
  SpinScheme spin_scheme;
  std::vector<double> virtual_scale;
  bool has_message_passing;
  bool has_comm_artifact;
  bool do_atomic_virial;
  int dim_chg_spin;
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
  bool source_csr = false;
  bool reciprocal = false;
  bool long_range = false;
  bool replicated_domain = false;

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
    if (spin_scheme == SpinScheme::Virtual) {
      if (!reads_displacements) {
        throw deepmd_exception(
            "Virtual sites require physical strain displacements.");
      }
      virtual_scale = metadata.at("virtual_scale").get<std::vector<double>>();
    }
  }
};

inline std::vector<double> read_default_chg_spin(const JsonValue& metadata,
                                                 int width) {
  if (!width) {
    return {};
  }
  if (!metadata.contains("default_chg_spin") ||
      !metadata.at("default_chg_spin").is_array()) {
    throw deepmd_exception(
        "A charge-conditioned model requires default_chg_spin in metadata.");
  }
  auto values = metadata.at("default_chg_spin").get<std::vector<double>>();
  if (values.size() != static_cast<std::size_t>(width)) {
    throw deepmd_exception(
        "default_chg_spin length (" + std::to_string(values.size()) +
        ") does not match dim_chg_spin (" + std::to_string(width) + ").");
  }
  return values;
}

// Each column of the condition indexes one embedding table. The optional
// ranges describe the half-open interval of valid row indices per column.
inline std::vector<std::pair<double, double>> read_chg_spin_table_ranges(
    const JsonValue& metadata, int width) {
  const auto values = metadata.find("chg_spin_table_ranges");
  if (!width || values == metadata.end() || values->is_null()) {
    return {};
  }
  if (!values->is_array() ||
      values->size() != static_cast<std::size_t>(width)) {
    throw deepmd_exception("chg_spin_table_ranges must hold " +
                           std::to_string(width) + " ranges.");
  }
  std::vector<std::pair<double, double>> ranges;
  for (const auto& bounds : *values) {
    if (!bounds.is_array() || bounds.size() != 2 || !bounds[0].is_number() ||
        !bounds[1].is_number() || bounds[0] >= bounds[1]) {
      throw deepmd_exception(
          "chg_spin_table_ranges must hold a nonempty [low, high) pair per "
          "value.");
    }
    ranges.emplace_back(bounds[0].get<double>(), bounds[1].get<double>());
  }
  return ranges;
}

}  // namespace deepmd::ptexpt
