// SPDX-License-Identifier: LGPL-3.0-or-later
#include "runtime/program/program.h"

#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/ops/empty.h>
#include <c10/util/tempfile.h>
#include <caffe2/serialize/inline_container.h>
#include <torch/csrc/inductor/aoti_package/model_package_loader.h>
#include <torch/version.h>

#ifdef DEEPMD_TORCH_HAS_CUDA
#include <ATen/cuda/CUDAContext.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <fstream>
#include <json.hpp>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "api/error.h"

namespace deepmd::runtime {

// A per-atom quantity has exactly one atom axis. A Hessian couples two
// atom axes and is valid per frame, irrespective of their positions.
std::optional<int64_t> row_axis(const DP_Quantity& spec) {
  std::optional<int64_t> row;
  for (uint32_t i = 0; i < spec.rank; ++i) {
    if (std::string_view(spec.axes[i]) == "atom") {
      if (row) {
        return std::nullopt;
      }
      row = i;
    }
  }
  return row;
}

namespace {

using Json = nlohmann::json;
using Reader = caffe2::serialize::PyTorchStreamReader;
using Loader = torch::inductor::AOTIModelPackageLoader;

void verify(bool condition, const std::string& message) {
  if (!condition) {
    throw Failure(DP_INVALID_PROGRAM, message);
  }
}

const char* text(const Json& field) {
  const auto& value = field.get_ref<const std::string&>();
  verify(value.find_first_not_of(" \t\n\r") != std::string::npos &&
             value.find('\0') == std::string::npos,
         "Expected a nonempty string without embedded nulls.");
  return value.c_str();
}

const char* optional_text(const Json& field, const char* key) {
  const auto it = field.find(key);
  return it == field.end() || it->is_null() ? nullptr : text(*it);
}

int64_t extent(const Json& field) {
  verify(field.is_number_unsigned() && field.get<uint64_t>() <= INT64_MAX,
         "Expected a nonnegative integer extent.");
  return field.get<int64_t>();
}

int64_t signed_index(const Json& field) {
  verify(field.is_number_integer() && (!field.is_number_unsigned() ||
                                       field.get<uint64_t>() <= INT64_MAX),
         "Expected a signed 64-bit index.");
  return field.get<int64_t>();
}

int32_t dtype(const Json& field) {
  if (field == "float64") {
    return DP_FLOAT64;
  }
  if (field == "float32") {
    return DP_FLOAT32;
  }
  if (field == "int64") {
    return DP_INT64;
  }
  throw Failure(DP_INVALID_PROGRAM, "Unknown dtype: " + field.dump());
}

Json read_manifest(Reader& reader) {
  std::set<std::string> records;
  for (const auto& name : reader.getAllRecords()) {
    const auto path = "/" + name + "/";
    verify(records.insert(name).second &&
               path.find("//") == std::string::npos &&
               path.find("/../") == std::string::npos &&
               path.find("/./") == std::string::npos &&
               path.find('\\') == std::string::npos,
           "Invalid or duplicate archive record: " + name);
  }
  const auto [data, size] = reader.getRecord("extra/deepmd.json");
  verify(size > 0, "Empty extra/deepmd.json.");
  const auto* start = static_cast<const char*>(data.get());
  std::vector<std::set<std::string>> objects;
  return Json::parse(
      start, start + size, [&](int, Json::parse_event_t event, Json& item) {
        if (event == Json::parse_event_t::object_start) {
          objects.emplace_back();
        } else if (event == Json::parse_event_t::object_end) {
          objects.pop_back();
        } else if (event == Json::parse_event_t::key) {
          verify(objects.back().insert(item.get<std::string>()).second,
                 "Duplicate deployment key: " + item.dump());
        }
        return true;
      });
}

// AOTInductor accepts paths. Only the selected member is extracted, and the
// reader stays pinned across replacement of the original archive path.
struct StagedProgram {
  c10::TempDir directory = c10::make_tempdir("deepmd-");
  std::string path =
      (std::filesystem::path(directory.name) / "program.pt2").string();

  ~StagedProgram() { std::remove(path.c_str()); }

  void extract(Reader& reader, const std::string& name) const {
    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open(path, std::ios::binary);
    const auto size = reader.getRecordSize(name);
    std::vector<char> buffer(std::min<size_t>(size, 1 << 20));
    auto chunks = reader.createChunkReaderIter(name, size, buffer.size());
    for (size_t remaining = size; remaining > 0;) {
      const auto count = chunks.next(buffer.data());
      verify(count && count <= remaining, "Incomplete program: " + name);
      out.write(buffer.data(), count);
      remaining -= count;
    }
    out.close();
  }
};

bool positive(const Json& value) {
  return value.is_number() && value.get<double>() > 0 &&
         std::isfinite(value.get<double>());
}

void check_method(const Json& method) {
  const auto& source = method.at("source");
  const auto& target = method.at("method");
  verify((source == "fixed" || source == "ragged" || source == "pme") &&
             (target == source || target == "pme"),
         "Invalid periodic method.");
  if (target == "pme") {
    verify(positive(method.at("spacing")) && extent(method.at("order")) >= 2,
           "Invalid PME spacing or interpolation order.");
    return;
  }
  verify(positive(method.at("k_max")), "Invalid wave-number cutoff.");
  if (target == "fixed") {
    const auto& bounds = method.at("bounds");
    verify(bounds.is_array() && bounds.size() == 3,
           "Expected three wave-number bounds.");
    for (const auto& bound : bounds) {
      extent(bound);
    }
  }
}

// The generated positional signature is fixed by the frame layout. Reject
// swapped names or malformed axes before binding a shape-specialized runner.
void check_inputs(const DP_EntryInfo& entry, bool magnetic) {
  const auto dtype = entry.inputs[0].dtype;
  verify(dtype == DP_FLOAT32 || dtype == DP_FLOAT64,
         "Expected floating-point positions.");
  size_t index = 0;
  auto expect = [&](std::string_view name, int32_t type, std::string_view unit,
                    std::initializer_list<std::string_view> axes) {
    verify(index < entry.input_count, "Missing input: " + std::string(name));
    const auto& input = entry.inputs[index++];
    verify(input.name == name && input.dtype == type && input.unit &&
               input.unit == unit && axes.size() == input.rank &&
               std::equal(axes.begin(), axes.end(), input.axes),
           "Invalid input signature for " + std::string(name));
  };
  expect("positions", dtype, "Å", {"atom", "xyz"});
  expect("atom_types", DP_INT64, "1", {"atom"});
  if (entry.boundary == DP_PERIODIC) {
    expect("cell", dtype, "Å", {"xyz", "xyz"});
  }
  bool ranked = false;
  if (entry.layout != DP_PADDED) {
    expect("offsets", DP_INT64, "1", {"center_offsets"});
    expect("source", DP_INT64, "1", {"edge"});
    expect("image_shifts", DP_INT64, "1", {"edge", "xyz"});
    if (index < entry.input_count &&
        std::string_view(entry.inputs[index].name) == "stable_ids") {
      expect("stable_ids", DP_INT64, "1", {"atom"});
      ranked = true;
    }
  }
  bool spin = false;
  for (; index < entry.input_count; ++index) {
    const auto& slot = entry.inputs[index];
    const std::string_view name(slot.name);
    if (name == "first_atom_type") {
      verify(ranked && slot.dtype == DP_INT64 && slot.rank == 1 &&
                 std::string_view(slot.axes[0]) == "1" && slot.unit &&
                 std::string_view(slot.unit) == "1",
             "Expected one int64 first_atom_type for ranked candidates.");
      continue;
    }
    if (name == "charge_spin") {
      verify(slot.dtype == DP_INT64 && slot.rank == 1 &&
                 std::string_view(slot.axes[0]) == "2" && slot.unit &&
                 std::string_view(slot.unit) == "1" && slot.index_ranges,
             "Expected an int64 charge and multiplicity pair.");
      continue;
    }
    verify((slot.dtype == DP_FLOAT64 || slot.dtype == DP_FLOAT32) &&
               !slot.fixed_values,
           "Invalid floating-point condition: " + std::string(name));
    if (name == "fparam") {
      verify(slot.rank == 1 && slot.axes[0][0] >= '1' && slot.axes[0][0] <= '9',
             "Expected fparam with one channel axis.");
      continue;
    }
    verify(slot.rank == 2 && std::string_view(slot.axes[0]) == "atom" &&
               !slot.default_values,
           "Invalid per-atom condition: " + std::string(name));
    if (name == "spin") {
      verify(std::string_view(slot.axes[1]) == "xyz" && slot.unit &&
                 std::string_view(slot.unit) == "μB",
             "Expected a three-component magnetic moment in μB.");
      spin = true;
    } else {
      verify(
          name == "aparam" && slot.axes[1][0] >= '1' && slot.axes[1][0] <= '9',
          "Unexpected condition: " + std::string(name));
    }
  }
  verify(spin == magnetic, "The spin input and spin scheme disagree.");
}

std::vector<std::string> output_names(const DP_EntryInfo& entry) {
  std::vector<std::string> expected;
  for (size_t i = 0; i < entry.output_count; ++i) {
    expected.emplace_back(entry.outputs[i].name);
  }
  for (size_t i = 0; i < entry.output_count; ++i) {
    if (entry.outputs[i].validity) {
      expected.emplace_back(entry.outputs[i].validity);
    }
  }
  for (size_t i = 0; i < entry.output_count; ++i) {
    if (entry.outputs[i].contributors) {
      expected.emplace_back(entry.outputs[i].contributors);
    }
  }
  return expected;
}

void check_signature(Loader& runner, const DP_EntryInfo& entry) {
  const auto spec = runner.get_call_spec();
  const auto inputs = Json::parse(spec.at(0)).at(1).at("children_spec");
  const auto outputs = Json::parse(spec.at(1)).at(1);
  const auto& args = inputs.at(0).at("children_spec");
  const auto leaf = [](const Json& item) {
    return item.at("type").is_null() && item.at("children_spec").empty();
  };
  const auto arguments =
      std::count_if(entry.inputs, entry.inputs + entry.input_count,
                    [](const DP_Quantity& slot) { return !slot.fixed_values; });
  verify(inputs.size() == 2 && args.size() == static_cast<size_t>(arguments) &&
             std::all_of(args.begin(), args.end(), leaf) &&
             inputs.at(1).at("children_spec").empty(),
         "AOTInductor input count disagrees with the entry.");
  const auto keys = Json::parse(outputs.at("context").get<std::string>());
  const auto expected = output_names(entry);
  const auto& values = outputs.at("children_spec");
  verify(values.size() == expected.size() && keys == expected &&
             std::all_of(values.begin(), values.end(), leaf),
         "AOTInductor outputs disagree with the entry.");
}

}  // namespace

struct Archive {
  explicit Archive(const char* path)
      : reader(path), manifest(read_manifest(reader)) {}

  Reader reader;
  std::mutex extraction;
  const Json manifest;
  std::vector<std::vector<const char*>> strings;
  std::deque<std::string> channel_counts;
  std::vector<std::vector<DP_ChannelLabels>> channel_labels;
  std::vector<std::vector<double>> constants;
  std::deque<std::array<DP_IndexRange, 2>> state_ranges;
  std::map<std::string, Json> conditions;
  std::vector<std::vector<DP_Quantity>> quantities;
  std::vector<DP_EntryInfo> entries;
  std::vector<FrameLimits> limits;
  std::vector<std::vector<int32_t>> exchanges;

  const char* const* names(const Json& fields) {
    verify(fields.is_array(), "Expected an array of names.");
    auto& result = strings.emplace_back();
    for (const auto& value : fields) {
      result.push_back(text(value));
    }
    return result.data();
  }

  void describe_axes(DP_Quantity& slot, const Json& axes, bool inputs) {
    verify(axes.is_array() && axes.size() < 64, "Invalid tensor axes.");
    std::vector<const char*> dimensions;
    std::vector<DP_ChannelLabels> labels;
    for (const auto& axis : axes) {
      if (axis.is_array()) {
        verify(!inputs && !axis.empty(), "Expected a named output axis.");
        const auto* channels = names(axis);
        verify(std::set<std::string_view>(channels, channels + axis.size())
                       .size() == axis.size(),
               "Duplicate channel name.");
        if (labels.empty()) {
          labels.resize(axes.size());
        }
        labels[dimensions.size()] = {channels, axis.size()};
        dimensions.push_back(
            channel_counts.emplace_back(std::to_string(axis.size())).c_str());
      } else if (axis.is_number_unsigned()) {
        verify(extent(axis) > 0, "Expected a positive channel count.");
        dimensions.push_back(channel_counts.emplace_back(axis.dump()).c_str());
      } else {
        verify(axis == "atom" || axis == "xyz" || axis == "edge" ||
                   axis == "center_offsets",
               "Unknown axis: " + axis.dump());
        dimensions.push_back(text(axis));
      }
    }
    slot.rank = axes.size();
    slot.axes = strings.emplace_back(std::move(dimensions)).data();
    if (!labels.empty()) {
      slot.channel_labels =
          channel_labels.emplace_back(std::move(labels)).data();
    }
  }

  const double* values(const Json& object, const char* key, size_t width) {
    const auto it = object.find(key);
    if (it == object.end()) {
      return nullptr;
    }
    verify(it->is_array() && width && it->size() == width,
           std::string("Invalid width for ") + key);
    auto& result = constants.emplace_back();
    for (const auto& item : *it) {
      verify(item.is_number() && std::isfinite(item.get<double>()),
             std::string("Expected finite values for ") + key);
      result.push_back(item.get<double>());
    }
    return result.data();
  }

  void condition(const Json& field, DP_Quantity& slot, size_t width) {
    const std::string name(slot.name);
    const auto [known, inserted] = conditions.emplace(name, field);
    verify(inserted || known->second == field,
           "Inconsistent condition " + name);
    slot.default_values = values(field, "default_values", width);
    slot.fixed_values = values(field, "fixed_values", width);
    verify(!(slot.default_values && slot.fixed_values),
           "Conflicting condition values for " + name);
    if (name != "charge_spin") {
      verify(!field.contains("index_ranges"),
             "Unexpected index ranges for " + name);
      return;
    }
    const auto& bounds = field.at("index_ranges");
    verify(width == 2 && bounds.is_array() && bounds.size() == width,
           "Expected charge and multiplicity ranges.");
    auto& ranges = state_ranges.emplace_back();
    const auto* state =
        slot.fixed_values ? slot.fixed_values : slot.default_values;
    for (size_t i = 0; i < width; ++i) {
      const auto& pair = bounds.at(i);
      verify(pair.is_array() && pair.size() == 2,
             "Expected an index interval with two endpoints.");
      ranges[i] = {signed_index(pair.at(0)), signed_index(pair.at(1))};
      verify(ranges[i].begin < ranges[i].end, "Empty index interval.");
      if (state) {
        verify(state[i] == std::trunc(state[i]) &&
                   state[i] >= static_cast<double>(INT64_MIN) &&
                   state[i] < -static_cast<double>(INT64_MIN) &&
                   in_range(static_cast<int64_t>(state[i]), ranges[i]),
               "Invalid charge or multiplicity.");
      }
    }
    slot.index_ranges = ranges.data();
  }

  std::vector<DP_Quantity>& definitions(const Json& fields, bool inputs) {
    verify(fields.is_array() && !fields.empty(),
           "Expected a nonempty signature.");
    std::set<std::string_view> unique;
    auto& result = quantities.emplace_back();
    for (const auto& field : fields) {
      const std::string name = text(field.at("name"));
      verify(field.size() == 4u + field.contains("validity") +
                                 field.contains("reference") +
                                 field.contains("contributors") +
                                 field.contains("default_values") +
                                 field.contains("fixed_values") +
                                 field.contains("index_ranges"),
             "Unexpected fields for " + name);
      DP_Quantity slot{};
      slot.name = text(field.at("name"));
      verify(unique.insert(slot.name).second && name.find("valid:") != 0 &&
                 name.find("contributors:") != 0,
             "Invalid or duplicate quantity: " + name);
      const auto& axes = field.at("axes");
      describe_axes(slot, axes, inputs);
      slot.dtype = dtype(field.at("dtype"));
      slot.unit = field.at("unit").is_null() ? nullptr : text(field.at("unit"));
      slot.reference = optional_text(field, "reference");
      slot.validity = optional_text(field, "validity");
      slot.contributors = optional_text(field, "contributors");
      verify(!inputs || !slot.reference,
             "Reference column on program input " + name);
      const auto axis = row_axis(slot);
      slot.distribution = axis ? DP_OWNED_ROWS : DP_WHOLE_FRAME;
      verify(!slot.validity || (!inputs && slot.validity == "valid:" + name),
             "Invalid mask name for " + name);
      verify(
          !slot.contributors ||
              (!inputs && !axis && slot.contributors == "contributors:" + name),
          "Invalid contribution mask for " + name);
      if (inputs && (name == "charge_spin" || name == "spin" ||
                     name == "aparam" || name == "fparam")) {
        const size_t width = slot.rank && axes.back().is_number_unsigned()
                                 ? extent(axes.back())
                                 : 0;
        condition(field, slot, width);
      } else {
        verify(!field.contains("index_ranges") &&
                   !field.contains("default_values") &&
                   !field.contains("fixed_values"),
               "Unexpected condition fields for " + name);
      }
      result.push_back(slot);
    }
    return result;
  }

  // The transport runs in signature order, independent of the host's local
  // output selection. The public distribution describes the completed value.
  void domain_outputs(DP_EntryInfo& entry,
                      std::vector<DP_Quantity>& outputs,
                      const Json& transfers) {
    verify(entry.frame_count == 1 && transfers.is_object(),
           "A domain entry needs one frame and an exchange description.");
    auto& operations =
        exchanges.emplace_back(entry.output_count, DP_NO_EXCHANGE);
    size_t found = 0;
    for (size_t i = 0; i < entry.output_count; ++i) {
      auto& spec = outputs[i];
      const bool atomic = spec.distribution == DP_OWNED_ROWS;
      for (uint32_t j = 1; j < spec.rank; ++j) {
        verify(std::string_view(spec.axes[j]) != "atom",
               "Domain outputs require a single leading atom axis.");
      }
      verify(!spec.contributors && (!spec.validity || atomic),
             "Expected owned rows or additive frame outputs in a domain.");
      spec.distribution = atomic ? DP_OWNED_ROWS : DP_FRAME_SHARE;
      const auto op = transfers.find(spec.name);
      if (op == transfers.end()) {
        continue;
      }
      ++found;
      if (*op == "add_to_owners" && atomic) {
        operations[i] = DP_ADD_TO_OWNERS;
      } else {
        verify(*op == "frame_sum" && !atomic,
               "Invalid exchange for " + std::string(spec.name));
        operations[i] = DP_FRAME_SUM;
        spec.distribution = DP_WHOLE_FRAME;
      }
    }
    verify(found == transfers.size(), "Unknown domain exchange output.");
    entry.exchange = operations.data();
  }

  // Byte counts are checked before allocating or reading any tensor.
  at::Tensor constant(const Json& item, bool load) {
    verify(item.size() == 4, "Unexpected constant metadata.");
    const std::string name = text(item.at("member"));
    const std::string prefix = "data/deepmd/constants/";
    verify(name.size() > prefix.size() + 4 &&
               name.compare(0, prefix.size(), prefix) == 0 &&
               name.substr(name.size() - 4) == ".bin" &&
               name.find_first_not_of("0123456789", prefix.size()) ==
                   name.size() - 4 &&
               reader.hasRecord(name),
           "Missing or invalid constant " + name);
    const std::map<std::string, at::ScalarType> types{{"float32", at::kFloat},
                                                      {"float64", at::kDouble},
                                                      {"int32", at::kInt},
                                                      {"int64", at::kLong}};
    const auto type = types.at(text(item.at("dtype")));
    const auto& shape = item.at("shape");
    verify(shape.is_array() && shape.size() <= 64, "Invalid constant shape.");
    std::vector<int64_t> sizes;
    uint64_t bytes = c10::elementSize(type);
    for (const auto& axis : shape) {
      const auto n = extent(axis);
      verify(!n || bytes <= INT64_MAX / n, "Constant is too large.");
      bytes *= n;
      sizes.push_back(n);
    }
    verify(reader.getRecordSize(name) == bytes, "Invalid size of " + name);
    if (!load) {
      return {};
    }
    auto value = at::empty(sizes, type);
    if (bytes) {
      verify(reader.getRecord(name, value.data_ptr(), bytes) == bytes,
             "Incomplete constant " + name);
    }
    return value;
  }

  DP_EntryInfo describe(const Json& field, bool magnetic) {
    DP_EntryInfo entry{};
    entry.entry_id = text(field.at("entry_id"));
    const std::string id = entry.entry_id;
    const bool domain = field.at("layout") == "domain";
    verify(field.size() == 11u + field.contains("min_frame_size") +
                               field.contains("max_frame_size") +
                               field.contains("edge_count") + domain +
                               field.contains("operators") +
                               field.contains("constants") &&
               field.contains("exchange") == domain,
           "Unexpected fields for entry " + id);
    verify(id.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRST"
                                "UVWXYZ0123456789_-") == std::string::npos,
           "Invalid entry identifier: " + id);
    if (field.contains("operators")) {
      const auto& names = field.at("operators");
      verify(names.is_array() && !names.empty(), "Missing operator names.");
      std::set<std::string> unique;
      for (const auto& op : names) {
        verify(unique.insert(text(op)).second, "Duplicate operator name.");
      }
    }
    const auto size = extent(field.at("size"));
    if (field.contains("constants")) {
      const auto& state = field.at("constants");
      verify(field.at("program").is_null() && !size &&
                 field.at("operators").size() == 1 &&
                 (field.at("layout") == "padded" ||
                  (field.at("device") == "cuda" &&
                   field.at("layout") == "candidates")) &&
                 state.is_array() && !state.empty(),
             "Invalid installed function for " + id);
      for (const auto& item : state) {
        verify(item.at("device") == "cpu" ||
                   item.at("device") == field.at("device"),
               "Invalid operator constant device.");
        constant(item, false);
      }
    } else {
      const std::string record = "data/deepmd/programs/" + id + ".pt2";
      verify(field.at("program") == record && reader.hasRecord(record),
             "Missing or invalid program member for " + id);
      verify(size && reader.getRecordSize(record) == uint64_t(size),
             "Invalid program size: " + record);
    }
    text(field.at("torch_version"));
    verify(field.at("device") == "cpu" || field.at("device") == "cuda",
           "Unknown target device for " + id);
    entry.device_kind = field.at("device") == "cpu" ? DP_CPU : DP_CUDA;
    if (domain || field.at("layout") == "candidates") {
      entry.layout = domain ? DP_DOMAIN : DP_CANDIDATES;
      entry.edge_count = extent(field.at("edge_count"));
    } else {
      verify(
          field.at("layout") == "padded" && (!field.contains("edge_count") ||
                                             field.at("edge_count").is_null()),
          "Invalid layout for " + id);
      entry.layout = DP_PADDED;
    }
    verify(field.at("boundary") == "periodic" || field.at("boundary") == "open",
           "Unknown boundary for " + id);
    entry.boundary = field.at("boundary") == "periodic" ? DP_PERIODIC : DP_OPEN;
    auto& range = limits.emplace_back();
    if (field.contains("min_frame_size")) {
      range.min_atoms = extent(field.at("min_frame_size"));
    }
    if (field.contains("max_frame_size") &&
        !field.at("max_frame_size").is_null()) {
      range.max_atoms = extent(field.at("max_frame_size"));
      verify(range.max_atoms > 0 && range.max_atoms >= range.min_atoms,
             "Invalid frame size limits for " + id);
    }
    entry.frame_count = extent(field.at("frame_count"));
    entry.atom_count = extent(field.at("atom_count"));
    entry.frame_min = entry.frame_count ? entry.frame_count : 1;
    entry.atom_min = entry.atom_count ? entry.atom_count : (domain ? 0 : 1);
    entry.inputs = definitions(field.at("inputs"), true).data();
    entry.input_count = field.at("inputs").size();
    check_inputs(entry, magnetic);
    if (field.contains("constants")) {
      const auto arguments = 2u + (entry.boundary == DP_PERIODIC) +
                             3u * (entry.layout == DP_CANDIDATES);
      verify(entry.input_count == arguments + magnetic &&
                 (!magnetic || entry.device_kind == DP_CUDA),
             "Unexpected installed function input for " + id);
    }
    auto& outputs = definitions(field.at("outputs"), false);
    entry.outputs = outputs.data();
    entry.output_count = outputs.size();
    if (domain) {
      domain_outputs(entry, outputs, field.at("exchange"));
    }
    return entry;
  }

  DP_ProgramInfo describe() {
    verify(manifest.size() == 6u + manifest.contains("bounded_neighbors") +
                                  manifest.contains("supports_partial_pbc") +
                                  manifest.contains("spin_scheme") +
                                  manifest.contains("virtual_scale") +
                                  manifest.contains("citations") +
                                  manifest.contains("periodic") +
                                  manifest.contains("compression") +
                                  manifest.contains("output_kind") +
                                  manifest.contains("selected_types"),
           "Unexpected deployment manifest fields.");
    for (const auto* flag : {"bounded_neighbors", "supports_partial_pbc"}) {
      verify(!manifest.contains(flag) || manifest.at(flag).is_boolean(),
             std::string("Expected a boolean for ") + flag);
    }
    verify(manifest.at("revision").is_number_unsigned() &&
               manifest.at("revision") == 1,
           "Unsupported deployment revision.");
    DP_ProgramInfo info{};
    info.identity = text(manifest.at("identity"));
    const auto& task = manifest.at("task");
    info.task = task.is_null() ? nullptr : text(task);
    const auto& types = manifest.at("type_map");
    info.type_map = names(types);
    info.type_count = types.size();
    verify(!types.empty() && std::set<std::string_view>(
                                 info.type_map, info.type_map + info.type_count)
                                     .size() == info.type_count,
           "Expected a nonempty type map with unique names.");
    if (manifest.contains("output_kind") &&
        !manifest.at("output_kind").is_null()) {
      text(manifest.at("output_kind"));
    }
    if (manifest.contains("selected_types")) {
      const auto& selected = manifest.at("selected_types");
      verify(selected.is_array(), "Expected a list of selected types.");
      std::set<int64_t> unique;
      for (const auto& type : selected) {
        const auto index = extent(type);
        verify(static_cast<uint64_t>(index) < info.type_count &&
                   unique.insert(index).second,
               "Invalid or duplicate selected type.");
      }
    }
    if (manifest.contains("citations")) {
      const auto& keys = manifest.at("citations");
      info.citations = names(keys);
      info.citation_count = keys.size();
    }
    if (manifest.contains("periodic")) {
      const auto& methods = manifest.at("periodic");
      verify(methods.is_array(), "Expected a list of periodic methods.");
      for (const auto& method : methods) {
        check_method(method);
      }
    }
    info.spin_scheme = optional_text(manifest, "spin_scheme");
    if (manifest.contains("virtual_scale") &&
        !manifest.at("virtual_scale").is_null()) {
      info.virtual_scale = values(manifest, "virtual_scale", info.type_count);
    }
    const std::string_view scheme(info.spin_scheme ? info.spin_scheme : "");
    verify((scheme.empty() || scheme == "virtual" || scheme == "native") &&
               (scheme == "virtual") == bool(info.virtual_scale),
           "Expected per-type displacement scales only for virtual spin.");
    info.cutoff = manifest.at("cutoff").get<double>();
    verify(manifest.at("cutoff").is_number() && std::isfinite(info.cutoff) &&
               info.cutoff >= 0,
           "Expected a nonnegative finite cutoff.");
    const auto& records = manifest.at("entries");
    verify(records.is_array() && !records.empty(),
           "Missing deployment entries.");
    std::set<std::string_view> ids;
    std::map<std::string, Json> outputs;
    size_t fixed_states = 0;
    for (const auto& field : records) {
      auto entry = describe(field, info.spin_scheme != nullptr);
      verify(ids.insert(entry.entry_id).second, "Duplicate deployment entry.");
      verify(
          entries.empty() || entry.device_kind == entries.front().device_kind,
          "Deployment entries must target a single device type.");
      fixed_states += std::any_of(
          entry.inputs, entry.inputs + entry.input_count,
          [](const auto& slot) { return slot.fixed_values != nullptr; });
      for (const auto& output : field.at("outputs")) {
        const auto& name = output.at("name").get_ref<const std::string&>();
        const Json definition = {output.at("axes"), output.at("unit"),
                                 output.at("dtype") == "int64",
                                 output.value("reference", Json(nullptr))};
        const auto [found, inserted] = outputs.emplace(name, definition);
        verify(inserted || found->second == definition,
               "Inconsistent definitions for output " + name);
      }
      entries.push_back(entry);
    }
    // Fixed conditions are checked even when they are folded out of the
    // generated signature. No alternative entry may bypass that check.
    verify(!fixed_states || fixed_states == entries.size(),
           "A fixed electronic state must be declared on every entry.");
    if (manifest.contains("compression") &&
        !manifest.at("compression").is_null()) {
      const auto& compression = manifest.at("compression");
      const auto& tables = compression.at("tables");
      verify(tables.is_array() && !tables.empty(),
             "Expected a nonempty list of compressed functions.");
      for (const auto& table : tables) {
        text(table.at("buffer"));
        text(table.at("function"));
        text(table.at("dtype"));
      }
      const auto& state = compression.value("charge_spin", Json(nullptr));
      const auto charge = conditions.find("charge_spin");
      if (!state.is_null() || charge != conditions.end()) {
        verify(state.is_array() && charge != conditions.end() &&
                   charge->second.at("fixed_values") == state,
               "Compression and the fixed electronic state disagree.");
      }
    }
    info.entries = entries.data();
    info.entry_count = entries.size();
    return info;
  }
};

Runner bind(const DP_Program& program,
            const DP_EntryInfo& entry,
            int device_index) {
  const auto& limits = program.limits(entry);
  if (entry.layout == DP_DOMAIN &&
      (limits.min_atoms || limits.max_atoms < INT64_MAX)) {
    throw Failure(DP_UNSUPPORTED,
                  "Molecular frame limits require complete frames.");
  }
  auto& archive = *program.archive;
  const auto index = &entry - program.info.entries;
  const auto& field = archive.manifest.at("entries").at(index);
  if (field.at("torch_version") != TORCH_VERSION) {
    throw Failure(DP_UNSUPPORTED, std::string(entry.entry_id) +
                                      " requires PyTorch " +
                                      text(field.at("torch_version")) +
                                      ", loaded " TORCH_VERSION ".");
  }
  if (field.contains("operators")) {
    auto& dispatcher = c10::Dispatcher::singleton();
    const auto key = entry.device_kind == DP_CPU ? c10::DispatchKey::CPU
                                                 : c10::DispatchKey::CUDA;
    for (const auto& op : field.at("operators")) {
      const auto name = std::string("deepmd::") + text(op);
      const auto handle = dispatcher.findSchema({name, ""});
      if (!handle || !handle->hasKernelForDispatchKey(key)) {
        throw Failure(DP_UNSUPPORTED, "Missing installed operator " + name);
      }
    }
    if (field.contains("constants")) {
      Tensors state;
      std::lock_guard<std::mutex> lock(archive.extraction);
      for (const auto& item : field.at("constants")) {
        auto tensor = archive.constant(item, true);
        if (item.at("device") == "cuda") {
          tensor = tensor.to(c10::Device(c10::kCUDA, device_index));
        }
        state.push_back(std::move(tensor));
      }
      const auto name =
          std::string("deepmd::") + text(field.at("operators").at(0));
      auto op = dispatcher.findSchemaOrThrow(name.c_str(), "")
                    .typed<Tensors(const Tensors&, const Tensors&,
                                   const std::vector<std::string>&)>();
      // Installed candidate kernels use the candidate extent as capacity
      // and resolve all live lengths on device. Whole-frame search can
      // require a host decision before allocating the edge arrays.
      return {
          [op, key, state = std::move(state), names = output_names(entry)](
              const Tensors& arguments, void*) {
            return op.redispatch(c10::DispatchKeySet(key), arguments, state,
                                 names);
          },
          entry.layout == DP_CANDIDATES ? Capture::Candidates : Capture::None};
    }
  }
  const std::string record = text(field.at("program"));
  StagedProgram file;
  {
    std::lock_guard<std::mutex> lock(archive.extraction);
    file.extract(archive.reader, record);
  }
  auto runner =
      std::make_shared<Loader>(file.path, "model", true, 1, device_index);
  const auto metadata = runner->get_metadata();
  verify(metadata.at("AOTI_DEVICE_KEY") == field.at("device"),
         "Unexpected AOTInductor device for " + record);
#ifdef DEEPMD_TORCH_HAS_CUDA
  if (entry.device_kind == DP_CUDA) {
    const auto* properties = at::cuda::getDeviceProperties(device_index);
    const auto target =
        std::to_string(10 * properties->major + properties->minor);
    if (metadata.at("AOTI_COMPUTE_CAPABILITY") != target) {
      throw Failure(DP_UNSUPPORTED,
                    record + " does not target CUDA capability " + target);
    }
  }
#endif
  check_signature(*runner, entry);
  const auto capability = metadata.find("DEEPMD_CUDA_GRAPH");
  const bool replayable = entry.layout != DP_DOMAIN &&
                          capability != metadata.end() &&
                          capability->second == "1" && entry.frame_count > 0 &&
                          entry.atom_count > 0 &&
                          (entry.layout == DP_PADDED || entry.edge_count > 0);
  return {[runner = std::move(runner)](const Tensors& arguments, void* stream) {
            return runner->run(arguments, stream);
          },
          replayable ? Capture::Fixed : Capture::None};
}

}  // namespace deepmd::runtime

DP_Program::DP_Program(const char* path)
    : archive(std::make_shared<deepmd::runtime::Archive>(path)),
      info(archive->describe()) {}

const deepmd::runtime::FrameLimits& DP_Program::limits(
    const DP_EntryInfo& entry) const {
  return archive->limits[&entry - info.entries];
}
