// SPDX-License-Identifier: LGPL-3.0-or-later
#include "runtime/program/program.h"

#include <ATen/ops/empty.h>
#include <caffe2/serialize/inline_container.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <fstream>
#include <json.hpp>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "ops/long_range/mesh_size.h"
#include "runtime/storage/device.h"
#include "runtime/validation/error.h"

namespace deepmd::runtime {

// A row quantity has one atom or point axis. A Hessian couples two atom
// axes and is valid per frame, irrespective of their positions.
std::optional<int64_t> row_axis(const DP_Quantity& spec) {
  std::optional<int64_t> row;
  for (uint32_t i = 0; i < spec.rank; ++i) {
    const std::string_view axis(spec.axes[i]);
    if (axis == "atom" || axis == "point") {
      if (row) {
        return std::nullopt;
      }
      row = i;
    }
  }
  return row;
}

bool has_grid(const DP_EntryInfo& entry) {
  return std::any_of(
      entry.inputs, entry.inputs + entry.input_count,
      [](const auto& slot) { return std::string_view(slot.name) == "grid"; });
}

namespace {

using Json = nlohmann::json;
using Reader = caffe2::serialize::PyTorchStreamReader;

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

bool has_unit_text(std::string_view value) {
  // JSON strings are valid UTF-8. Python str.isspace() includes Unicode
  // White_Space and the four information separators U+001C through U+001F.
  constexpr std::string_view spaces =
      " \t\n\r\v\f\x1c\x1d\x1e\x1f\u0085\u00a0\u1680\u2000\u2001\u2002"
      "\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029"
      "\u202f\u205f\u3000";
  while (!value.empty()) {
    size_t end = 1;
    while (end < value.size() && (value[end] & 0xc0) == 0x80) {
      ++end;
    }
    if (spaces.find(value.substr(0, end)) == std::string_view::npos) {
      return true;
    }
    value.remove_prefix(end);
  }
  return false;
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

bool positive(const Json& value) {
  return value.is_number() && value.get<double>() > 0 &&
         std::isfinite(value.get<double>());
}

void read_method(const Json& method, FrameLimits& limits) {
  const auto& source = method.at("source");
  const auto& target = method.at("method");
  verify((source == "fixed" || source == "ragged" || source == "pme") &&
             (target == source || target == "pme"),
         "Invalid periodic method.");
  if (target == "pme") {
    const auto order = extent(method.at("order"));
    verify(positive(method.at("spacing")) && order >= 2,
           "Invalid PME spacing or interpolation order.");
    verify(method.contains("channels") && extent(method.at("channels")) > 0,
           "Expected a positive PME channel count.");
    limits.meshes.push_back({method.at("spacing").get<double>(), order,
                             extent(method.at("channels"))});
    return;
  }
  verify(positive(method.at("k_max")), "Invalid wave-number cutoff.");
  auto& wave = limits.waves.emplace_back();
  wave.cutoff = method.at("k_max").get<double>();
  if (target == "fixed") {
    const auto& bounds = method.at("bounds");
    verify(bounds.is_array() && bounds.size() == 3,
           "Expected three wave-number bounds.");
    auto& fixed = wave.bounds.emplace();
    for (int d = 0; d < 3; ++d) {
      fixed[d] = extent(bounds.at(d));
    }
    verify(long_range::wave_table_fits(fixed, 1),
           "Fixed wave-number bounds " + bounds.dump() +
               " exceed float64 index or int64 address limits.");
    verify(fixed[0] || fixed[1] || fixed[2],
           "Fixed wave-number bounds cannot all be zero.");
  }
}

// The generated positional signature is fixed by the frame layout. Reject
// swapped names or malformed axes before binding a shape-specialized runner.
void check_inputs(const DP_EntryInfo& entry, bool magnetic, bool reciprocal) {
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
    expect("cell", reciprocal ? DP_FLOAT64 : dtype, "Å", {"xyz", "xyz"});
  }
  bool ranked = false;
  if (entry.layout != DP_PADDED) {
    expect("offsets", DP_INT64, "1", {"center_offsets"});
    expect("source", DP_INT64, "1", {"edge"});
    expect("image_shifts", DP_INT64, "1", {"edge", "xyz"});
    if (index < entry.input_count &&
        std::string_view(entry.inputs[index].name) == "stable_ids") {
      verify(entry.layout != DP_SELECTED,
             "Selected neighbor slots do not use stable atom IDs.");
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
    if (name == "grid") {
      verify(entry.layout == DP_PADDED && slot.rank == 2 &&
                 std::string_view(slot.axes[0]) == "point" &&
                 std::string_view(slot.axes[1]) == "xyz" && slot.unit &&
                 std::string_view(slot.unit) == "Å" && !slot.default_values,
             "Expected grid coordinates in Å on a padded point axis.");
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

size_t argument_count(const DP_EntryInfo& entry) {
  return std::count_if(
      entry.inputs, entry.inputs + entry.input_count,
      [](const DP_Quantity& slot) { return !slot.fixed_values; });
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
  FrameLimits periodic;
  std::vector<FrameLimits> limits;
  std::vector<EntrySource> sources;
  std::vector<std::vector<int32_t>> exchanges;
  std::vector<std::vector<int64_t>> neighbor_slots;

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
        verify(axis == "atom" || axis == "point" || axis == "xyz" ||
                   axis == "edge" || axis == "center_offsets",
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

  const double* values(const Json& object,
                       const char* key,
                       size_t width,
                       int32_t type) {
    const auto it = object.find(key);
    if (it == object.end()) {
      return nullptr;
    }
    verify(it->is_array() && width && it->size() == width,
           std::string("Invalid width for ") + key);
    auto& result = constants.emplace_back();
    for (const auto& item : *it) {
      verify(item.is_number() && std::isfinite(item.get<double>()) &&
                 (type != DP_FLOAT32 || std::isfinite(item.get<float>())),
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
    if (slot.unit && (name == "fparam" || name == "aparam")) {
      std::string_view units(slot.unit);
      size_t columns = 0;
      while (true) {
        const auto end = units.find(',');
        verify(has_unit_text(units.substr(0, end)),
               "Empty column unit for " + name);
        ++columns;
        if (end == std::string_view::npos) {
          break;
        }
        units.remove_prefix(end + 1);
      }
      verify(columns == width, "Expected one unit per column for " + name);
    }
    slot.default_values = values(field, "default_values", width, slot.dtype);
    slot.fixed_values = values(field, "fixed_values", width, slot.dtype);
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
                     name == "aparam" || name == "fparam" || name == "grid")) {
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

  std::vector<at::Tensor> load_constants(size_t index, c10::Device device) {
    std::vector<at::Tensor> tensors;
    const auto& field = manifest.at("entries").at(index);
    if (!field.contains("constants")) {
      return tensors;
    }
    std::lock_guard<std::mutex> lock(extraction);
    for (const auto& item : field.at("constants")) {
      auto tensor = constant(item, true);
      if (!device.is_cpu() && item.at("device") == field.at("device")) {
        tensor = tensor.to(device);
      }
      tensors.push_back(std::move(tensor));
    }
    return tensors;
  }

  void selected_slots(DP_EntryInfo& entry,
                      const Json& widths,
                      const DP_ProgramInfo& info) {
    verify(manifest.value("bounded_neighbors", false) && !info.virtual_scale &&
               !entry.edge_count && widths.is_array() &&
               (widths.size() == 1 || widths.size() == info.type_count),
           "Expected a bounded selected entry with mixed or per-type slots.");
    auto& slots = neighbor_slots.emplace_back();
    int64_t total = 0;
    for (const auto& value : widths) {
      const auto width = extent(value);
      verify(width <= INT64_MAX - total, "Neighbor slot width overflows.");
      slots.push_back(width);
      total += width;
    }
    verify(total > 0, "Expected a positive neighbor slot width.");
    entry.neighbor_slot_count = slots.size();
    entry.neighbor_slots = slots.data();
  }

  DP_EntryInfo describe(const Json& field, const DP_ProgramInfo& info) {
    DP_EntryInfo entry{};
    entry.entry_id = text(field.at("entry_id"));
    const std::string id = entry.entry_id;
    const bool domain = field.at("layout") == "domain";
    const bool selected = field.at("layout") == "selected";
    verify(field.size() == 11u + field.contains("min_frame_size") +
                               field.contains("max_frame_size") +
                               field.contains("edge_count") + domain +
                               selected + field.contains("operator") +
                               field.contains("operators") +
                               field.contains("remote_sources") +
                               field.contains("constants") &&
               field.contains("exchange") == domain &&
               field.contains("neighbor_slots") == selected,
           "Unexpected fields for entry " + id);
    verify(id.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRST"
                                "UVWXYZ0123456789_-") == std::string::npos,
           "Invalid entry identifier: " + id);
    entry.device_kind = device_kind(text(field.at("device")), id);
    auto& source = sources.emplace_back();
    if (field.contains("operators")) {
      const auto& names = field.at("operators");
      verify(names.is_array() && !names.empty(), "Missing operator names.");
      std::set<std::string> unique;
      for (const auto& op : names) {
        verify(unique.insert(text(op)).second, "Duplicate operator name.");
        source.dependencies.emplace_back(text(op));
      }
    }
    const auto size = extent(field.at("size"));
    if (field.contains("operator")) {
      source.operation = text(field.at("operator"));
      const auto& state = field.value("constants", Json::array());
      verify(field.at("program").is_null() && !size &&
                 source.dependencies.empty() &&
                 (field.at("layout") == "padded" ||
                  (entry.device_kind == DP_CUDA &&
                   field.at("layout") == "candidates")) &&
                 state.is_array() &&
                 (!field.contains("constants") || !state.empty()),
             "Invalid installed function for " + id);
      for (const auto& item : state) {
        const auto kind = device_kind(text(item.at("device")), id);
        verify(kind == DP_CPU || kind == entry.device_kind,
               "Invalid operator constant device.");
        constant(item, false);
      }
    } else {
      const std::string record = "data/deepmd/programs/" + id + ".pt2";
      source.program = record;
      verify(!field.contains("constants") && field.at("program") == record &&
                 reader.hasRecord(record),
             "Missing or invalid program member for " + id);
      verify(size && reader.getRecordSize(record) == uint64_t(size),
             "Invalid program size: " + record);
    }
    source.torch_version = text(field.at("torch_version"));
    if (selected || domain || field.at("layout") == "candidates") {
      entry.edge_count = extent(field.at("edge_count"));
      if (selected) {
        entry.layout = DP_SELECTED;
        selected_slots(entry, field.at("neighbor_slots"), info);
      } else {
        entry.layout = domain ? DP_DOMAIN : DP_CANDIDATES;
      }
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
    if (field.contains("remote_sources")) {
      verify(domain && entry.boundary == DP_OPEN &&
                 field.at("remote_sources") == true,
             "Remote sources require an open domain entry.");
    }
    auto& range = limits.emplace_back();
    if (entry.boundary == DP_PERIODIC) {
      range = periodic;
    }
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
    entry.slot_count = extent(field.at("slot_count"));
    entry.frame_min = entry.frame_count ? entry.frame_count : 1;
    entry.slot_min = entry.slot_count ? entry.slot_count : (domain ? 0 : 1);
    entry.inputs = definitions(field.at("inputs"), true).data();
    entry.input_count = field.at("inputs").size();
    const bool magnetic = info.spin_scheme != nullptr;
    check_inputs(entry, magnetic, range.reciprocal());
    if (field.contains("operator")) {
      const auto arguments = 2u + (entry.boundary == DP_PERIODIC) +
                             3u * (entry.layout == DP_CANDIDATES);
      verify(argument_count(entry) == arguments + magnetic &&
                 (!magnetic || entry.device_kind == DP_CUDA),
             "Unexpected installed function input for " + id);
    }
    auto& outputs = definitions(field.at("outputs"), false);
    for (const auto& slot : outputs) {
      for (uint32_t i = 0; i < slot.rank; ++i) {
        if (std::string_view(slot.axes[i]) == "point") {
          verify(row_axis(slot) && has_grid(entry),
                 "Point outputs require a single row axis and a grid input.");
        }
      }
    }
    entry.outputs = outputs.data();
    entry.output_count = outputs.size();
    if (domain) {
      domain_outputs(entry, outputs, field.at("exchange"));
    }
    return entry;
  }

  DP_ProgramInfo describe() {
    verify(manifest.size() == 6u + manifest.contains("bounded_neighbors") +
                                  manifest.contains("independent_points") +
                                  manifest.contains("supports_partial_pbc") +
                                  manifest.contains("spin_scheme") +
                                  manifest.contains("virtual_scale") +
                                  manifest.contains("citations") +
                                  manifest.contains("periodic") +
                                  manifest.contains("compression") +
                                  manifest.contains("output_kind") +
                                  manifest.contains("intensive") +
                                  manifest.contains("selected_types"),
           "Unexpected deployment manifest fields.");
    for (const auto* flag :
         {"bounded_neighbors", "independent_points", "supports_partial_pbc"}) {
      verify(!manifest.contains(flag) || manifest.at(flag).is_boolean(),
             std::string("Expected a boolean for ") + flag);
    }
    verify(manifest.at("revision").is_number_unsigned() &&
               manifest.at("revision") == 2,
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
    if (manifest.contains("intensive")) {
      verify(manifest.at("intensive").is_boolean() &&
                 manifest.contains("output_kind") &&
                 manifest.at("output_kind") == "property",
             "Expected a boolean intensive flag for a property output.");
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
        read_method(method, periodic);
      }
    }
    info.spin_scheme = optional_text(manifest, "spin_scheme");
    if (manifest.contains("virtual_scale") &&
        !manifest.at("virtual_scale").is_null()) {
      info.virtual_scale =
          values(manifest, "virtual_scale", info.type_count, DP_FLOAT64);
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
      auto entry = describe(field, info);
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

}  // namespace deepmd::runtime

DP_Program::DP_Program(const char* path)
    : archive(std::make_shared<deepmd::runtime::Archive>(path)),
      info(archive->describe()) {}

const DP_EntryInfo* DP_Program::single_domain(
    const DP_EntryInfo& candidate) const {
  if (candidate.device_kind != DP_CUDA || candidate.frame_count > 1 ||
      candidate.slot_count || candidate.edge_count ||
      !source(candidate).operation.empty() || limits(candidate).reciprocal()) {
    return nullptr;
  }

  // A distributed host binds in declaration order. A request for fewer
  // outputs could use an earlier domain even if only a later one matches
  // the full signature. Never skip a domain on the requested boundary.
  const auto* end = info.entries + info.entry_count;
  const auto* domain = std::find_if(info.entries, end, [&](const auto& entry) {
    return entry.layout == DP_DOMAIN && entry.boundary == candidate.boundary;
  });
  if (domain == end || domain->slot_count || domain->edge_count) {
    return nullptr;
  }

  // The archive has one device and task. Compare the full ordered signatures,
  // including defaults, masks and precision. Domain programs cannot enforce
  // limits on the size of a complete molecule.
  const auto& records = archive->manifest.at("entries");
  const auto& frame = records.at(&candidate - info.entries);
  const auto& part = records.at(domain - info.entries);
  const auto& computation = source(*domain);
  const auto& ops = computation.dependencies;
  if (std::find(ops.begin(), ops.end(), "dpa4_channel_projection") ==
          ops.end() ||
      computation.torch_version != source(candidate).torch_version ||
      part.contains("remote_sources") || limits(*domain).restricted_size() ||
      limits(candidate).restricted_size() ||
      frame.at("inputs") != part.at("inputs") ||
      frame.at("outputs") != part.at("outputs")) {
    return nullptr;
  }
  return domain;
}

const deepmd::runtime::FrameLimits& DP_Program::limits(
    const DP_EntryInfo& entry) const {
  return archive->limits[&entry - info.entries];
}

const deepmd::runtime::EntrySource& DP_Program::source(
    const DP_EntryInfo& entry) const {
  return archive->sources[&entry - info.entries];
}

std::vector<at::Tensor> DP_Program::constants(const DP_EntryInfo& entry,
                                              c10::Device device) const {
  return archive->load_constants(&entry - info.entries, device);
}

void DP_Program::extract(const std::string& name,
                         const std::string& path) const {
  auto& reader = archive->reader;
  std::lock_guard<std::mutex> lock(archive->extraction);
  std::ofstream out;
  out.exceptions(std::ios::badbit | std::ios::failbit);
  out.open(path, std::ios::binary);
  const auto size = reader.getRecordSize(name);
  std::vector<char> buffer(std::min<size_t>(size, 1 << 20));
  auto chunks = reader.createChunkReaderIter(name, size, buffer.size());
  for (size_t remaining = size; remaining > 0;) {
    const auto count = chunks.next(buffer.data());
    deepmd::verify(count && count <= remaining, "Incomplete program: " + name);
    out.write(buffer.data(), count);
    remaining -= count;
  }
  out.close();
}
