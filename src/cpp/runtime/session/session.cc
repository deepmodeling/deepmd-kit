// SPDX-License-Identifier: LGPL-3.0-or-later
#include "runtime/session/session.h"

#include <ATen/ops/arange.h>
#include <ATen/ops/isfinite.h>
#include <ATen/ops/linalg_det.h>
#include <ATen/ops/ones.h>
#include <ATen/ops/where.h>
#include <c10/core/InferenceMode.h>
#include <c10/util/strides.h>

#include <algorithm>
#include <charconv>
#include <numeric>
#include <optional>
#include <string_view>

#include "runtime/exchange/domain.h"
#include "runtime/session/layout.h"
#include "runtime/storage/views.h"

namespace {
using deepmd::Failure;
using deepmd::require;
using deepmd::runtime::borrow;
using deepmd::runtime::row_axis;
using deepmd::runtime::scalar_type;
using deepmd::runtime::Span;
using deepmd::runtime::Transfer;
using deepmd::runtime::validate;
using deepmd::runtime::view;

struct Arrays {
  c10::Device device;
  std::vector<Span> spans;

  at::Tensor read(const DP_View& input, const char* name, bool host = false) {
    spans.push_back(validate(input, name));
    // ATen's borrowing API takes a mutable pointer. All entry inputs are
    // read-only, including tensors with broadcast strides.
    return borrow(const_cast<void*>(input.data), input.layout,
                  host ? c10::Device(c10::kCPU) : device);
  }

  at::Tensor write(const DP_Buffer* buffer,
                   const char* name,
                   int32_t dtype,
                   at::IntArrayRef shape) {
    if (!buffer) {
      return {};
    }
    auto span = validate(*buffer, name);
    for (const auto& used : spans) {
      require(!span.overlaps(used), "Output storage overlaps another array.");
    }
    spans.push_back(span);
    auto tensor = borrow(buffer->data, buffer->layout, device);
    if (buffer->layout.dtype != dtype || tensor.sizes() != shape) {
      throw Failure(
          DP_INVALID_ARGUMENT,
          std::string("Unexpected output shape or dtype for ") + name);
    }
    return tensor;
  }
};

void check_extent(int64_t size,
                  int64_t fixed,
                  int64_t minimum,
                  const char* name) {
  if (size < minimum || (fixed && size != fixed)) {
    throw Failure(DP_INVALID_ARGUMENT, std::string("Entry does not accept ") +
                                           std::to_string(size) + " " + name +
                                           ".");
  }
}

at::Tensor index_vector(Arrays& arrays,
                        const DP_View& input,
                        const char* name) {
  auto value = arrays.read(input, name);
  if (value.scalar_type() != at::kLong || value.dim() != 1) {
    throw Failure(DP_INVALID_ARGUMENT,
                  std::string("Expected an int64 vector: ") + name);
  }
  return value.contiguous();
}

// A generated program receives equal-width frames. Packed inputs only acquire
// padding inside the call. row_map maps each original row into that layout,
// including the indices used by external candidates.
struct Batch {
  int64_t frames;
  int64_t atoms;
  at::Tensor boundaries;
  at::Tensor row_map;

  int64_t begin(int64_t frame) const {
    return boundaries.defined() ? boundaries.const_data_ptr<int64_t>()[frame]
                                : frame * atoms;
  }

  Batch(Arrays& arrays, const DP_View* offsets, const at::Tensor& positions) {
    if (!offsets) {
      require(positions.dim() == 3 && positions.size(2) == 3,
              "Expected positions with shape (F,S,3) or (S,3).");
      frames = positions.size(0);
      atoms = positions.size(1);
      return;
    }
    require(positions.dim() == 2 && positions.size(1) == 3,
            "Expected packed positions with shape (C,3).");
    boundaries = index_vector(arrays, *offsets, "slot_offsets");
    frames = boundaries.numel() - 1;
    require(frames > 0 && begin(0) == 0 && begin(frames) == positions.size(0),
            "Frame offsets must span all atom slots.");
    atoms = 0;
    for (int64_t f = 0; f < frames; ++f) {
      require(begin(f + 1) > begin(f) && begin(f + 1) <= positions.size(0),
              "Frame offsets must be strictly increasing.");
      atoms = std::max(atoms, begin(f + 1) - begin(f));
    }
    require(frames <= INT64_MAX / atoms / 3 / positions.element_size(),
            "Padded position storage overflows.");
    row_map = boundaries.new_empty({positions.size(0)});
    auto* mapping = row_map.mutable_data_ptr<int64_t>();
    for (int64_t f = 0; f < frames; ++f) {
      std::iota(mapping + begin(f), mapping + begin(f + 1), f * atoms);
    }
  }

  at::Tensor padded(const at::Tensor& value, int64_t fill) const {
    if (!row_map.defined()) {
      return value;
    }
    auto shape = value.sizes().vec();
    shape[0] = frames * atoms;
    auto padded = value.new_full(shape, fill);
    padded.index_copy_(0, row_map, value);
    return padded.unflatten(0, {frames, atoms});
  }

  at::Tensor original_rows(const at::Tensor& padded, int64_t axis) const {
    // Join frame and atom axes without changing the order of components
    // preceding the rows, e.g. (F,3,S,3) becomes (3,sum(S_f),3).
    return padded.movedim(0, axis)
        .flatten(axis, axis + 1)
        .index_select(axis, row_map);
  }

  std::vector<int64_t> shape(const DP_Quantity& quantity) const {
    std::vector<int64_t> result{frames};
    for (uint32_t i = 0; i < quantity.rank; ++i) {
      const std::string_view axis(quantity.axes[i]);
      if (axis == "atom") {
        result.push_back(atoms);
      } else if (axis == "xyz") {
        result.push_back(3);
      } else {
        int64_t channels;
        const auto parsed =
            std::from_chars(axis.data(), axis.data() + axis.size(), channels);
        if (parsed.ec != std::errc{}) {
          throw Failure(
              DP_UNSUPPORTED,
              std::string("Unsupported output axis: ") + quantity.axes[i]);
        }
        result.push_back(channels);
      }
    }
    return result;
  }
};

struct Candidates {
  at::Tensor offsets;
  at::Tensor source;
  at::Tensor shifts;

  Candidates(Arrays& arrays,
             const Batch& batch,
             const DP_EntryInfo& entry,
             const DP_Neighbors& input,
             const DP_Partition* domain)
      : offsets(index_vector(arrays, input.offsets, "offsets")),
        source(index_vector(arrays, input.source, "source")),
        shifts(arrays.read(input.image_shifts, "image_shifts")) {
    const auto slots = domain ? domain->owned_count : batch.begin(batch.frames);
    const auto edges = source.numel();
    check_extent(edges, entry.edge_count, 0, "candidate edges");
    require(shifts.scalar_type() == at::kLong &&
                shifts.sizes() == at::IntArrayRef{edges, 3},
            "Expected int64 image shifts with shape (E,3).");
    require(offsets.numel() == slots + 1,
            "Expected one candidate row per slot.");
    if (source.is_cuda()) {
      // CUDA producers establish the CSR and frame membership invariants
      // before submission. Device indices remain on the producer stream.
      return;
    }
    require(entry.boundary == DP_PERIODIC || !shifts.any().item<bool>(),
            "Open boundaries require zero image shifts.");
    const auto* rows = offsets.const_data_ptr<int64_t>();
    const auto* columns = source.const_data_ptr<int64_t>();
    require(rows[0] == 0 && rows[slots] == edges,
            "Candidate offsets must span every edge.");
    for (int64_t f = 0; f < batch.frames; ++f) {
      const auto begin = batch.begin(f);
      const auto end = batch.begin(f + 1);
      const auto centers = domain ? slots : end;
      for (int64_t i = begin; i < centers; ++i) {
        require(rows[i] <= rows[i + 1] && rows[i + 1] <= edges,
                "Candidate offsets must be nondecreasing and bounded.");
      }
      for (int64_t e = rows[begin]; e < rows[centers]; ++e) {
        require(columns[e] >= begin && columns[e] < end,
                "Candidate source must belong to the center's frame.");
      }
    }
    if (batch.row_map.defined()) {
      auto padded = offsets.new_empty({batch.frames * batch.atoms + 1});
      auto* out = padded.mutable_data_ptr<int64_t>();
      for (int64_t f = 0; f < batch.frames; ++f) {
        const auto end = batch.begin(f + 1);
        auto* tail =
            std::copy(rows + batch.begin(f), rows + end, out + f * batch.atoms);
        std::fill(tail, out + (f + 1) * batch.atoms, rows[end]);
      }
      out[batch.frames * batch.atoms] = edges;
      offsets = std::move(padded);
      source = batch.row_map.index_select(0, source);
    }
  }
};

struct AtomSlots {
  at::Tensor types;
  bool may_have_padding;
  at::Tensor mask;

  // A recorded runner masks coordinates inside the graph. Only explicit
  // condition and frame-size checks need a mask before replay.
  const at::Tensor& padding() {
    if (!mask.defined()) {
      mask = types.eq(-1);
    }
    return mask;
  }

  // Select zeros before validation or arithmetic. An unused row may contain
  // non-finite values, and the caller's storage is read-only.
  at::Tensor clear_padding(const at::Tensor& values) {
    return may_have_padding ? values.masked_fill(padding().unsqueeze(-1), 0)
                            : values;
  }
};

AtomSlots read_slots(Arrays& arrays,
                     const DP_View& input,
                     const Batch& batch,
                     int64_t type_count,
                     bool domain) {
  auto types = arrays.read(input, "atom_types");
  require(types.scalar_type() == at::kLong || types.scalar_type() == at::kInt,
          "Expected int32 or int64 atom types.");
  if (batch.row_map.defined()) {
    require(types.dim() == 1 && types.size(0) == batch.row_map.numel(),
            "Expected one type per packed atom slot.");
  } else if (types.dim() == 1) {
    require(types.size(0) == batch.atoms, "Expected one type per slot.");
    types = types.expand({batch.frames, batch.atoms});
  } else {
    require(types.sizes() == at::IntArrayRef{batch.frames, batch.atoms},
            "Expected atom types with shape (F,S) or (S,).");
  }
  // Domains never contain padding. For complete CUDA frames keep the
  // selection on device, without reducing the types to a host scalar.
  bool may_have_padding = !domain;
  if (types.is_cpu() && types.numel()) {
    const auto minimum = types.min().item<int64_t>();
    require(minimum >= (domain ? 0 : -1) &&
                types.max().item<int64_t>() < type_count,
            "Atom type outside the program type map.");
    may_have_padding = minimum == -1 || batch.row_map.defined();
  }
  types = batch.padded(types.to(at::kLong), -1);
  return {types, may_have_padding, {}};
}

void check_boundary(Arrays& arrays,
                    const DP_Frames& frames,
                    int64_t count,
                    bool periodic) {
  auto pbc = arrays.read(frames.pbc, "pbc", true);
  if (pbc.dim() == 1) {
    pbc = pbc.unsqueeze(0);
  }
  require(pbc.scalar_type() == at::kBool &&
              pbc.sizes() == at::IntArrayRef{count, 3} &&
              (periodic ? pbc.all().item<bool>() : !pbc.any().item<bool>()),
          "Expected per-frame boundary flags matching the entry.");
  require(periodic == bool(frames.cell),
          "Cell presence disagrees with the entry.");
}

at::Tensor condition_values(Arrays& arrays,
                            const Batch& batch,
                            const DP_Quantity& slot,
                            const DP_Input& input) {
  auto values = arrays.read(input.values, slot.name);
  const auto shape = batch.shape(slot);
  const bool atomic = slot.rank == 2;
  const bool shared = std::string_view(slot.name) == "charge_spin";
  if (atomic && batch.row_map.defined()) {
    require(
        values.sizes() == at::IntArrayRef{batch.row_map.numel(), shape.back()},
        "Expected one condition row per packed slot.");
    values = batch.padded(values, 0);
  } else if (values.dim() == slot.rank && (batch.frames == 1 || shared)) {
    values = values.unsqueeze(0);
  }
  if (shared && values.sizes() == at::IntArrayRef{1, 2}) {
    values = values.expand(shape);
  }
  if (values.sizes() != shape ||
      values.scalar_type() != scalar_type(slot.dtype)) {
    throw Failure(DP_INVALID_ARGUMENT,
                  std::string("Invalid shape or dtype: ") + slot.name);
  }
  return values;
}

at::Tensor condition_mask(Arrays& arrays,
                          const Batch& batch,
                          const DP_Input& input,
                          bool atomic) {
  if (input.row_present) {
    require(atomic && !input.frame_present,
            "row_present requires an atomic input without frame_present.");
    auto rows = arrays.read(*input.row_present, "row_present");
    require(rows.scalar_type() == at::kBool, "Expected boolean row_present.");
    if (batch.row_map.defined()) {
      require(rows.sizes() == at::IntArrayRef{batch.row_map.numel()},
              "Expected one row_present flag per packed slot.");
      return batch.padded(rows, 0);
    }
    if (batch.frames == 1 && rows.dim() == 1) {
      rows = rows.unsqueeze(0);
    }
    require(rows.sizes() == at::IntArrayRef{batch.frames, batch.atoms},
            "Expected one row_present flag per slot.");
    return rows;
  }
  if (input.frame_present) {
    auto present = arrays.read(*input.frame_present, "frame_present");
    require(present.scalar_type() == at::kBool &&
                present.sizes() == at::IntArrayRef{batch.frames},
            "Expected one boolean frame_present flag per frame.");
    return atomic ? present.unsqueeze(1) : present;
  }
  return {};
}

at::Tensor condition(Arrays& arrays,
                     const Batch& batch,
                     const DP_Quantity& slot,
                     const DP_Input* input,
                     const at::Tensor& fallback,
                     AtomSlots& slots) {
  if (!input && slot.fixed_values) {
    return {};
  }
  at::Tensor defaults;
  if (fallback.defined() &&
      (!input || input->frame_present || slot.fixed_values)) {
    defaults = fallback.expand(batch.shape(slot));
  }
  if (!input) {
    if (!defaults.defined()) {
      throw Failure(DP_INVALID_ARGUMENT,
                    std::string("Missing condition: ") + slot.name);
    }
    return defaults;
  }
  auto values = condition_values(arrays, batch, slot, *input);
  const bool atomic = slot.rank == 2;
  auto present = condition_mask(arrays, batch, *input, atomic);
  if (atomic) {
    if (present.defined() && batch.atoms) {
      if (slots.may_have_padding) {
        present = present.logical_or(slots.padding());
      }
      require(present.all().item<bool>(),
              "Missing per-atom condition on an occupied slot.");
    }
    values = slots.clear_padding(values);
  } else if (present.defined()) {
    if (defaults.defined()) {
      values = at::where(present.unsqueeze(1), values, defaults);
    } else {
      require(present.all().item<bool>(), "Missing required frame condition.");
    }
  }
  if (slot.fixed_values) {
    require(values.equal(defaults),
            "The charge or multiplicity differs from the fixed state.");
  } else if (slot.index_ranges && values.is_cuda()) {
    // Reject an invalid embedding index before the runner can dereference it.
    // Only this acceptance decision crosses the device boundary.
    auto valid = [&](int64_t column) {
      const auto states = values.select(1, column);
      const auto& range = slot.index_ranges[column];
      return states.ge(range.begin).logical_and_(states.lt(range.end));
    };
    require(valid(0).logical_and_(valid(1)).all().item<bool>(),
            "Charge or multiplicity outside the embedding table.");
  } else if (slot.index_ranges) {
    const auto states = values.accessor<int64_t, 2>();
    for (int64_t i = 0; i < batch.frames; ++i) {
      require(deepmd::runtime::in_range(states[i][0], slot.index_ranges[0]) &&
                  deepmd::runtime::in_range(states[i][1], slot.index_ranges[1]),
              "Charge or multiplicity outside the embedding table.");
    }
  } else if (values.is_cpu()) {
    require(at::isfinite(values).all().item<bool>(),
            "Expected finite condition values.");
  }
  return values;
}

void append_conditions(Arrays& arrays,
                       const Batch& batch,
                       const DP_Session& session,
                       const DP_Call& call,
                       AtomSlots& slots,
                       std::vector<at::Tensor>& arguments) {
  const auto& entry = session.entry;
  const auto& frames = call.frames;
  const size_t first = arguments.size();
  require(frames.input_count <= entry.input_count - first &&
              (!frames.input_count || frames.inputs),
          "Unexpected number of named inputs.");
  if (first == entry.input_count) {
    return;
  }
  size_t matched = 0;
  for (size_t i = first; i < entry.input_count; ++i) {
    const auto& slot = entry.inputs[i];
    const DP_Input* input = nullptr;
    for (size_t j = 0; j < frames.input_count; ++j) {
      const auto& item = frames.inputs[j];
      require(item.name && *item.name, "Missing input name.");
      if (std::string_view(item.name) == slot.name) {
        require(!input, "Duplicate named condition.");
        input = &item;
        ++matched;
      }
    }
    if (std::string_view(slot.name) == "first_atom_type") {
      // Only a complete frame without explicit IDs retains the original
      // slot order. In that order a leading vacancy uses type zero.
      if (!input && !call.neighbors->stable_ids) {
        arguments.push_back(slots.types.narrow(1, 0, 1).clamp_min(0));
        continue;
      }
      require(input && !input->frame_present && !input->row_present,
              "Provide first_atom_type for every original physical frame.");
      auto values = condition_values(arrays, batch, slot, *input);
      const auto count = static_cast<int64_t>(session.program.info.type_count);
      require(values.ge(0).logical_and_(values.lt(count)).all().item<bool>(),
              "first_atom_type outside the program type map.");
      arguments.push_back(std::move(values));
      continue;
    }
    auto values = condition(arrays, batch, slot, input,
                            session.condition_defaults[i], slots);
    // A fixed electronic state constrains the call but has no dynamic slot.
    if (!slot.fixed_values) {
      arguments.push_back(std::move(values));
    }
  }
  require(matched == frames.input_count, "Unknown named condition.");
}

at::Tensor stable_ids(Arrays& arrays,
                      const Batch& batch,
                      const DP_View* input,
                      const at::Tensor& types) {
  if (!input) {
    return at::arange(batch.atoms, types.options())
        .expand({batch.frames, batch.atoms});
  }
  auto ids = arrays.read(*input, "stable_ids");
  require(ids.scalar_type() == at::kLong, "Expected int64 stable atom IDs.");
  if (batch.row_map.defined()) {
    require(ids.sizes() == at::IntArrayRef{batch.row_map.numel()},
            "Expected one stable ID per packed slot.");
    return batch.padded(ids, -1);
  }
  if (ids.sizes() == at::IntArrayRef{batch.atoms}) {
    ids = ids.expand({batch.frames, batch.atoms});
  }
  require(ids.sizes() == types.sizes(), "Expected one stable ID per slot.");
  return ids;
}

struct Inputs {
  Batch batch;
  std::vector<at::Tensor> arguments;

  Inputs(Arrays& arrays,
         const DP_Session& session,
         const DP_Call& call,
         at::Tensor positions)
      : batch(arrays, call.frames.slot_offsets, positions) {
    const auto& frames = call.frames;
    const auto& entry = session.entry;
    check_extent(batch.frames, entry.frame_count, entry.frame_min, "frames");
    if (call.partition) {
      const auto& domain = *call.partition;
      require(domain.rank >= 0 && domain.rank < domain.size &&
                  domain.owned_count >= 0 && domain.owned_count <= batch.atoms,
              "Invalid spatial domain rank or owned row count.");
    }
    check_extent(batch.atoms, entry.atom_count, entry.atom_min, "atom slots");
    check_boundary(arrays, frames, batch.frames, entry.boundary == DP_PERIODIC);
    const auto precision = scalar_type(entry.inputs[0].dtype);
    require(positions.scalar_type() == precision,
            "Expected positions in the entry precision.");
    auto slots =
        read_slots(arrays, frames.atom_types, batch,
                   session.program.info.type_count, call.partition != nullptr);
    positions = batch.padded(positions, 0);
    if (!session.runner.captures_positions(positions)) {
      positions = slots.clear_padding(positions);
    }
    require(positions.is_cuda() || at::isfinite(positions).all().item<bool>(),
            "Expected finite positions on occupied atom slots.");
    arguments.reserve(entry.input_count);
    arguments.push_back(std::move(positions));
    arguments.push_back(slots.types);
    const auto& limits = session.program.limits(entry);
    if (limits.min_atoms || batch.atoms > limits.max_atoms) {
      // Packed rows and vacant input slots both use the same padding mask.
      bool valid;
      if (slots.may_have_padding) {
        const auto padding = slots.padding().sum(1);
        valid = padding.ge(batch.atoms - limits.max_atoms)
                    .logical_and_(padding.le(batch.atoms - limits.min_atoms))
                    .all()
                    .item<bool>();
      } else {
        valid =
            batch.atoms >= limits.min_atoms && batch.atoms <= limits.max_atoms;
      }
      require(valid, "Real atom count outside the entry's frame limits.");
    }
    if (frames.cell) {
      const bool pinned =
          session.device.is_cuda() && frames.cell->layout.device.kind == DP_CPU;
      auto cell = arrays.read(*frames.cell, "cell", pinned);
      if (pinned) {
        require(cell.is_contiguous() && cell.is_pinned(),
                "A CUDA entry requires a device cell or contiguous pinned host "
                "cell.");
        cell = cell.to(session.device, cell.scalar_type(), true);
      }
      if (cell.dim() == 2) {
        cell = cell.unsqueeze(0);
      }
      require(cell.scalar_type() == precision &&
                  cell.sizes() == at::IntArrayRef{batch.frames, 3, 3},
              "Expected one cell per frame in the entry precision.");
      if (cell.is_cpu()) {
        const auto determinant = at::linalg_det(cell);
        require(at::isfinite(determinant).all().item<bool>() &&
                    determinant.ne(0).all().item<bool>(),
                "Periodic cells must have finite, nonzero volume.");
      }
      arguments.push_back(std::move(cell));
    }
    if (call.neighbors) {
      Candidates edges(arrays, batch, entry, *call.neighbors, call.partition);
      arguments.push_back(std::move(edges.offsets));
      arguments.push_back(std::move(edges.source));
      arguments.push_back(std::move(edges.shifts));
      if (arguments.size() < entry.input_count &&
          std::string_view(entry.inputs[arguments.size()].name) ==
              "stable_ids") {
        require(!call.partition || call.neighbors->stable_ids,
                "A partitioned ranked neighborhood requires stable atom IDs.");
        arguments.push_back(stable_ids(
            arrays, batch, call.neighbors->stable_ids, arguments[1]));
      } else {
        require(!call.neighbors->stable_ids,
                "The selected entry does not use stable atom IDs.");
      }
    }
    append_conditions(arrays, batch, session, call, slots, arguments);
    // Generated programs check exact row-major strides, including on empty
    // and singleton axes where ATen permits other contiguous layouts.
    for (auto& value : arguments) {
      const auto strides = c10::contiguous_strides(value.sizes());
      if (value.strides() != strides) {
        value = value.is_contiguous() ? value.as_strided(value.sizes(), strides)
                                      : value.contiguous();
      }
    }
  }
};

struct Destination {
  size_t index;
  size_t mask;
  size_t contributors;
  std::optional<int64_t> axis;
  std::vector<int64_t> shape;
  std::vector<int64_t> rows;
  at::Tensor values;
  at::Tensor valid;
};

std::vector<Destination> destinations(const DP_Call& call,
                                      const DP_EntryInfo& entry,
                                      const Batch& batch,
                                      Arrays& arrays) {
  require((call.output_count ? call.outputs != nullptr
                             : call.partition != nullptr) &&
              call.output_count <= entry.output_count,
          "Expected a subset of the entry outputs.");
  std::vector<Destination> result;
  const size_t first_contributor =
      entry.output_count +
      std::count_if(
          entry.outputs, entry.outputs + entry.output_count,
          [](const auto& output) { return output.validity != nullptr; });
  for (size_t i = 0; i < call.output_count; ++i) {
    const auto& output = call.outputs[i];
    require(output.name && *output.name, "Missing output name.");
    const std::string_view name(output.name);
    size_t index = 0;
    size_t mask = entry.output_count;
    size_t contributors = first_contributor;
    while (index < entry.output_count && entry.outputs[index].name != name) {
      mask += entry.outputs[index].validity != nullptr;
      contributors += entry.outputs[index].contributors != nullptr;
      ++index;
    }
    if (index == entry.output_count) {
      throw Failure(DP_UNSUPPORTED,
                    std::string("Unknown output: ") + output.name);
    }
    for (const auto& item : result) {
      require(item.index != index, "Duplicate output request.");
    }
    const auto& spec = entry.outputs[index];
    auto shape = batch.shape(spec);
    const auto axis = row_axis(spec);
    std::vector<int64_t> rows{batch.frames};
    if (axis) {
      const auto count =
          call.partition ? call.partition->owned_count : batch.atoms;
      shape[1 + *axis] = count;
      rows.push_back(count);
    }
    auto& target = result.emplace_back(
        Destination{index, mask, contributors, axis, shape, rows, {}, {}});
    if (axis && batch.row_map.defined()) {
      shape.erase(shape.begin());
      shape[*axis] = batch.row_map.numel();
      rows = {batch.row_map.numel()};
    }
    target.values =
        arrays.write(output.values_buffer, output.name, spec.dtype, shape);
    target.valid =
        arrays.write(output.valid_buffer, output.name, DP_BOOL, rows);
  }
  return result;
}

at::Tensor managed(at::Tensor value, const std::vector<at::Tensor>& arguments) {
  // An exported function may return an input or a view of one. Borrowing
  // ends at production, even if the caller retains the result.
  for (const auto& argument : arguments) {
    if (value.is_alias_of(argument)) {
      return value.clone(at::MemoryFormat::Contiguous);
    }
  }
  return value.contiguous();
}

struct Pending {
  std::vector<Destination> targets;
  std::vector<Transfer> transfers;
  std::unique_ptr<DP_Result> result;
};

// The local program produces additive frame shares, direct owned rows or
// contributions at both endpoints. Even a domain with no centers exchanges
// its zero shares, including when it is a relay for another domain.
void prepare_domain(const DP_Partition& domain,
                    const DP_Session& session,
                    const Batch& batch,
                    std::vector<at::Tensor>& values,
                    std::vector<Transfer>& transfers) {
  const auto& entry = session.entry;
  const auto device = session.device;
  const auto owned = domain.owned_count;
  size_t mask = entry.output_count;
  for (size_t i = 0; i < entry.output_count; ++i) {
    const auto& spec = entry.outputs[i];
    const auto operation = entry.exchange[i];
    auto shape = batch.shape(spec);
    const auto rows = operation == DP_ADD_TO_OWNERS ? batch.atoms : owned;
    if (row_axis(spec)) {
      shape[1] = rows;
    }
    const auto type = scalar_type(spec.dtype);
    auto& value = values.at(i);
    if (value.device() != device || value.scalar_type() != type ||
        value.sizes() != shape) {
      throw Failure(DP_INVALID_PROGRAM,
                    std::string("Invalid domain output: ") + spec.name);
    }
    if (spec.validity) {
      auto& valid = values.at(mask++);
      if (valid.device() != device || valid.scalar_type() != at::kBool ||
          valid.sizes() != at::IntArrayRef{1, rows}) {
        throw Failure(DP_INVALID_PROGRAM,
                      std::string("Invalid domain mask: ") + spec.name);
      }
      valid = valid.narrow(1, 0, owned);
    }
    deepmd::runtime::schedule(transfers, domain, operation, spec.dtype, value);
  }
}

Pending prepare(const DP_Session& session,
                const DP_Call& call,
                deepmd::runtime::Exchange& exchange) {
  const auto& entry = session.entry;
  const auto device = session.device;
  require(device.is_cuda() || !call.stream,
          "CPU calls do not take a device stream.");
  require((entry.layout == DP_DOMAIN) == bool(call.partition),
          "Partition presence disagrees with the selected entry.");
  require((entry.layout != DP_PADDED) == bool(call.neighbors),
          "Neighbor list presence disagrees with the selected entry.");
  require(call.frames.positions && !call.frames.point_offsets,
          "Expected positions without query points.");
  require(!call.frames.slot_offsets || entry.layout == DP_CANDIDATES,
          "Packed slots require complete candidate frames.");
  Arrays arrays{device, {}};
  auto positions = arrays.read(*call.frames.positions, "positions");
  if (!call.frames.slot_offsets && positions.dim() == 2) {
    positions = positions.unsqueeze(0);
  }
  Inputs inputs(arrays, session, call, positions);
  auto targets = destinations(call, entry, inputs.batch, arrays);
  auto predictions = exchange.run(session, inputs.arguments);
  std::vector<Transfer> transfers;
  if (call.partition) {
    prepare_domain(*call.partition, session, inputs.batch, predictions,
                   transfers);
  }
  auto result =
      std::make_unique<DP_Result>(DP_Result{session.program, {}, {}, {}});
  result->outputs.reserve(targets.size());
  for (const auto& target : targets) {
    const auto& spec = entry.outputs[target.index];
    auto value = predictions.at(target.index);
    if (value.device() != device || value.sizes() != target.shape ||
        value.scalar_type() != scalar_type(spec.dtype)) {
      throw Failure(DP_INVALID_PROGRAM,
                    std::string("Invalid output: ") + spec.name);
    }
    at::Tensor valid;
    if (spec.validity) {
      valid = predictions.at(target.mask);
      if (valid.device() != device || valid.scalar_type() != at::kBool ||
          valid.sizes() != target.rows) {
        throw Failure(DP_INVALID_PROGRAM,
                      std::string("Invalid mask: ") + spec.validity);
      }
      valid = managed(valid, inputs.arguments);
    } else if (target.axis) {
      valid = call.partition
                  ? at::ones(target.rows, at::device(device).dtype(at::kBool))
                  : inputs.arguments[1].ge(0);
    }
    if (target.axis && inputs.batch.row_map.defined()) {
      value = inputs.batch.original_rows(value, *target.axis);
      valid = inputs.batch.original_rows(valid, 0);
    }
    at::Tensor contributors;
    if (spec.contributors) {
      contributors = predictions.at(target.contributors);
      if (contributors.device() != device ||
          contributors.scalar_type() != at::kBool ||
          contributors.sizes() != inputs.arguments[1].sizes()) {
        throw Failure(DP_INVALID_PROGRAM,
                      std::string("Invalid contributors: ") + spec.name);
      }
      contributors = inputs.batch.row_map.defined()
                         ? inputs.batch.original_rows(contributors, 0)
                         : managed(contributors, inputs.arguments);
    }
    result->outputs.push_back(
        {spec,
         target.values.defined() ? value : managed(value, inputs.arguments),
         valid,
         {},
         contributors,
         {}});
  }

  return {std::move(targets), std::move(transfers), std::move(result)};
}

}  // namespace

namespace deepmd::runtime {

Tensors Runner::run(const Tensors& arguments, void* stream) const {
  if (!captures_positions(arguments[0])) {
    return compute(arguments, stream);
  }
  // Record the selection together with the first use of the coordinates.
  // Each replay reads the new slot types, including after atom migration.
  auto inputs = arguments;
  AtomSlots slots{inputs[1], true, {}};
  inputs[0] = slots.clear_padding(inputs[0]);
  return compute(inputs, stream);
}

}  // namespace deepmd::runtime

std::unique_ptr<DP_Result> DP_Session::evaluate(const DP_Call& call,
                                                void* stream) {
  c10::InferenceMode guard;
  const DP_Stream producer{{DP_CUDA, device.index()}, stream};
  deepmd::runtime::Exchange exchange(call.partition,
                                     device.is_cuda() ? &producer : nullptr);
  auto pending =
      exchange.prepare([&] { return prepare(*this, call, exchange); });
  exchange.finish(pending.transfers);
  auto& targets = pending.targets;
  auto result = std::move(pending.result);
  // Commit only after validating the entire request and every produced value.
  for (size_t i = 0; i < targets.size(); ++i) {
    auto& output = result->outputs[i];
    const auto& target = targets[i];
    if (target.values.defined()) {
      output.values = target.values.copy_(output.values);
    }
    if (target.valid.defined()) {
      output.valid = output.valid.defined() ? target.valid.copy_(output.valid)
                                            : target.valid.fill_(true);
    }
    if (output.valid.defined()) {
      output.valid_view = view(output.valid, DP_BOOL);
    }
    if (output.contributors.defined()) {
      output.contributor_view = view(output.contributors, DP_BOOL);
    }
  }
  return result;
}

DP_OutputView DP_Result::get_output(const char* name) const {
  for (const auto& output : outputs) {
    if (std::string_view(output.definition.name) == name) {
      return {
          output.definition,
          view(output.values, output.definition.dtype),
          output.valid.defined() ? &output.valid_view : nullptr,
          nullptr,
          output.contributors.defined() ? &output.contributor_view : nullptr,
          output.definition.distribution};
    }
  }
  throw Failure(DP_NOT_REQUESTED,
                std::string("Output was not requested: ") + name);
}
