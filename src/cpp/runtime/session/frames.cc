// SPDX-License-Identifier: LGPL-3.0-or-later
#include "runtime/session/frames.h"

#include <ATen/ops/arange.h>
#include <ATen/ops/isfinite.h>
#include <ATen/ops/where.h>
#include <c10/util/Exception.h>
#include <c10/util/strides.h>

#include <charconv>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <string_view>

#include "ops/graph/lattice.h"
#include "ops/long_range/mesh_size.h"
#include "runtime/session/session.h"
#include "runtime/storage/atom_slots.h"
#include "runtime/storage/streams.h"
#include "runtime/storage/views.h"

namespace deepmd::runtime {

namespace {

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
  return value;
}

struct NeighborRows {
  at::Tensor offsets;
  at::Tensor source;
  at::Tensor shifts;

  NeighborRows(Arrays& arrays,
               const Batch& batch,
               const DP_EntryInfo& entry,
               const DP_Neighbors& input,
               const DP_Partition* domain,
               const at::Tensor& types)
      : offsets(index_vector(arrays, input.offsets, "offsets").contiguous()),
        source(index_vector(arrays, input.source, "source").contiguous()),
        shifts(arrays.read(input.image_shifts, "image_shifts")) {
    const auto slots = domain ? domain->owned_count : batch.begin(batch.frames);
    const auto edges = source.numel();
    check_extent(edges, entry.edge_count, 0, "neighbor records");
    require(shifts.scalar_type() == at::kLong &&
                shifts.sizes() == at::IntArrayRef{edges, 3},
            "Expected int64 image shifts with shape (E,3).");
    require(offsets.numel() == slots + 1,
            "Expected one neighbor row per center.");
    int64_t width = 0;
    if (entry.layout == DP_SELECTED) {
      width = std::accumulate(entry.neighbor_slots,
                              entry.neighbor_slots + entry.neighbor_slot_count,
                              int64_t{0});
      constexpr int64_t max_records = INT64_MAX / (3 * sizeof(int64_t));
      require(width <= max_records / (batch.frames * batch.atoms),
              "Padded image shift storage overflows.");
      require(edges == slots * width,
              "Expected one record per selected neighbor slot.");
    }
    if (source.is_cuda()) {
      // CUDA producers establish row, occupancy and frame membership
      // invariants before submission. Indices stay on the producer stream.
      return;
    }
    require(entry.boundary == DP_PERIODIC || !shifts.any().item<bool>(),
            "Open boundaries require zero image shifts.");
    const auto* rows = offsets.const_data_ptr<int64_t>();
    const auto* columns = source.const_data_ptr<int64_t>();
    require(rows[0] == 0 && rows[slots] == edges,
            "Neighbor offsets must span every record.");
    if (width) {
      selected(batch, entry, types, width);
      return;
    }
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

  void selected(const Batch& batch,
                const DP_EntryInfo& entry,
                const at::Tensor& types,
                int64_t width) {
    const auto* rows = offsets.const_data_ptr<int64_t>();
    const auto* columns = source.const_data_ptr<int64_t>();
    const auto images = shifts.accessor<int64_t, 2>();
    const auto species = types.accessor<int64_t, 2>();
    auto check_row = [&](int64_t f, int64_t begin, int64_t end, int64_t i) {
      require(rows[i + 1] == (i + 1) * width,
              "Each selected row must have the declared slot width.");
      auto edge = rows[i];
      for (size_t t = 0; t < entry.neighbor_slot_count; ++t) {
        const auto stop = edge + entry.neighbor_slots[t];
        for (; edge < stop; ++edge) {
          const auto j = columns[edge];
          if (j == -1) {
            require(!images[edge][0] && !images[edge][1] && !images[edge][2],
                    "Empty neighbor slots require zero image shifts.");
            continue;
          }
          require(j >= begin && j < end,
                  "Selected source must belong to the center's frame.");
          const auto type = species[f][j - begin];
          require(species[f][i - begin] >= 0 && type >= 0,
                  "Selected neighbors require occupied endpoints.");
          require(
              entry.neighbor_slot_count == 1 || type == static_cast<int64_t>(t),
              "Selected source lies in the wrong type segment.");
        }
      }
    };
    for (int64_t f = 0; f < batch.frames; ++f) {
      const auto begin = batch.begin(f);
      const auto end = batch.begin(f + 1);
      for (int64_t i = begin; i < end; ++i) {
        check_row(f, begin, end, i);
      }
    }
    if (!batch.row_map.defined()) {
      return;
    }
    // Translate validated absolute indices only. Each additional padded
    // center contributes a full row of holes, preserving physical columns.
    const auto* mapping = batch.row_map.const_data_ptr<int64_t>();
    auto mapped = source.new_full({batch.frames * batch.atoms * width}, -1);
    auto* out = mapped.mutable_data_ptr<int64_t>();
    for (int64_t i = 0; i < batch.row_map.numel(); ++i) {
      auto* row = out + mapping[i] * width;
      for (int64_t e = rows[i]; e < rows[i + 1]; ++e) {
        if (columns[e] != -1) {
          row[e - rows[i]] = mapping[columns[e]];
        }
      }
    }
    source = std::move(mapped);
    shifts = batch.padded(shifts.reshape({-1, width, 3}), 0).view({-1, 3});
    offsets = at::arange(batch.frames * batch.atoms + 1, offsets.options())
                  .mul_(width);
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
  if (batch.slot_offsets.defined()) {
    require(types.dim() == 1 && types.size(0) == batch.begin(batch.frames),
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

void check_reciprocal_grids(const double* cells,
                            const FrameLimits& limits,
                            int64_t frames,
                            bool native_mesh) {
  for (const auto& mesh : limits.meshes) {
    // Generated programs batch equal shapes into a full complex128 FFT.
    // The installed NV kernel indexes each frame with int32 stencils.
    std::map<std::array<int64_t, 3>, int64_t> groups;
    for (int64_t f = 0; f < frames; ++f) {
      const auto reject = [f](const std::string& message) {
        throw Failure(DP_INVALID_ARGUMENT, "Invalid reciprocal grid at frame " +
                                               std::to_string(f) + ": " +
                                               message);
      };
      const auto capacity = native_mesh
                                ? INT32_MAX
                                : long_range::kSpectrumCapacity / mesh.channels;
      const auto shape = long_range::mesh_dimensions(
          cells + 9 * f, mesh.spacing, capacity, reject);
      if (!native_mesh && frames > 1 &&
          ++groups[shape] > capacity / shape[0] / shape[1] / shape[2]) {
        reject("The grouped PME spectrum with " +
               std::to_string(mesh.channels) +
               " channels exceeds the int64 address range.");
      }
    }
  }
  for (const auto& wave : limits.waves) {
    // Generated programs pad each frame to the largest enumerated row.
    // Fixed programs only materialize the declared integer box.
    if (wave.bounds && !long_range::wave_table_fits(*wave.bounds, frames)) {
      throw Failure(DP_INVALID_ARGUMENT,
                    "Fixed wave-vector table exceeds the int64 address range "
                    "across " +
                        std::to_string(frames) + " frames.");
    }
    for (int64_t f = 0; f < frames; ++f) {
      std::array<double, 3> required{};
      std::array<int64_t, 3> bounds{};
      bool truncated = false;
      for (int d = 0; d < 3; ++d) {
        const double length = long_range::axis_length(cells + 9 * f + 3 * d);
        const double limit = length * wave.cutoff / 6.283185307179586;
        required[d] = std::ceil(limit);
        if (wave.bounds) {
          truncated |= std::floor(limit) > (*wave.bounds)[d];
        } else if (required[d] <= long_range::kMaxExactIndex) {
          bounds[d] = static_cast<int64_t>(required[d]);
        } else {
          throw Failure(DP_INVALID_ARGUMENT,
                        "Wave-vector bound at frame " + std::to_string(f) +
                            " exceeds the exact float64 index range on axis " +
                            std::to_string(d) + ": " +
                            std::to_string(required[d]));
        }
      }
      if (!wave.bounds && !long_range::wave_table_fits(bounds, frames)) {
        throw Failure(DP_INVALID_ARGUMENT,
                      "Wave-vector table at frame " + std::to_string(f) +
                          " exceeds the int64 address range across " +
                          std::to_string(frames) + " frames.");
      }
      if (truncated) {
        TORCH_WARN("The fixed wave-vector grid may truncate frame ", f,
                   ". Increase k_grid_bounds to [", required[0], ", ",
                   required[1], ", ", required[2], "] for coverage.");
        break;
      }
    }
  }
}

at::Tensor read_cells(Arrays& arrays,
                      const DP_View& input,
                      int64_t frames,
                      const DP_EntryInfo& entry,
                      const FrameLimits& limits,
                      bool plan_on_host,
                      bool native_mesh) {
  const bool host = input.layout.device.kind == DP_CPU;
  auto cell = arrays.read(input, "cell", host);
  if (cell.dim() == 2) {
    cell = cell.unsqueeze(0);
  }
  const auto precision = scalar_type(entry.inputs[2].dtype);
  require(cell.scalar_type() == precision &&
              cell.sizes() == at::IntArrayRef{frames, 3, 3},
          "Expected one cell per frame in the declared cell precision.");
  if (!host && !limits.reciprocal() && !plan_on_host) {
    return cell;
  }

  if (host && arrays.device.is_cuda()) {
    require(cell.is_contiguous() && cell.is_pinned(),
            "A CUDA entry requires a device cell or contiguous pinned host "
            "cell.");
    // A previous device-to-host copy may still be filling this cell.
    deepmd::runtime::device_stream(arrays.device, nullptr).synchronize();
  }

  // Reciprocal programs need checked extents before any generated
  // conversion to integer indices or allocation of device workspaces.
  const auto lattice = cell.to(at::kCPU, at::kDouble).contiguous();
  const auto* data = lattice.const_data_ptr<double>();
  const bool mixed = entry.inputs[0].dtype != entry.inputs[2].dtype;
  const double epsilon = precision == at::kDouble
                             ? std::numeric_limits<double>::epsilon()
                             : std::numeric_limits<float>::epsilon();
  for (int64_t frame = 0; frame < frames; ++frame) {
    const auto* box = data + 9 * frame;
    const bool representable = precision == at::kDouble
                                   ? graph::representable_inverse<double>(box)
                                   : graph::representable_inverse<float>(box);
    if (!representable ||
        !graph::valid_lattice(box, limits.reciprocal(), nullptr, epsilon)) {
      throw Failure(
          DP_INVALID_ARGUMENT,
          "Invalid periodic cell at frame " + std::to_string(frame) +
              (limits.reciprocal() ? ": expected relative volume above 1e-6."
                                   : ": expected finite independent vectors."));
    }
    if (mixed) {
      // Rounding to coordinate precision can invalidate the local inverse
      // even when the reciprocal cell is well conditioned.
      double local[9];
      for (int i = 0; i < 9; ++i) {
        local[i] = static_cast<float>(box[i]);
      }
      if (!graph::representable_inverse<float>(local) ||
          !graph::valid_lattice(local, false, nullptr,
                                std::numeric_limits<float>::epsilon())) {
        throw Failure(
            DP_INVALID_ARGUMENT,
            "Invalid float32 local cell at frame " + std::to_string(frame));
      }
    }
  }
  check_reciprocal_grids(data, limits, frames, native_mesh);
  if (plan_on_host || (native_mesh && !limits.meshes.empty())) {
    // The installed kernel plans on the host even without CUDA replay.
    return lattice;
  }
  if (arrays.device.is_cuda()) {
    return cell.to(arrays.device, precision, true);
  }
  return cell;
}

at::Tensor condition_values(Arrays& arrays,
                            Batch& batch,
                            const DP_Quantity& slot,
                            const DP_Input& input) {
  auto values = arrays.read(input.values, slot.name);
  const auto axis = row_axis(slot);
  const bool grid = axis && std::string_view(slot.axes[*axis]) == "point";
  if (grid) {
    require((values.dim() == 2 || values.dim() == 3) && values.size(-1) == 3 &&
                values.size(-2) > 0,
            "Expected nonempty grid coordinates with three components.");
    if (!batch.point_offsets.defined()) {
      batch.points = values.size(-2);
    }
  }
  auto shape = batch.shape(slot);
  if (axis && batch.offsets(slot, *axis).defined()) {
    const auto& offsets = batch.offsets(slot, *axis);
    shape = {offsets.const_data_ptr<int64_t>()[batch.frames], shape.back()};
  } else if ((grid && values.dim() == 2) ||
             (std::string_view(slot.name) == "charge_spin" &&
              (values.sizes() == at::IntArrayRef{2} ||
               values.sizes() == at::IntArrayRef{1, 2}))) {
    values = values.expand(shape);
  } else if (batch.frames == 1 && values.dim() == slot.rank) {
    values = values.unsqueeze(0);
  }
  if (values.sizes() != shape ||
      values.scalar_type() != scalar_type(slot.dtype)) {
    throw Failure(DP_INVALID_ARGUMENT,
                  std::string("Invalid shape or dtype: ") + slot.name);
  }
  return axis ? batch.padded(values, 0) : values;
}

at::Tensor condition_mask(Arrays& arrays,
                          const Batch& batch,
                          const DP_Input& input,
                          const DP_Quantity& slot) {
  const auto axis = row_axis(slot);
  if (input.row_present) {
    require(axis && !input.frame_present,
            "row_present requires a row input without frame_present.");
    auto rows = arrays.read(*input.row_present, "row_present");
    require(rows.scalar_type() == at::kBool, "Expected boolean row_present.");
    const auto& offsets = batch.offsets(slot, *axis);
    if (offsets.defined()) {
      const auto total = offsets.const_data_ptr<int64_t>()[batch.frames];
      require(rows.dim() == 1 && rows.size(0) == total,
              "Expected one row_present flag per packed row.");
      return batch.padded(rows, 0);
    }
    if (batch.frames == 1 && rows.dim() == 1) {
      rows = rows.unsqueeze(0);
    }
    const auto width = batch.shape(slot)[1 + *axis];
    require(rows.sizes() == at::IntArrayRef{batch.frames, width},
            "Expected one row_present flag per row.");
    return rows;
  }
  if (input.frame_present) {
    auto present = arrays.read(*input.frame_present, "frame_present");
    require(present.scalar_type() == at::kBool &&
                present.sizes() == at::IntArrayRef{batch.frames},
            "Expected one boolean frame_present flag per frame.");
    if (axis && std::string_view(slot.axes[*axis]) == "atom") {
      if (batch.slot_offsets.defined() && !batch.row_map.defined()) {
        return present.repeat_interleave(batch.slot_offsets.diff(), 0,
                                         batch.begin(batch.frames));
      }
      return present.unsqueeze(1);
    }
    return present;
  }
  return {};
}

at::Tensor condition(Arrays& arrays,
                     Batch& batch,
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
  auto present = condition_mask(arrays, batch, *input, slot);
  if (slot.rank && std::string_view(slot.axes[0]) == "atom") {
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
      require(present.all().item<bool>(), "Missing required condition values.");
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
                       Batch& batch,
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

}  // namespace

at::Tensor Arrays::read(const DP_View& input, const char* name, bool host) {
  spans.push_back(validate(input, name));
  // ATen's borrowing API takes a mutable pointer. All entry inputs are
  // read-only, including tensors with broadcast strides.
  return borrow(const_cast<void*>(input.data), input.layout,
                host ? c10::Device(c10::kCPU) : device);
}

at::Tensor Arrays::write(const DP_Buffer* buffer,
                         const char* name,
                         int32_t dtype,
                         at::IntArrayRef shape) {
  if (!buffer) {
    return {};
  }
  const auto& layout = buffer->layout;
  if (layout.dtype != dtype || (layout.rank && !layout.shape) ||
      at::IntArrayRef(layout.shape, layout.rank) != shape) {
    throw Failure(DP_INVALID_ARGUMENT,
                  std::string("Unexpected output shape or dtype for ") + name);
  }
  auto span = validate_layout(buffer->data, layout, name, true, &shortage);
  for (const auto& used : spans) {
    require(!span.overlaps(used), "Output storage overlaps another array.");
  }
  spans.push_back(span);
  if (shortage.bytes) {
    check_device_address(buffer->data, layout, device);
    return {};
  }
  return borrow(buffer->data, layout, device);
}

int64_t Batch::begin(int64_t frame) const {
  return slot_offsets.defined() ? slot_offsets.const_data_ptr<int64_t>()[frame]
                                : frame * atoms;
}

const at::Tensor& Batch::offsets(const DP_Quantity& quantity,
                                 int64_t axis) const {
  return std::string_view(quantity.axes[axis]) == "point" ? point_offsets
                                                          : slot_offsets;
}

Batch::Batch(Arrays& arrays,
             const DP_Call& call,
             const DP_EntryInfo& entry,
             const at::Tensor& positions) {
  const auto& input = call.frames;
  // Snapshot each supplied vector once. A result may outlive both the
  // input storage and later calls that reuse it with different boundaries.
  auto read = [&](const DP_View& view, const char* name, bool allow_empty,
                  int64_t& width) {
    auto offsets =
        index_vector(arrays, view, name).clone(at::MemoryFormat::Contiguous);
    const auto* rows = offsets.const_data_ptr<int64_t>();
    require(offsets.numel() > 1 && rows[0] == 0,
            "Frame offsets must start at zero and span at least one frame.");
    for (int64_t i = 1; i < offsets.numel(); ++i) {
      require(allow_empty ? rows[i] >= rows[i - 1] : rows[i] > rows[i - 1],
              "Invalid frame width in offsets.");
      width = std::max(width, rows[i] - rows[i - 1]);
    }
    return offsets;
  };
  if (input.slot_offsets) {
    require(positions.dim() == 2 && positions.size(1) == 3,
            "Expected packed positions with shape (C,3).");
    slot_offsets = read(*input.slot_offsets, "slot_offsets",
                        entry.layout == DP_PADDED && !entry.slot_count, atoms);
    frames = slot_offsets.numel() - 1;
    require(begin(frames) == positions.size(0),
            "Frame offsets must span all atom slots.");
  } else {
    require(positions.dim() == 3 && positions.size(2) == 3,
            "Expected positions with shape (F,S,3) or (S,3).");
    frames = positions.size(0);
    atoms = positions.size(1);
  }
  require(frames > 0, "Expected at least one frame.");
  if (input.point_offsets) {
    require(has_grid(entry), "Point offsets require a grid input.");
    point_offsets = read(*input.point_offsets, "point_offsets", false, points);
    require(point_offsets.numel() - 1 == frames,
            "Point offsets must match the number of frames.");
  }
  if (!input.slot_offsets || entry.layout == DP_PADDED) {
    return;
  }
  require(frames <= INT64_MAX / atoms / 3 / positions.element_size(),
          "Padded position storage overflows.");
  row_map = slot_offsets.new_empty({positions.size(0)});
  auto* mapping = row_map.mutable_data_ptr<int64_t>();
  for (int64_t f = 0; f < frames; ++f) {
    std::iota(mapping + begin(f), mapping + begin(f + 1), f * atoms);
  }
}

at::Tensor Batch::padded(const at::Tensor& value, int64_t fill) const {
  if (!row_map.defined()) {
    return value;
  }
  auto shape = value.sizes().vec();
  shape[0] = frames * atoms;
  auto padded = value.new_full(shape, fill);
  padded.index_copy_(0, row_map, value);
  return padded.unflatten(0, {frames, atoms});
}

std::vector<int64_t> Batch::shape(const DP_Quantity& quantity) const {
  std::vector<int64_t> result{frames};
  for (uint32_t i = 0; i < quantity.rank; ++i) {
    const std::string_view axis(quantity.axes[i]);
    if (axis == "atom") {
      result.push_back(atoms);
    } else if (axis == "point") {
      result.push_back(points);
    } else if (axis == "xyz") {
      result.push_back(3);
    } else {
      int64_t channels;
      const auto parsed =
          std::from_chars(axis.data(), axis.data() + axis.size(), channels);
      if (parsed.ec != std::errc{}) {
        throw Failure(DP_UNSUPPORTED, std::string("Unsupported output axis: ") +
                                          quantity.axes[i]);
      }
      result.push_back(channels);
    }
  }
  return result;
}

Inputs::Inputs(Arrays& arrays,
               const DP_Session& session,
               const DP_Call& call,
               at::Tensor positions)
    : batch(arrays, call, session.entry, positions) {
  const auto& frames = call.frames;
  const auto& entry = session.entry;
  if (!batch.grouped()) {
    check_extent(batch.frames, entry.frame_count, entry.frame_min, "frames");
  }
  if (!batch.slot_offsets.defined() || batch.row_map.defined()) {
    check_extent(batch.atoms, entry.slot_count, entry.slot_min, "atom slots");
  }
  if (call.partition) {
    const auto& domain = *call.partition;
    require(domain.rank >= 0 && domain.rank < domain.size &&
                domain.owned_count >= 0 && domain.owned_count <= batch.atoms,
            "Invalid spatial domain rank or owned row count.");
  }
  check_boundary(arrays, frames, batch.frames, entry.boundary == DP_PERIODIC);
  const auto precision = scalar_type(entry.inputs[0].dtype);
  require(positions.scalar_type() == precision,
          "Expected positions in the entry precision.");
  auto slots = read_slots(arrays, frames.atom_types, batch,
                          session.source_types, call.partition != nullptr);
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
  if (frames.cell) {
    arguments.push_back(
        read_cells(arrays, *frames.cell, batch.frames, entry, limits,
                   bool(session.runner.prepare_cell),
                   arrays.device.is_cuda() && bool(session.runner.installed)));
  }
  if (call.neighbors) {
    NeighborRows edges(arrays, batch, entry, *call.neighbors, call.partition,
                       slots.types);
    arguments.push_back(std::move(edges.offsets));
    arguments.push_back(std::move(edges.source));
    arguments.push_back(std::move(edges.shifts));
    if (arguments.size() < entry.input_count &&
        std::string_view(entry.inputs[arguments.size()].name) == "stable_ids") {
      require(!call.partition || call.neighbors->stable_ids,
              "A partitioned ranked neighborhood requires stable atom IDs.");
      arguments.push_back(
          stable_ids(arrays, batch, call.neighbors->stable_ids, arguments[1]));
    } else {
      require(!call.neighbors->stable_ids,
              "The selected entry does not use stable atom IDs.");
    }
  }
  append_conditions(arrays, batch, session, call, slots, arguments);
  if (!batch.grouped()) {
    prepare(session, slots);
  }
}

Inputs Inputs::group(const DP_Session& session, int64_t first) const {
  const auto& entry = session.entry;
  auto width = [](const at::Tensor& offsets, int64_t fallback, int64_t frame) {
    if (!offsets.defined()) {
      return fallback;
    }
    const auto* rows = offsets.const_data_ptr<int64_t>();
    return rows[frame + 1] - rows[frame];
  };
  const auto atoms = width(batch.slot_offsets, batch.atoms, first);
  const auto points = width(batch.point_offsets, batch.points, first);
  int64_t end = first + 1;
  while (end < batch.frames &&
         (!entry.frame_count || end - first < entry.frame_count) &&
         width(batch.slot_offsets, batch.atoms, end) == atoms &&
         width(batch.point_offsets, batch.points, end) == points) {
    ++end;
  }
  Inputs group;
  const auto count = end - first;
  group.batch.frames = count;
  group.batch.atoms = std::max<int64_t>(1, atoms);
  group.batch.points = points;
  check_extent(count, entry.frame_count, entry.frame_min, "frames");
  check_extent(group.batch.atoms, entry.slot_count, entry.slot_min,
               "atom slots");
  group.arguments.reserve(arguments.size());
  for (size_t i = 0; i < entry.input_count; ++i) {
    const auto& slot = entry.inputs[i];
    if (slot.fixed_values) {
      continue;
    }
    const auto& value = arguments[group.arguments.size()];
    const auto axis = row_axis(slot);
    if (axis && !atoms && std::string_view(slot.axes[*axis]) == "atom") {
      // A generated whole-frame program needs at least one slot. The
      // vacancy carries no source, condition or physical output rows.
      const int fill = std::string_view(slot.name) == "atom_types" ? -1 : 0;
      group.arguments.push_back(value.new_full(group.batch.shape(slot), fill));
    } else if (axis && batch.offsets(slot, *axis).defined()) {
      const auto* rows = batch.offsets(slot, *axis).const_data_ptr<int64_t>();
      const auto n = rows[end] - rows[first];
      group.arguments.push_back(
          value.narrow(0, rows[first], n).unflatten(0, {count, n / count}));
    } else {
      group.arguments.push_back(value.narrow(0, first, count));
    }
  }
  AtomSlots slots{group.arguments[1], true, {}};
  group.prepare(session, slots);
  return group;
}

void Inputs::prepare(const DP_Session& session, AtomSlots& slots) {
  const auto& limits = session.program.limits(session.entry);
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

}  // namespace deepmd::runtime
