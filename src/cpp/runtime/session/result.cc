// SPDX-License-Identifier: LGPL-3.0-or-later
#include "runtime/session/result.h"

#include <ATen/ops/ones.h>
#include <c10/core/DeviceGuard.h>

#include <algorithm>
#include <string_view>

#include "runtime/exchange/domain.h"
#include "runtime/session/frames.h"
#include "runtime/session/session.h"
#include "runtime/storage/streams.h"
#include "runtime/storage/views.h"

namespace deepmd::runtime {

namespace {

struct OutputShape {
  std::vector<int64_t> values;
  std::vector<int64_t> valid;

  OutputShape(const Batch& batch,
              const DP_Partition* domain,
              const DP_Quantity& spec,
              std::optional<int64_t> axis)
      : values(batch.shape(spec)), valid{batch.frames} {
    if (!axis) {
      return;
    }
    if (domain) {
      values[1 + *axis] = domain->owned_count;
    }
    valid.push_back(values[1 + *axis]);
  }

  void pack(int64_t axis, int64_t total) {
    values.erase(values.begin());
    values[axis] = total;
    valid = {total};
  }
};

}  // namespace

Pending destinations(const DP_Call& call,
                     const DP_Session& session,
                     const Batch& batch,
                     Arrays& arrays) {
  const auto& entry = session.entry;
  require((call.output_count ? call.outputs != nullptr
                             : call.partition != nullptr) &&
              call.output_count <= entry.output_count,
          "Expected a subset of the entry outputs.");
  Pending pending;
  pending.result = std::make_unique<DP_Result>(session.program);
  auto& result = *pending.result;
  result.slots = batch.slot_offsets;
  result.points = batch.point_offsets;
  if (result.slots.defined()) {
    result.slot_offsets = view(result.slots, DP_INT64);
  }
  if (result.points.defined()) {
    result.point_offsets = view(result.points, DP_INT64);
  }
  result.outputs.reserve(call.output_count);
  pending.targets.reserve(call.output_count);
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
    for (const auto& item : pending.targets) {
      require(item.index != index, "Duplicate output request.");
    }
    const auto& spec = entry.outputs[index];
    const auto axis = row_axis(spec);
    if (!axis && batch.grouped() && batch.slot_offsets.defined()) {
      // Coupled atom axes (e.g. the Hessian) retain the frame axis and
      // cannot represent matrices of different orders in one tensor.
      for (uint32_t d = 0; d < spec.rank; ++d) {
        if (std::string_view(spec.axes[d]) == "atom") {
          require(batch.begin(batch.frames) / batch.frames == batch.atoms,
                  "Coupled atom axes require equal slot widths.");
        }
      }
    }
    result.outputs.push_back({spec, {}, {}, {}, {}, {}});
    auto& target = pending.targets.emplace_back(
        Destination{index, mask, contributors, axis, {}, {}});
    if (output.values_buffer || output.valid_buffer) {
      OutputShape shape(batch, call.partition, spec, axis);
      if (axis && batch.offsets(spec, *axis).defined()) {
        const auto& offsets = batch.offsets(spec, *axis);
        shape.pack(*axis, offsets.const_data_ptr<int64_t>()[batch.frames]);
      }
      target.values = arrays.write(output.values_buffer, output.name,
                                   spec.dtype, shape.values);
      target.valid =
          arrays.write(output.valid_buffer, output.name, DP_BOOL, shape.valid);
    }
  }
  arrays.shortage.check();
  return pending;
}

namespace {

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

// Join the frame and row axes in physical order. For example a dipole
// response with shape (F,3,S,3) becomes (3,sum(S_f),3). A single execution
// can transfer its storage directly. Multiple groups write disjoint slices
// of one private tensor before any caller-owned destination is modified.
void store(at::Tensor& result,
           at::Tensor value,
           const Batch& batch,
           int64_t first,
           const Inputs& inputs,
           const at::Tensor& offsets,
           int64_t axis,
           bool borrowed = false) {
  const auto count = inputs.batch.frames;
  int64_t start = first;
  int64_t total = batch.frames;
  if (offsets.defined()) {
    const auto* rows = offsets.const_data_ptr<int64_t>();
    start = rows[first];
    total = rows[batch.frames];
    value = value.movedim(0, axis).flatten(axis, axis + 1);
    if (batch.row_map.defined()) {
      value = value.index_select(axis, batch.row_map);
    } else if (rows[first + count] == start) {
      value = value.narrow(axis, 0, 0);
    }
  }
  if (count == batch.frames) {
    result = borrowed ? value : managed(value, inputs.arguments);
    return;
  }
  if (!result.defined()) {
    auto shape = value.sizes().vec();
    shape[axis] = total;
    result = value.new_empty(shape);
  }
  result.narrow(axis, start, value.size(axis)).copy_(value);
}

}  // namespace

void collect(Pending& pending,
             const DP_Session& session,
             const DP_Call& call,
             const Batch& batch,
             int64_t first,
             const Inputs& inputs,
             Tensors predictions) {
  const auto& entry = session.entry;
  const auto device = session.device;
  if (call.partition) {
    prepare_domain(*call.partition, session, inputs.batch, predictions,
                   pending.transfers);
  }
  for (size_t i = 0; i < pending.targets.size(); ++i) {
    const auto& target = pending.targets[i];
    auto& output = pending.result->outputs[i];
    const auto& spec = output.definition;
    const auto axis = target.axis;
    const bool point = axis && std::string_view(spec.axes[*axis]) == "point";
    const auto& offsets = axis ? batch.offsets(spec, *axis) : at::Tensor{};
    const OutputShape shape(inputs.batch, call.partition, spec, axis);
    auto value = predictions.at(target.index);
    if (value.device() != device || value.sizes() != shape.values ||
        value.scalar_type() != scalar_type(spec.dtype)) {
      throw Failure(DP_INVALID_PROGRAM,
                    std::string("Invalid output: ") + spec.name);
    }
    if (!axis && !batch.atoms && inputs.batch.atoms) {
      for (uint32_t d = 0; d < spec.rank; ++d) {
        if (std::string_view(spec.axes[d]) == "atom") {
          value = value.narrow(d + 1, 0, 0);
        }
      }
    }
    at::Tensor valid;
    if (spec.validity) {
      valid = predictions.at(target.mask);
      if (valid.device() != device || valid.scalar_type() != at::kBool ||
          valid.sizes() != shape.valid) {
        throw Failure(DP_INVALID_PROGRAM,
                      std::string("Invalid mask: ") + spec.validity);
      }
    } else if (axis && !point) {
      valid = call.partition
                  ? at::ones(shape.valid, at::device(device).dtype(at::kBool))
                  : inputs.arguments[1].ge(0);
    }
    if (valid.defined()) {
      store(output.valid, valid, batch, first, inputs, offsets, 0);
    }
    if (spec.contributors) {
      const auto& contributors = predictions.at(target.contributors);
      if (contributors.device() != device ||
          contributors.scalar_type() != at::kBool ||
          contributors.sizes() != inputs.arguments[1].sizes()) {
        throw Failure(DP_INVALID_PROGRAM,
                      std::string("Invalid contributors: ") + spec.name);
      }
      store(output.contributors, contributors, batch, first, inputs,
            batch.slot_offsets, 0);
    }
    store(output.values, value, batch, first, inputs, offsets,
          offsets.defined() ? *axis : 0, target.values.defined());
  }
}

std::unique_ptr<DP_Result> deliver(Pending pending) {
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

void Readers::retire(std::unique_ptr<DP_Result>& result, c10::Stream stream) {
  c10::Event event(stream.device_type());
  event.record(stream);
  {
    std::lock_guard<std::mutex> lock(mutex);
    if (!closed) {
      readers.emplace_back(std::move(event), std::move(result));
      return;
    }
  }
  event.synchronize();
}

void Readers::collect() {
  std::lock_guard<std::mutex> lock(mutex);
  readers.erase(
      std::remove_if(readers.begin(), readers.end(),
                     [](const Lease& item) { return item.consumed.query(); }),
      readers.end());
}

void Readers::close() {
  std::vector<Lease> pending;
  {
    std::lock_guard<std::mutex> lock(mutex);
    closed = true;
    pending.swap(readers);
  }
  for (auto& item : pending) {
    item.consumed.synchronize();
  }
}

}  // namespace deepmd::runtime

using deepmd::Failure;
using deepmd::require;
using deepmd::runtime::view;

void DP_Result::wait(const DP_Stream* stream) const {
  require(produced || !stream, "CPU results require a host wait.");
  if (produced && stream) {
    produced->block(deepmd::runtime::device_stream(produced->device(), stream));
  } else if (produced) {
    produced->synchronize();
  }
}

void DP_Result::release(DP_Result* result, const DP_Stream* stream) {
  require(result->produced || !stream, "CPU results require a host release.");
  std::optional<c10::Stream> reader;
  if (stream) {
    reader = deepmd::runtime::device_stream(result->produced->device(), stream);
  }
  c10::OptionalDeviceGuard guard;
  std::unique_ptr<DP_Result> owner(result);
  if (result->compiled) {
    guard.reset_device(result->produced->device());
  }
  if (!reader) {
    result->wait(nullptr);
    return;
  }
  try {
    result->produced->block(*reader);
    if (const auto queue = result->readers.lock()) {
      queue->retire(owner, *reader);
      return;
    }
  } catch (...) {
    // A queue allocation failure cannot shorten the external reader's lease.
    reader->synchronize();
    throw;
  }
  reader->synchronize();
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
          output.definition.distribution,
          slots.defined() ? &slot_offsets : nullptr,
          points.defined() ? &point_offsets : nullptr};
    }
  }
  throw Failure(DP_NOT_REQUESTED,
                std::string("Output was not requested: ") + name);
}
