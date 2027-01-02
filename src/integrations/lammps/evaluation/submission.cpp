// SPDX-License-Identifier: LGPL-3.0-or-later
#include "submission.h"

using namespace LAMMPS_NS;

namespace {

// The adapter builds contiguous views. Divide the available span by each
// extent so that even a rejected request cannot overflow the size check.
DP_Status capacity(const DP_Layout& layout) {
  if (layout.strides || (layout.rank && !layout.shape)) {
    return DP_INVALID_ARGUMENT;
  }
  uint64_t bytes = layout.accessible_bytes;
  for (uint32_t i = 0; i < layout.rank; ++i) {
    if (layout.shape[i] < 0) {
      return DP_INVALID_ARGUMENT;
    }
    if (!layout.shape[i]) {
      return DP_OK;
    }
    bytes /= layout.shape[i];
  }
  switch (layout.dtype) {
    case DP_BOOL:
      return bytes >= sizeof(uint8_t) ? DP_OK : DP_INSUFFICIENT_CAPACITY;
    case DP_INT32:
    case DP_FLOAT32:
      return bytes >= sizeof(int32_t) ? DP_OK : DP_INSUFFICIENT_CAPACITY;
    case DP_INT64:
    case DP_FLOAT64:
      return bytes >= sizeof(int64_t) ? DP_OK : DP_INSUFFICIENT_CAPACITY;
    default:
      return DP_INVALID_ARGUMENT;
  }
}

DP_Status replace_short_outputs(const DP_Call& call, OutputRequest& request) {
  // Inputs and scratch outputs can both be short on the same domain.
  // An input cannot be replaced without rebuilding its physical values.
  const auto& frames = call.frames;
  const auto& edges = *call.neighbors;
  for (const auto* input :
       {frames.positions, &frames.atom_types, frames.cell, &frames.pbc,
        &edges.offsets, &edges.source, &edges.image_shifts, edges.stable_ids}) {
    if (input && capacity(input->layout) != DP_OK) {
      return DP_INVALID_ARGUMENT;
    }
  }
  for (uint64_t i = 0; i < frames.input_count; ++i) {
    if (capacity(frames.inputs[i].values.layout) != DP_OK) {
      return DP_INVALID_ARGUMENT;
    }
  }
  DP_Status local = DP_OK;
  for (size_t i = 0; i < request.count; ++i) {
    auto& field = request.fields[i];
    for (auto** buffer : {&field.values_buffer, &field.valid_buffer}) {
      if (!*buffer) {
        continue;
      }
      const auto status = capacity((*buffer)->layout);
      if (status == DP_INVALID_ARGUMENT) {
        return status;
      }
      if (status == DP_INSUFFICIENT_CAPACITY) {
        *buffer = nullptr;
        local = status;
      }
    }
  }
  return local;
}

deepmd::Result submit(deepmd::Session& session,
                      DP_Call& call,
                      const OutputRequest& request) {
  try {
    return session.submit(call);
  } catch (const deepmd::Error& error) {
    if (error.status != DP_INSUFFICIENT_CAPACITY) {
      throw;
    }
    // The SDK already rejected this member collectively. All domains,
    // including empty ones, must also agree that a retry can make progress.
    auto retry = request;
    const auto local = replace_short_outputs(call, retry);
    auto common = local;
    const auto* domain = call.partition;
    if (domain && domain->agree(domain->context, local, &common) != DP_OK) {
      throw deepmd::Error(DP_RUNTIME_ERROR,
                          "Failed to agree on DeePMD output capacity.");
    }
    if (common != DP_INSUFFICIENT_CAPACITY) {
      throw;
    }
    call.outputs = retry.fields.data();
    return session.submit(call);
  }
}

}  // namespace

deepmd::Result FrameInputs::evaluate(deepmd::Session& session,
                                     const OutputRequest& request,
                                     const DP_Neighbors& neighbors,
                                     const DP_Partition* partition,
                                     const DP_Stream* stream) const {
  DP_Input inputs[5]{};
  DP_Call call{};
  const auto add = [&](const char* name, const DP_View& field) {
    if (field.layout.rank) {
      inputs[call.frames.input_count++] = {name, field, nullptr, nullptr};
    }
  };
  add("first_atom_type", first_type);
  add("spin", spin);
  add("fparam", frame);
  add("aparam", atomic);
  add("charge_spin", charge);
  const uint8_t periodic = cell.layout.rank != 0;
  const uint8_t flags[] = {periodic, periodic, periodic};
  const int64_t axes = 3;
  call.frames.inputs = inputs;
  call.frames.positions = &positions;
  call.frames.atom_types = types;
  call.frames.pbc = {flags, {{DP_CPU, 0}, DP_BOOL, 1, &axes, nullptr, 3}};
  call.frames.cell = periodic ? &cell : nullptr;
  call.neighbors = &neighbors;
  call.partition = partition;
  call.outputs = request.fields.data();
  call.output_count = request.count;
  call.stream = stream;
  auto result = submit(session, call, request);
  if (!stream) {
    result.wait();
  }
  return result;
}
