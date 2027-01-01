// SPDX-License-Identifier: LGPL-3.0-or-later
#include "runtime/session/session.h"

#include <c10/core/DeviceGuard.h>
#include <c10/core/InferenceMode.h>

#include "runtime/exchange/domain.h"
#include "runtime/session/frames.h"
#include "runtime/storage/streams.h"
#include "runtime/storage/views.h"
#ifdef DEEPMD_TORCH_HAS_CUDA
#include "runtime/session/replay.h"
#endif

namespace deepmd::runtime {

namespace {

Pending prepare(const DP_Session& session,
                const DP_Call& call,
                Exchange& exchange,
                void* stream) {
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
  Exchange::Scope scope(exchange, inputs.batch.atoms);
  auto predictions = session.run(inputs.arguments, stream);
  return prepare_result(session, call, inputs, std::move(targets),
                        std::move(predictions));
}

}  // namespace
}  // namespace deepmd::runtime

using deepmd::require;

DP_Session::~DP_Session() = default;

DP_Session::DP_Session(const DP_Program& source,
                       const DP_EntryInfo& selected,
                       DP_Device target)
    : program(source),
      entry(selected),
      device(deepmd::runtime::execution_device(target)) {
  const c10::DeviceGuard guard(device);
  if (entry.layout == DP_DOMAIN) {
    deepmd::runtime::register_domain_operators();
  }
  runner = deepmd::runtime::bind(program, entry, device.index());
  condition_defaults.resize(entry.input_count);
  for (size_t i = 0; i < entry.input_count; ++i) {
    const auto& slot = entry.inputs[i];
    const auto* values =
        slot.fixed_values ? slot.fixed_values : slot.default_values;
    if (values) {
      const int64_t width = std::stoll(slot.axes[slot.rank - 1]);
      condition_defaults[i] =
          at::from_blob(const_cast<double*>(values), {width}, at::kDouble)
              .to(device, deepmd::runtime::scalar_type(slot.dtype));
    }
  }
  if (device.is_cuda()) {
    readers = std::make_shared<deepmd::runtime::Readers>();
#ifdef DEEPMD_TORCH_HAS_CUDA
    if (runner.replayable) {
      replay = std::make_unique<deepmd::runtime::Replay>(entry);
    }
#endif
    produced = std::make_shared<c10::Event>(device.type());
    produced->record(deepmd::runtime::device_stream(device, nullptr));
  }
}

void DP_Session::close() {
  const c10::DeviceGuard guard(device);
  if (readers) {
    produced->synchronize();
    readers->close();
#ifdef DEEPMD_TORCH_HAS_CUDA
    replay.reset();
#endif
  }
  runner = {};
}

std::unique_ptr<DP_Result> DP_Session::submit(const DP_Call& call) {
  if (!readers) {
    return evaluate(call, nullptr);
  }
  c10::OptionalStreamGuard guard;
  std::shared_ptr<c10::Event> completion;
  const auto stream = deepmd::runtime::Exchange(call.partition).prepare([&] {
    require(!call.frames.slot_offsets,
            "CUDA programs require equal-width frames.");
    const auto selected = deepmd::runtime::device_stream(device, call.stream);
    guard.reset_stream(selected);
    produced->block(selected);
    readers->collect();
    // The first record allocates the device event. Reserve it before any
    // caller-owned output can change or a domain can agree to delivery.
    completion = std::make_shared<c10::Event>(device.type());
    completion->record(selected);
    return selected;
  });
  try {
    auto result = evaluate(call, deepmd::runtime::native_stream(stream));
    completion->record(stream);
    result->produced = std::move(completion);
    result->readers = readers;
    result->compiled = runner.compiled;
    produced = result->produced;
    return result;
  } catch (...) {
    // A failed call returns no completion handle. Finish its borrows before
    // control returns to the caller, even if only input copies were queued.
    stream.synchronize();
    throw;
  }
}

std::vector<at::Tensor> DP_Session::run(
    const std::vector<at::Tensor>& arguments, void* stream) const {
#ifdef DEEPMD_TORCH_HAS_CUDA
  if (replay) {
    return replay->run(runner, arguments, stream, *produced);
  }
#endif
  return runner.compute(arguments, stream);
}

std::unique_ptr<DP_Result> DP_Session::evaluate(const DP_Call& call,
                                                void* stream) {
  c10::InferenceMode guard;
  const DP_Stream producer{{DP_CUDA, device.index()}, stream};
  deepmd::runtime::Exchange exchange(call.partition,
                                     device.is_cuda() ? &producer : nullptr);
  auto pending = exchange.prepare(
      [&] { return deepmd::runtime::prepare(*this, call, exchange, stream); });
  exchange.finish(pending.transfers);
  return deepmd::runtime::deliver(std::move(pending));
}
