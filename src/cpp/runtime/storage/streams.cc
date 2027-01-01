// SPDX-License-Identifier: LGPL-3.0-or-later
#include "runtime/storage/streams.h"

#include <c10/core/DeviceGuard.h>

#include <algorithm>
#include <mutex>

#include "runtime/exchange/domain.h"
#include "runtime/session/session.h"
#include "runtime/storage/views.h"
#ifdef DEEPMD_TORCH_HAS_CUDA
#include "runtime/storage/replay.h"
#endif

namespace deepmd::runtime {

// A session serializes only production. Readers may complete in any order.
// Each outstanding release retains its exact storage until the last reader
// on its own stream has passed the recorded event.
struct Streams {
  struct Lease {
    Lease(c10::Event event, std::unique_ptr<DP_Result> owner) noexcept
        : consumed(std::move(event)), result(std::move(owner)) {}
    c10::Event consumed;
    std::unique_ptr<DP_Result> result;
  };

  std::shared_ptr<c10::Event> produced;
  std::mutex mutex;
  std::vector<Lease> readers;
  bool closed = false;
#ifdef DEEPMD_TORCH_HAS_CUDA
  std::optional<Replay> replay;
#endif

  void retire(std::unique_ptr<DP_Result>& result, c10::Stream stream) {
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

  void prepare(c10::Stream stream) {
    if (produced) {
      produced->block(stream);
    }
    std::lock_guard<std::mutex> lock(mutex);
    readers.erase(
        std::remove_if(readers.begin(), readers.end(),
                       [](const Lease& item) { return item.consumed.query(); }),
        readers.end());
  }

  void close() {
    std::vector<Lease> pending;
    {
      std::lock_guard<std::mutex> lock(mutex);
      closed = true;
      pending.swap(readers);
    }
    if (produced) {
      produced->synchronize();
    }
    for (auto& item : pending) {
      item.consumed.synchronize();
    }
#ifdef DEEPMD_TORCH_HAS_CUDA
    replay.reset();
#endif
  }
};

}  // namespace deepmd::runtime

using deepmd::require;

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
    streams = std::make_shared<deepmd::runtime::Streams>();
#ifdef DEEPMD_TORCH_HAS_CUDA
    if (runner.capture != deepmd::runtime::Capture::None) {
      streams->replay.emplace(entry);
    }
#endif
    streams->produced = std::make_shared<c10::Event>(device.type());
    streams->produced->record(deepmd::runtime::device_stream(device, nullptr));
  }
}

void DP_Session::close() {
  const c10::DeviceGuard guard(device);
  if (streams) {
    streams->close();
  }
  runner = {};
}

std::unique_ptr<DP_Result> DP_Session::submit(const DP_Call& call) {
  if (!streams) {
    return evaluate(call, nullptr);
  }
  c10::OptionalStreamGuard guard;
  const auto stream = deepmd::runtime::Exchange(call.partition).prepare([&] {
    require(!call.frames.slot_offsets,
            "CUDA programs require equal-width frames.");
    const auto selected = deepmd::runtime::device_stream(device, call.stream);
    guard.reset_stream(selected);
    streams->prepare(selected);
    return selected;
  });
  try {
    auto result = evaluate(call, deepmd::runtime::native_stream(stream));
    result->produced = std::make_shared<c10::Event>(device.type());
    result->produced->record(stream);
    result->streams = streams;
    streams->produced = result->produced;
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
  if (streams && streams->replay) {
    return streams->replay->run(runner, arguments, stream, *streams->produced);
  }
#endif
  return runner.run(arguments, stream);
}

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
  std::unique_ptr<DP_Result> owner(result);
  if (!reader) {
    result->wait(nullptr);
    return;
  }
  try {
    result->produced->block(*reader);
    if (const auto queue = result->streams.lock()) {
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
