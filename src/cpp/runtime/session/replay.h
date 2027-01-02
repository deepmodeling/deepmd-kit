// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/cuda/CUDAGraph.h>
#include <ATen/ops/empty_like.h>
#include <c10/core/Event.h>
#include <c10/cuda/CUDAGuard.h>

#include <memory>
#include <mutex>
#include <string_view>
#include <vector>

#include "device/nv/workspace/graph_resources.h"
#include "device/nv/workspace/streams.h"
#include "runtime/program/binding.h"

namespace deepmd::runtime {

// The session fixes the runner, constants and device. Each submission stages
// every input, including CSR offsets, shifts and atom order. Results outlive
// the staging buffers.
class Replay {
 public:
  explicit Replay(const DP_EntryInfo& entry) : entry_(entry) {}

  Tensors run(const Runner& runner,
              const Tensors& arguments,
              void* stream,
              const c10::Event& previous) {
    auto handle = static_cast<cudaStream_t>(stream);
    if (!handle) {
      return runner.compute(arguments, stream);
    }
    cudaStreamCaptureStatus status;
    C10_CUDA_CHECK(cudaStreamIsCapturing(handle, &status));
    if (status != cudaStreamCaptureStatusNone) {
      return runner.compute(arguments, stream);
    }
    unsigned long long id;
    C10_CUDA_CHECK(cudaStreamGetId(handle, &id));
    const bool compatible =
        !runner.prepare_cell || runner.prepare_cell(arguments[2]);
    if (!compatible || !matches(arguments, id)) {
      // A real call warms exactly the layout that may be captured next.
      // Retire a previous graph only after its last output copy completes.
      if (graph_) {
        previous.synchronize();
        graph_.reset();
        outputs_.clear();
      }
      inputs_.clear();
      auto result = runner.compute(arguments, stream);
      inputs_.reserve(arguments.size());
      for (const auto& value : arguments) {
        inputs_.push_back(
            at::empty_like(value, value.options().pinned_memory(value.is_cpu()),
                           at::MemoryFormat::Contiguous));
      }
      warmup_stream_ = id;
      disabled_ = false;
      return result;
    }
    if (disabled_) {
      return runner.compute(arguments, stream);
    }
    for (size_t i = 0; i < arguments.size(); ++i) {
      const auto& value = arguments[i];
      if (inputs_[i].sizes() == value.sizes()) {
        inputs_[i].copy_(value);
      } else {
        inputs_[i].narrow(0, 0, value.size(0)).copy_(value);
      }
    }
    if (!graph_ && !capture(runner)) {
      disabled_ = true;
      return runner.compute(arguments, stream);
    }
    graph_->replay();
    Tensors result;
    result.reserve(outputs_.size());
    for (const auto& output : outputs_) {
      result.push_back(output.clone(at::MemoryFormat::Contiguous));
    }
    return result;
  }

 private:
  bool matches(const Tensors& arguments, unsigned long long id) const {
    // Use the warmup submission stream until capture. A graph launches on the
    // current stream, where the session orders staging and replay
    // after the previous output copies, even across producer streams.
    if ((!graph_ && id != warmup_stream_) ||
        arguments.size() != inputs_.size()) {
      return false;
    }
    for (size_t i = 0; i < arguments.size(); ++i) {
      const auto& value = arguments[i];
      const auto& slot = inputs_[i];
      if (value.scalar_type() != slot.scalar_type() ||
          value.device() != slot.device()) {
        return false;
      }
      if (value.sizes() == slot.sizes()) {
        continue;
      }
      // Only edge arrays have a live prefix delimited by the current offsets.
      // Per-atom inputs, including spin, must retain their exact shape.
      const std::string_view name(entry_.inputs[i].name);
      if ((name != "source" && name != "image_shifts") ||
          value.size(0) > slot.size(0) ||
          value.sizes().slice(1) != slot.sizes().slice(1)) {
        return false;
      }
    }
    return true;
  }

  bool capture(const Runner& runner) {
    // A blocking submission stream implicitly depends on the legacy stream,
    // which the CUDA allocator queries during capture. Record on an exclusive
    // nonblocking stream instead. Recording executes no kernels, so staging,
    // graph launch and output copies remain ordered on the submission stream.
    const ExecutionStream recording(inputs_.front().device().index());
    const auto stream = recording.get();
    const c10::cuda::CUDAStreamGuard guard(stream);
    const std::lock_guard<std::mutex> lock(device_wide_mutex());
    auto graph = std::make_unique<at::cuda::CUDAGraph>();
    Tensors outputs;
    bool ended = false;
    try {
      capture_graph(*graph, {}, ended, [&] {
        outputs = runner.compute(inputs_, stream.stream());
      });
    } catch (const c10::Error& error) {
      if (!ended) {
        throw;
      }
      TORCH_WARN("CUDA graph capture interrupted for this input layout: ",
                 error.what_without_backtrace());
      return false;
    }
    outputs_ = std::move(outputs);
    graph_ = std::move(graph);
    return true;
  }

  const DP_EntryInfo& entry_;
  bool disabled_ = false;
  unsigned long long warmup_stream_ = 0;
  Tensors inputs_;
  Tensors outputs_;
  std::unique_ptr<at::cuda::CUDAGraph> graph_;
};

}  // namespace deepmd::runtime
