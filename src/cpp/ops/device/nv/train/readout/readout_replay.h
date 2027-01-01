// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/ops/empty_like.h>
#include <c10/core/GradMode.h>
#include <c10/core/InferenceMode.h>
#include <torch/custom_class.h>

#include <algorithm>
#include <array>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

#include "device/nv/workspace/graph_resources.h"

namespace deepmd::training {

// A readout allocates intermediate tensors between the backbone sweeps.
// Repeated layouts share a graph pool. The caller owns every returned
// tensor and can retain any number of earlier steps or their gradients.
class ReadoutReplay : public torch::CustomClassHolder {
 public:
  // Registration precedes schema inference for every consuming operator.
  static void register_type() {
    static auto replay =
        torch::class_<ReadoutReplay>("deepmd_train", "ReadoutReplay")
            .def(torch::init(&ReadoutReplay::create));
  }

  // Weak intrusive references can outlive the last user of the module.
  void release_resources() override {
    session_.reset();
    abandoned_.reset();
    candidates_ = {};
  }

  using Tensors = std::vector<at::Tensor>;
  using Key = std::vector<int64_t>;

  template <class Evaluate>
  Tensors run(bool backward,
              std::optional<Key> key,
              at::TensorList inputs,
              Evaluate evaluate) {
    const auto device = inputs.front().device();
    const c10::cuda::CUDAGuard guard(device);
    const auto stream = c10::cuda::getCurrentCUDAStream();
    cudaStreamCaptureStatus status;
    C10_CUDA_CHECK(cudaStreamIsCapturing(stream.stream(), &status));
    if (status != cudaStreamCaptureStatusNone) {
      return evaluate(inputs);
    }
    try {
      const std::unique_lock<std::mutex> lease(mutex_, std::try_to_lock);
      if (lease && key && !abandoned_ && !c10::GradMode::is_enabled() &&
          !c10::InferenceMode::is_enabled()) {
        return dispatch(backward, std::move(*key), inputs, stream, evaluate);
      }
      return evaluate(inputs);
    } catch (const c10::OutOfMemoryError&) {
      // A larger batch can need the private pools of other tasks. No
      // outputs escape a failed readout, so only this pass retries once.
      if (!reclaim(device.index())) {
        throw;
      }
    }
    return evaluate(inputs);
  }

 private:
  template <class Evaluate>
  Tensors dispatch(bool backward,
                   Key key,
                   at::TensorList inputs,
                   c10::cuda::CUDAStream stream,
                   Evaluate& evaluate) {
    const auto device = inputs.front().device();
    if (session_ && session_->caller.device_index() != device.index()) {
      session_.reset();
    }
    if (session_ && session_->caller != stream) {
      return evaluate(inputs);
    }
    // Include the positions of absent operands. Two seeds may have the
    // same dimensions and still select different derivative paths.
    key.push_back(device.index());
    size_t bytes = 0;
    for (const auto& t : inputs) {
      if (!t.defined()) {
        key.push_back(-1);
        continue;
      }
      if (t.device() != device || !t.is_contiguous()) {
        return evaluate(inputs);
      }
      key.push_back(t.dim());
      key.push_back(static_cast<int64_t>(t.scalar_type()));
      key.insert(key.end(), t.sizes().begin(), t.sizes().end());
      bytes += t.nbytes();
    }
    auto& candidate = candidates_[backward];
    if (session_ && session_->passes[backward].graph &&
        session_->passes[backward].layout == key) {
      candidate.visits = 0;
      return session_->submit(backward, inputs);
    }
    // Stage bounded operands only after consecutive successful executions.
    // A single exceptional layout leaves the steady recording available.
    constexpr size_t max_staging = 8u << 20;
    constexpr int warmup = 4;
    if (candidate.layout != key) {
      candidate = {key, 0};
    }
    if (bytes > max_staging || candidate.visits < 0) {
      return evaluate(inputs);
    }
    if (candidate.visits < warmup) {
      auto result = evaluate(inputs);
      ++candidate.visits;
      return result;
    }
    if (session_ && session_->passes[backward].graph) {
      session_.reset();
    }
    if (!runtime::GraphMemoryBudget(device.index()).has_headroom(bytes)) {
      candidate.visits = -1;
      return evaluate(inputs);
    }
    try {
      if (!session_) {
        session_ = std::make_unique<Session>(stream);
      }
      session_->record(backward, std::move(key), inputs, evaluate, abandoned_);
    } catch (const c10::Error& error) {
      // Recording cannot execute the graph. A missing FFT plan or a
      // private-pool allocation failure can still allow normal execution.
      session_.reset();
      candidate.visits = -1;
      TORCH_WARN(
          "Could not capture the readout in a CUDA graph. Running this input "
          "directly. ",
          error.what_without_backtrace());
      return evaluate(inputs);
    }
    return session_->submit(backward, inputs);
  }

  struct Candidate {
    Key layout;
    int visits = 0;
  };

  struct Pass {
    Key layout;
    Tensors input, output;
    std::unique_ptr<at::cuda::CUDAGraph> graph;
  };

  // The two recordings use a single ordered stream. Private tensors never
  // cross a call boundary. A change of stream uses the ordinary evaluation.
  struct Session {
    explicit Session(c10::cuda::CUDAStream stream)
        : caller(stream), capture(stream.device_index()) {}

    ~Session() {
      const CleanupDeviceGuard guard(caller.device_index());
      if (done.isCreated()) {
        cudaEventSynchronize(done.event());
      }
    }

    template <class Evaluate>
    void record(bool backward,
                Key key,
                at::TensorList inputs,
                Evaluate& evaluate,
                std::unique_ptr<at::cuda::CUDAGraph>& abandoned) {
      Pass pass;
      pass.layout = std::move(key);
      for (const auto& t : inputs) {
        pass.input.push_back(t.defined() ? at::empty_like(t) : at::Tensor{});
      }
      const std::lock_guard<std::mutex> lock(runtime::device_wide_mutex());
      const c10::cuda::CUDAStreamGuard scope(capture.get());
      auto graph = std::make_unique<at::cuda::CUDAGraph>();
      bool ended = false;
      try {
        runtime::capture_graph(*graph, pool, ended,
                               [&] { pass.output = evaluate(pass.input); });
      } catch (...) {
        // An unfinished capture can retain allocator references beyond the
        // session. Keep its graph alive and disable capture for this owner.
        if (!ended) {
          abandoned = std::move(graph);
        }
        throw;
      }
      pass.graph = std::move(graph);
      passes[backward] = std::move(pass);
    }

    Tensors submit(bool backward, at::TensorList inputs) {
      RECORD_USER_SCOPE("deepmd_train::readout_replay");
      auto& pass = passes[backward];
      const runtime::DrainOnError drain(caller.stream());
      for (size_t i = 0; i < inputs.size(); ++i) {
        if (inputs[i].defined()) {
          pass.input[i].copy_(inputs[i]);
        }
      }
      pass.graph->replay();
      Tensors out;
      out.reserve(pass.output.size());
      for (const auto& t : pass.output) {
        out.push_back(t.defined() ? t.clone() : at::Tensor{});
      }
      done.record(caller);
      return out;
    }

    c10::cuda::CUDAStream caller;
    ExecutionStream capture;
    at::cuda::CUDAEvent done;
    decltype(at::cuda::graph_pool_handle()) pool =
        at::cuda::graph_pool_handle();
    std::array<Pass, 2> passes;
  };

  // Only construction and allocation failures consult the registry. The
  // module and any retained autograd contexts own the recording lifetime.
  using WeakOwner = c10::weak_intrusive_ptr<ReadoutReplay>;
  struct Registry {
    std::mutex mutex;
    std::vector<WeakOwner> owners;
  };

  static Registry& registry() {
    static Registry instance;
    return instance;
  }

  static c10::intrusive_ptr<ReadoutReplay> create() {
    auto owner = c10::make_intrusive<ReadoutReplay>();
    auto& records = registry();
    const std::lock_guard<std::mutex> lock(records.mutex);
    auto& owners = records.owners;
    owners.erase(std::remove_if(owners.begin(), owners.end(),
                                [](const WeakOwner& w) { return w.expired(); }),
                 owners.end());
    owners.emplace_back(owner);
    return owner;
  }

  static bool reclaim(c10::DeviceIndex device) {
    std::vector<WeakOwner> owners;
    {
      auto& records = registry();
      const std::lock_guard<std::mutex> lock(records.mutex);
      owners = records.owners;
    }
    // Skip concurrent submissions. The detached session waits on its own
    // completion event outside both locks before returning the pool.
    bool released = false;
    for (const auto& weak : owners) {
      auto owner = weak.lock();
      if (!owner) {
        continue;
      }
      std::unique_ptr<Session> retired;
      const std::unique_lock<std::mutex> lease(owner->mutex_, std::try_to_lock);
      if (lease && owner->session_ &&
          owner->session_->caller.device_index() == device) {
        retired = std::move(owner->session_);
        owner->candidates_ = {};
        released = true;
      }
    }
    return released;
  }

  std::mutex mutex_;
  std::array<Candidate, 2> candidates_;
  std::unique_ptr<Session> session_;
  std::unique_ptr<at::cuda::CUDAGraph> abandoned_;
};

}  // namespace deepmd::training
