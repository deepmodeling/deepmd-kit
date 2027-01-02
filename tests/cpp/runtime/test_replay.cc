// SPDX-License-Identifier: LGPL-3.0-or-later
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include "runtime/session/replay.h"

void check_replay(c10::cuda::CUDAStream stream) {
  using namespace deepmd::runtime;
  const c10::cuda::CUDAStreamGuard guard(stream);
  const auto options = at::TensorOptions().device(at::kCUDA);
  auto launches = at::zeros({}, options);
  int evaluations = 0;
  Runner runner;
  runner.replayable = true;
  runner.installed = [&](const Tensors& args) {
    ++evaluations;
    launches.add_(1);
    TORCH_CHECK(evaluations != 2, "Interrupted capture");
    return Tensors{args[0].sum() + args[2][0]};
  };
  DP_Quantity inputs[3]{};
  inputs[0].name = "positions";
  inputs[1].name = "atom_types";
  inputs[2].name = "source";
  DP_EntryInfo entry{};
  entry.inputs = inputs;
  entry.input_count = 3;
  Replay replay(entry);
  c10::Event previous(c10::DeviceType::CUDA);
  auto run = [&](int slots, int edges, int value) {
    const auto active = c10::cuda::getCurrentCUDAStream();
    auto types = at::zeros({1, slots}, options.dtype(at::kLong));
    types[0][0].fill_(-1);
    Tensors arguments{at::ones({1, slots, 3}, options), types,
                      at::full({edges}, value, options.dtype(at::kLong))};
    auto output = replay.run(runner, arguments, active.stream(), previous);
    TORCH_CHECK(c10::cuda::getCurrentCUDAStream() == active);
    previous.record(active);
    return output.at(0);
  };

  // A discarded recording never increments the device counter.
  run(1, 2, 1);
  run(1, 2, 2);
  run(1, 2, 3);
  TORCH_CHECK(evaluations == 4 && launches.item<int>() == 3);
  run(2, 2, 4);
  auto first = run(2, 2, 5);
  {
    const c10::cuda::CUDAStreamGuard other(c10::cuda::getStreamFromPool());
    previous.block(c10::cuda::getCurrentCUDAStream());
    auto next = run(2, 1, 6);
    TORCH_CHECK(next.item<int>() == 9 && first.item<int>() == 8);
    TORCH_CHECK(evaluations == 6 && launches.item<int>() == 6);
  }
  previous.block(stream);
  TORCH_CHECK(run(3, 2, 7).item<int>() == 13);
  TORCH_CHECK(evaluations == 7 && launches.item<int>() == 7);
}

int main() {
  if (!c10::cuda::device_count()) {
    return 77;
  }
  check_replay(c10::cuda::getStreamFromPool());
  // Kokkos can submit on a stream that synchronizes with the legacy stream.
  cudaStream_t stream;
  C10_CUDA_CHECK(cudaStreamCreate(&stream));
  check_replay(
      c10::cuda::getStreamFromExternal(stream, c10::cuda::current_device()));
  C10_CUDA_CHECK(cudaStreamDestroy(stream));
}
