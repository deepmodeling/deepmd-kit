// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#ifdef DEEPMD_TORCH_HAS_CUDA
#include <torch/torch.h>

#include <stdexcept>
#include <vector>

#include "graph_replay.h"

TEST(GraphReplay, PartialCaptureDoesNotDisableAnotherLayout) {
  if (!torch::cuda::is_available()) {
    GTEST_SKIP() << "CUDA is required";
  }
  deepmd::runtime::GraphReplay replay;
  auto output = torch::zeros({1}, torch::TensorOptions().device(torch::kCUDA));
  int evaluations = 0;
  auto evaluate = [&]() {
    ++evaluations;
    output.add_(torch::ones_like(output));
    if (evaluations == 2) {
      throw std::runtime_error("interrupted evaluation");
    }
  };

  // A partial graph never executes. The failed call and the next call of
  // this layout evaluate eagerly, updating the output exactly once each.
  const auto device = output.get_device();
  // Capture and failed-capture cleanup own only their private pool. Cached
  // blocks on a second device can still back work on its default stream.
  const bool two_devices = torch::cuda::device_count() > 1;
  const int other = device == 0 ? 1 : 0;
  auto reserved = [other] {
    return c10::cuda::CUDACachingAllocator::getDeviceStats(other)
        .reserved_bytes[0]
        .current;
  };
  if (two_devices) {
    auto scratch =
        torch::empty({1 << 22}, output.options().device(torch::kCUDA, other));
  }
  const auto before = two_devices ? reserved() : 0;
  for (int i = 0; i < 3; ++i) {
    replay.run({1}, device, evaluate);
  }
  EXPECT_EQ(evaluations, 4);
  EXPECT_EQ(output.item<float>(), 3.0f);

  // Warm, capture, replay. Only the first two execute the host callback.
  for (int i = 0; i < 3; ++i) {
    replay.run({2}, device, evaluate);
  }
  EXPECT_EQ(evaluations, 6);
  EXPECT_EQ(output.item<float>(), 6.0f);
  if (two_devices) {
    EXPECT_EQ(reserved(), before);
  }
}

TEST(GraphReplay, ProducerRecapturesChangedOutputs) {
  if (!torch::cuda::is_available()) {
    GTEST_SKIP() << "CUDA is required";
  }
  using Replay = deepmd::runtime::GraphReplay;
  auto output = torch::zeros({3}, torch::TensorOptions().device(torch::kCUDA));
  const auto device = output.get_device();
  const auto stream = c10::cuda::getCurrentCUDAStream(device);
  at::cuda::CUDAEvent done;
  Replay replay(done);
  std::vector<void*> bindings;
  const Replay::Producer producer{
      &bindings, [](void* context, void* bound) {
        static_cast<std::vector<void*>*>(context)->push_back(bound);
      }};

  for (int i = 0; i < 3; ++i) {
    replay.invalidate(Replay::Pool::Retain);
    auto slot = output.select(0, i);
    auto evaluate = [&] { slot.add_(torch::full_like(slot, i + 1)); };
    replay.warmup(evaluate, producer);
    bindings.clear();
    void* recording = nullptr;
    auto record = [&] {
      recording = c10::cuda::getCurrentCUDAStream(device).stream();
      evaluate();
    };
    ASSERT_TRUE(replay.capture(device, record, producer));
    ASSERT_NE(recording, nullptr);
    EXPECT_EQ(bindings, (std::vector<void*>{recording, nullptr}));
    // A rank can retire a capture before its first collective launch.
    if (i != 1) {
      replay.replay();
    }
    done.record(stream);
  }
  replay.invalidate();
  EXPECT_TRUE(torch::equal(output.cpu(), torch::tensor({2.0f, 2.0f, 6.0f})));
}
#endif
