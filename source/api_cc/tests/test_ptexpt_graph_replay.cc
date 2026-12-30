// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include "DeepPotPTExpt.h"

#if defined(BUILD_PYTORCH) && defined(DEEPMD_TORCH_HAS_CUDA) && BUILD_PT_EXPT
#include <stdexcept>

#include "graph_replay.h"

TEST(PTExptGraphReplay, PartialCaptureDoesNotDisableAnotherLayout) {
  if (!torch::cuda::is_available()) {
    GTEST_SKIP() << "CUDA is required";
  }
  deepmd::ptexpt::GraphReplay replay;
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
}

TEST(PTExptGraphReplay, ProducerRecapturesChangedOutputs) {
  if (!torch::cuda::is_available()) {
    GTEST_SKIP() << "CUDA is required";
  }
  using Replay = deepmd::ptexpt::GraphReplay;
  auto output = torch::zeros({3}, torch::TensorOptions().device(torch::kCUDA));
  const auto device = output.get_device();
  const auto stream = c10::cuda::getCurrentCUDAStream(device);
  at::cuda::CUDAEvent done;
  Replay replay(done);
  void* bound = nullptr;
  const Replay::Producer producer{&bound, [](void* context, void* stream) {
                                    *static_cast<void**>(context) = stream;
                                  }};

  for (int i = 0; i < 3; ++i) {
    const auto before = replay.revision();
    replay.invalidate(Replay::Pool::Retain);
    const auto retired = replay.revision();
    EXPECT_EQ(retired, before + (i != 0));
    auto slot = output.select(0, i);
    auto evaluate = [&] { slot.add_(torch::full_like(slot, i + 1)); };
    replay.warmup(evaluate, producer);
    EXPECT_EQ(replay.revision(), retired);
    ASSERT_TRUE(replay.capture(device, evaluate, producer));
    EXPECT_EQ(replay.revision(), retired + 1);
    EXPECT_EQ(bound, nullptr);
    // A rank can retire a capture before its first collective launch.
    if (i != 1) {
      replay.replay();
    }
    done.record(stream);
    EXPECT_EQ(replay.revision(), retired + 1);
  }
  const auto active = replay.revision();
  replay.invalidate();
  EXPECT_EQ(replay.revision(), active + 1);
  replay.invalidate();
  EXPECT_EQ(replay.revision(), active + 1);
  EXPECT_TRUE(torch::equal(output.cpu(), torch::tensor({2.0f, 2.0f, 6.0f})));
}
#endif
