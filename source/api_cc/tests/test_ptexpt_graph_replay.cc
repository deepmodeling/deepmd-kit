// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include "DeepPotPTExpt.h"

#if defined(BUILD_PYTORCH) && defined(DEEPMD_TORCH_HAS_CUDA) && BUILD_PT_EXPT
#include <stdexcept>

#include "../src/commonPTExpt.h"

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
#endif
