// SPDX-License-Identifier: LGPL-3.0-or-later
#include <ATen/ops/empty.h>

#include "runtime/storage/views.h"

namespace {
using namespace deepmd::runtime;

template <typename F>
void rejects(DP_Status expected, F run) {
  try {
    run();
  } catch (const deepmd::Failure& failure) {
    TORCH_CHECK(failure.status == expected, failure.what());
    return;
  }
  TORCH_CHECK(false, "Unexpectedly accepted an invalid device.");
}

void check_empty(DP_Device target) {
  const int64_t shape[] = {0, 3};
  DP_Layout layout{target, DP_FLOAT32, 2, shape, nullptr, 0};
  const auto device = execution_device(target);
  const auto rows = borrow(nullptr, layout, device);
  TORCH_CHECK(rows.device() == device);
  const auto output = view(rows, DP_FLOAT32);
  TORCH_CHECK(output.layout.device.kind == target.kind &&
              output.layout.device.index == target.index);
  ++layout.device.index;
  rejects(DP_INVALID_ARGUMENT, [&] { borrow(nullptr, layout, device); });
}
}  // namespace

int main() {
  // A CUDA declaration can be inspected without a CUDA runtime.
  TORCH_CHECK(device_kind("cuda", "entry") == DP_CUDA);
  rejects(DP_INVALID_PROGRAM, [] { device_kind("cuda:0", "entry"); });
  rejects(DP_UNSUPPORTED, [] { execution_device({-1, 0}); });
  rejects(DP_INVALID_ARGUMENT, [] { execution_device({DP_CPU, 1}); });
  rejects(DP_UNSUPPORTED, [] { view(at::empty({0}, at::kMeta), DP_FLOAT32); });
  check_empty({DP_CPU, 0});
#ifdef DEEPMD_TORCH_HAS_CUDA
  const auto count = c10::cuda::device_count();
  rejects(DP_INVALID_ARGUMENT, [=] { execution_device({DP_CUDA, count}); });
  if (count == 0) {
    return 77;
  }
  check_empty({DP_CUDA, 0});
#else
  rejects(DP_UNSUPPORTED, [] { execution_device({DP_CUDA, 0}); });
#endif
}
