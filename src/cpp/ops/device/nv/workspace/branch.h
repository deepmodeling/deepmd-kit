// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAGuard.h>

#include "device/nv/workspace/cuda_execution_stream.h"

namespace deepmd {

// The order controls host submission only. Both streams depend on the
// caller's work at entry, so the device can run the two submissions together.
enum class BranchOrder { SideFirst, CallerFirst };

template <class Submit, class Local>
void enqueue_branch(c10::cuda::CUDAStream stream,
                    at::cuda::CUDAEvent& ready,
                    at::cuda::CUDAEvent& completed,
                    const Submit& submit,
                    const Local& local,
                    BranchOrder order = BranchOrder::SideFirst) {
  const auto caller = at::cuda::getCurrentCUDAStream(stream.device_index());
  ready.record(caller);
  if (order == BranchOrder::CallerFirst) {
    local();
  }
  cudaEvent_t done = nullptr;
  try {
    ready.block(stream);
    {
      const c10::cuda::CUDAStreamGuard guard(stream);
      submit();
      completed.record(stream);
      done = completed.event();
    }
    if (order == BranchOrder::SideFirst) {
      local();
    }
    completed.block(caller);
  } catch (...) {
    // Rejoin before the caller releases inputs or ends capture. If submission
    // failed before the completion record, reuse the fork event without
    // allocating resources or replacing the original exception.
    const CleanupDeviceGuard guard(stream.device_index());
    if (!done && cudaEventRecord(ready.event(), stream) == cudaSuccess) {
      done = ready.event();
    }
    if (done) {
      cudaStreamWaitEvent(caller, done, 0);
    }
    throw;
  }
}

}  // namespace deepmd
