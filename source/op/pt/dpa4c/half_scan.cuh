// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <c10/cuda/CUDAException.h>
#include <torch/types.h>

#include "device/cuda_device_profile.h"
#include "half_edge.cuh"

namespace deepmd_dpa4c {

// Host preparation and dispatch for the CUDA kernels in half_edge.cuh.
// A single run can retain the active half of each physical row. With
// several blocks and several runs, the backward reaches that run only
// after all intervening blocks, so it replays the same filter from CSR.
struct HalfScan : HalfRows {
  torch::Tensor storage;
  bool force_only = false, paired = false;
  using Launch = void (*)(const HalfScan&,
                          const Arguments&,
                          cudaStream_t,
                          FrameCheck);
  Launch launch = nullptr;

  template <class P, bool Modes = false>
  static void run(const HalfScan& h,
                  const Arguments& a,
                  cudaStream_t stream,
                  FrameCheck check) {
    const auto n = (a.node_count + kRowWarps - 1) / kRowWarps;
    const HalfRows rows = h;
    if (!a.force) {
      half_forward<P, Modes><<<n, kRowThreads, 0, stream>>>(a, rows);
    } else {
      if constexpr (Modes && HalfLayout<P>::ModeRow) {
        project_scalar_modes<P><<<n, kRowThreads, 0, stream>>>(a);
      }
      auto kernel = h.force_only ? half_backward<P, Modes, false, false>
                                 : half_backward<P, Modes, false, true>;
      if constexpr (!Modes && paired_layout<P>) {
        if (a.paired_adjoint) {
          kernel = h.force_only ? half_backward<P, Modes, true, false>
                                : half_backward<P, Modes, true, true>;
        }
      }
      kernel<<<n, kRowThreads, 0, stream>>>(a, rows, check);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  void prepare(int channels,
               int lmax,
               bool modes,
               long retained,
               const torch::TensorOptions& options) {
    visit_profile(channels, lmax, [&](auto profile) {
      using P = decltype(profile);
      launch = modes ? run<P, true> : run<P>;
      paired = !modes && paired_layout<P>;
    });
    if (launch && retained) {
      // Reuse CSR when caching the mode scan's rows would exceed L2.
      if (modes && retained > deepmd::current_device_caps().l2_bytes /
                                  long(sizeof(int)) / (stride + 1)) {
        return;
      }
      storage = torch::empty({retained * (stride + 1)}, options);
      degree = storage.data_ptr<int>();
      ids = reinterpret_cast<std::uint32_t*>(degree + retained);
    }
  }

  explicit operator bool() const { return launch != nullptr; }
  bool packed() const { return degree && paired; }

  void operator()(const Arguments& a,
                  cudaStream_t stream,
                  FrameCheck check = {}) const {
    launch(*this, a, stream, check);
  }
};

}  // namespace deepmd_dpa4c
