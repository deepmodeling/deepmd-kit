// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <c10/cuda/CUDAException.h>
#include <torch/types.h>

#include <algorithm>
#include <cmath>

#include "device/cuda_device_profile.h"
#include "half_edge.cuh"
#include "radial_hermite.h"

namespace deepmd_dpa4c {

// Host preparation and dispatch for the CUDA kernels in half_edge.cuh.
inline torch::Tensor hermite_suffix(const torch::Tensor& table,
                                    const torch::Tensor& pair_film,
                                    const Arguments& args) {
  if (!std::isnormal(args.table_stride) || !std::isnormal(args.rcut)) {
    return {};
  }
  // The validated cache is (ordered pairs, channels, scale/bias).
  const int channels = args.table_width;
  const auto film = pair_film.cpu().abs().amax(0);
  const auto source = table.cpu();
  auto result = torch::empty({table.size(0), 4 * channels}, source.options());
  int first = static_cast<int>(table.size(0));
  while (first > 0 &&
         radial::reduce_interval(
             source.data_ptr<float>() + 6L * channels * (first - 1),
             result.data_ptr<float>() + 4L * channels * (first - 1), first - 1,
             args.table_stride, args.rcut, film.data_ptr<float>(), channels)) {
    --first;
  }
  if (first == table.size(0)) {
    return {};
  }
  return result.narrow(0, first, table.size(0) - first).to(table.device());
}

// A single run can retain the active half of each physical row. With
// several blocks and several runs, the backward reaches that run only
// after all intervening blocks, so it replays the same filter from CSR.
struct HalfScan : HalfRows {
  torch::Tensor storage, coefficients;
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

  void use_table(const torch::Tensor& suffix, int intervals) {
    if (suffix.defined()) {
      coefficients = suffix;
      cubic = {reinterpret_cast<const float4*>(coefficients.data_ptr<float>()),
               static_cast<int>(intervals - coefficients.size(0))};
    }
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
