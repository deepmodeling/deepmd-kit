// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <c10/core/Device.h>
#include <c10/core/DispatchKey.h>
#ifdef DEEPMD_TORCH_HAS_CUDA
#include <c10/cuda/CUDAFunctions.h>
#endif

#include <string_view>

#include "runtime/validation/error.h"

namespace deepmd::runtime {

struct DeviceSpec {
  DP_DeviceKind kind;
  std::string_view name;
  c10::DeviceType type;
  c10::DispatchKey key;
};

// Archive inspection is independent of the local build and visible devices.
inline constexpr DeviceSpec device_specs[] = {
    {DP_CPU, "cpu", c10::kCPU, c10::DispatchKey::CPU},
    {DP_CUDA, "cuda", c10::kCUDA, c10::DispatchKey::CUDA}};

inline DP_DeviceKind device_kind(std::string_view name, const std::string& id) {
  for (const auto& spec : device_specs) {
    if (spec.name == name) {
      return spec.kind;
    }
  }
  throw Failure(DP_INVALID_PROGRAM, "Unknown target device for " + id);
}

inline const DeviceSpec& device_spec(int32_t kind) {
  for (const auto& spec : device_specs) {
    if (spec.kind == kind) {
      return spec;
    }
  }
  throw Failure(DP_UNSUPPORTED, "Unsupported deployment device kind.");
}

inline DP_Device array_device(c10::Device device) {
  for (const auto& spec : device_specs) {
    if (spec.type == device.type()) {
      return {spec.kind, device.is_cpu() ? 0 : device.index()};
    }
  }
  throw Failure(DP_UNSUPPORTED, "Unsupported array device: " + device.str());
}

inline c10::Device execution_device(DP_Device device) {
  const auto& spec = device_spec(device.kind);
  if (spec.kind == DP_CPU) {
    require(device.index == 0, "The CPU device index must be zero.");
    return c10::Device(spec.type);
  }
#ifdef DEEPMD_TORCH_HAS_CUDA
  if (spec.kind == DP_CUDA) {
    require(device.index >= 0 && device.index < c10::cuda::device_count(),
            "CUDA device index is outside the visible device range.");
    return c10::Device(spec.type, static_cast<c10::DeviceIndex>(device.index));
  }
#endif
  throw Failure(DP_UNSUPPORTED, "Device is unavailable in this DeePMD build.");
}

}  // namespace deepmd::runtime
