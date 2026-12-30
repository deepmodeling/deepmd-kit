// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <hip/hip_runtime.h>

#define gpuGetLastError hipGetLastError
#define gpuGetErrorString hipGetErrorString
#define gpuDeviceSynchronize hipDeviceSynchronize
#define gpuGetDeviceCount hipGetDeviceCount
#define gpuSetDevice hipSetDevice
#define gpuMalloc hipMalloc
#define gpuFree hipFree
#define gpuMemcpy hipMemcpy
#define gpuMemcpyDeviceToHost hipMemcpyDeviceToHost
#define gpuMemcpyHostToDevice hipMemcpyHostToDevice
#define gpuMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define gpuMemset hipMemset
#define gpuMemsetAsync hipMemsetAsync

namespace deepmd {
using GpuStream = hipStream_t;

namespace detail {
using GpuError = hipError_t;
constexpr auto kGpuSuccess = hipSuccess;
constexpr auto kGpuOutOfMemory = hipErrorOutOfMemory;
constexpr auto kGpuRuntime = "HIP";
}  // namespace detail
}  // namespace deepmd

#include "gpu_common.h"
