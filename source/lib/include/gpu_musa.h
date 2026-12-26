// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <musa_runtime.h>

#include "errors.h"

#if defined(__FAST_MATH__) || defined(__FLUSH_TO_ZERO__)
#error "DeePMD MUSA kernels require precise math and gradual underflow"
#endif

#define gpuGetLastError musaGetLastError
#define gpuDeviceSynchronize musaDeviceSynchronize
#define gpuMemcpy musaMemcpy
#define gpuMemcpyDeviceToHost musaMemcpyDeviceToHost
#define gpuMemcpyHostToDevice musaMemcpyHostToDevice
#define gpuMemset musaMemset

namespace deepmd {
inline void check_musa(musaError_t status, const char* operation) {
  if (status == musaSuccess) {
    return;
  }
  const auto message =
      std::string(operation) + ": " + musaGetErrorString(status);
  if (status == musaErrorMemoryAllocation) {
    throw deepmd_exception_oom(message);
  }
  throw deepmd_exception(message);
}
}  // namespace deepmd

#define DPErrcheck(operation) ::deepmd::check_musa((operation), #operation)
