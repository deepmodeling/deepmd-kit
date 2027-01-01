// SPDX-License-Identifier: LGPL-3.0-or-later

#pragma once

#include <c10/util/Exception.h>
#include <cuda_runtime.h>

namespace dpa4 {

inline void check_launch(const char* operation) {
  const cudaError_t error = cudaGetLastError();
  TORCH_CHECK(error == cudaSuccess, operation, ": ", cudaGetErrorString(error));
}

}  // namespace dpa4
