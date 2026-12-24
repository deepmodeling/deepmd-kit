// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/cuda/CUDAContext.h>
#include <torch/version.h>

#include "cublaslt_train.cuh"

namespace deepmd::training {

// ATen owns the handle for the guarded device. A cuBLAS handle embeds
// a cuBLASLt handle on platforms without a separate ATen accessor.
inline cublasLtHandle_t current_lt_handle() {
#if !defined(_MSC_VER) &&       \
    (TORCH_VERSION_MAJOR > 2 || \
     (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 3))
  return at::cuda::getCurrentCUDABlasLtHandle();
#else
  return reinterpret_cast<cublasLtHandle_t>(
      at::cuda::getCurrentCUDABlasHandle());
#endif
}

}  // namespace deepmd::training
