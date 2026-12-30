// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

namespace deepmd {

// Add the screened pair energy of each owned center from its physical
// destination row. The type count includes padding. A table of coefficient
// residuals selects compensated evaluation.
void add_pair_energy(cudaStream_t stream,
                     std::int64_t owned,
                     const std::int64_t* ptr,
                     const void* src,
                     bool compact,
                     const float* vector,
                     const std::int64_t* types,
                     std::int64_t type_count,
                     const int* mask,
                     const float* table,
                     const float* errors,
                     double* energy);

}  // namespace deepmd
