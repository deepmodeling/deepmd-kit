// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace deepmd {

// Each plane has the same footprint in both directions. The extra
// shared column separates successive rows across the banks.
static __global__ void transpose_tiles(const float* input,
                                       float* output,
                                       int64_t rows,
                                       int64_t cols,
                                       int64_t ld,
                                       int64_t stride) {
  __shared__ float tile[32][33];
  const int64_t x = int64_t(blockIdx.x) * 32, y = int64_t(blockIdx.y) * 32;
  const int64_t base = int64_t(blockIdx.z) * rows * cols;
  const int lane = threadIdx.x;
#pragma unroll
  for (int i = threadIdx.y; i < 32; i += 8) {
    if (x + lane < cols && y + i < rows) {
      tile[i][lane] =
          input[int64_t(blockIdx.z) * stride + (y + i) * ld + x + lane];
    }
  }
  __syncthreads();
#pragma unroll
  for (int i = threadIdx.y; i < 32; i += 8) {
    if (x + i < cols && y + lane < rows) {
      output[base + (x + i) * rows + y + lane] = tile[lane][i];
    }
  }
}

static inline void transpose_planes(const float* input,
                                    float* output,
                                    int64_t rows,
                                    int64_t cols,
                                    int64_t count,
                                    int64_t ld,
                                    int64_t stride,
                                    cudaStream_t stream) {
  const dim3 grid((cols + 31) / 32, (rows + 31) / 32, count);
  transpose_tiles<<<grid, dim3(32, 8), 0, stream>>>(input, output, rows, cols,
                                                    ld, stride);
}

}  // namespace deepmd
