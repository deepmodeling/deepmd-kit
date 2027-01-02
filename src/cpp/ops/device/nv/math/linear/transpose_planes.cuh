// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace deepmd {

inline constexpr int kTransposeTile = 32;
inline constexpr int kTransposeThreadsY = 8;

// A warp moves a contiguous row in each direction. The extra shared
// column keeps transposed reads on distinct banks. The output pitch can
// include zero padding for vector loads past the last input row.
template <class Index>
__device__ __forceinline__ void transpose_tile(const float* input,
                                               float* output,
                                               Index rows,
                                               Index cols,
                                               Index ld,
                                               Index pitch,
                                               Index row0,
                                               Index col0) {
  __shared__ float tile[kTransposeTile][kTransposeTile + 1];
  const int lane = threadIdx.x;
#pragma unroll
  for (int offset = 0; offset < kTransposeTile; offset += kTransposeThreadsY) {
    const int i = threadIdx.y + offset;
    const Index row = row0 + i, col = col0 + lane;
    tile[i][lane] =
        row < rows && col < cols ? input[int64_t(row) * ld + col] : 0.f;
  }
  __syncthreads();
#pragma unroll
  for (int offset = 0; offset < kTransposeTile; offset += kTransposeThreadsY) {
    const int i = threadIdx.y + offset;
    const Index row = row0 + lane, col = col0 + i;
    if (row < pitch && col < cols) {
      output[int64_t(col) * pitch + row] = tile[lane][i];
    }
  }
}

static __global__ void transpose_tiles(const float* input,
                                       float* output,
                                       int64_t rows,
                                       int64_t cols,
                                       int64_t ld,
                                       int64_t stride) {
  const int64_t plane = blockIdx.z;
  transpose_tile(input + plane * stride, output + plane * rows * cols, rows,
                 cols, ld, rows, int64_t(blockIdx.y) * kTransposeTile,
                 int64_t(blockIdx.x) * kTransposeTile);
}

// Input planes can be strided or broadcast. The transposed planes are dense.
static inline void transpose_planes(const float* input,
                                    float* output,
                                    int64_t rows,
                                    int64_t cols,
                                    int64_t count,
                                    int64_t ld,
                                    int64_t stride,
                                    cudaStream_t stream) {
  if (!rows || !cols || !count) {
    return;
  }
  const dim3 grid((cols + kTransposeTile - 1) / kTransposeTile,
                  (rows + kTransposeTile - 1) / kTransposeTile, count);
  const dim3 block(kTransposeTile, kTransposeThreadsY);
  transpose_tiles<<<grid, block, 0, stream>>>(input, output, rows, cols, ld,
                                              stride);
}

}  // namespace deepmd
