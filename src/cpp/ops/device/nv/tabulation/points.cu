// SPDX-License-Identifier: LGPL-3.0-or-later
#include <c10/cuda/CUDAException.h>

#include <climits>

#include "tabulation/points.h"

namespace deepmd::spline {
namespace {

constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = 4;

// Each thread owns one column at a time. Short embeddings share a block
// across several rows, while wide embeddings reuse the row's stencil.
template <Pass pass, Grid grid, typename T>
__global__ void evaluate_rows(Lookup<grid, T> lookup) {
  const auto& [layout, table, x, count, width, vectors, scalars] = lookup;
  for (std::int64_t i = std::int64_t(blockIdx.x) * blockDim.y + threadIdx.y;
       i < count; i += std::int64_t(gridDim.x) * blockDim.y) {
    const auto point = layout.locate(x[i]);
    const T* row = table + 6 * point.index * width;
    for (int k = threadIdx.x; k < width; k += blockDim.x) {
      const T* coeff = row + 6 * k;
      vectors[i * width + k] = pass == Pass::Value
                                   ? point.value(coeff)
                                   : scalars[i] * point.slope(coeff);
    }
  }
}

// Each warp contracts the upstream columns into one input gradient.
template <Grid grid, typename T>
__global__ void pullback(Lookup<grid, T> lookup) {
  const auto& [layout, table, x, count, width, vectors, scalars] = lookup;
  const int lane = threadIdx.x % kWarpSize;
  const int warp = threadIdx.x / kWarpSize;
  for (std::int64_t i = std::int64_t(blockIdx.x) * kWarpsPerBlock + warp;
       i < count; i += std::int64_t(gridDim.x) * kWarpsPerBlock) {
    const auto point = layout.locate(x[i]);
    const T* row = table + 6 * point.index * width;
    T sum = 0;
    for (int k = lane; k < width; k += kWarpSize) {
      sum += vectors[i * width + k] * point.slope(row + 6 * k);
    }
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
      sum += __shfl_down_sync(0xffffffffu, sum, offset);
    }
    if (lane == 0) {
      scalars[i] = sum;
    }
  }
}

int blocks(std::int64_t count, int rows) {
  const auto size = 1 + (count - 1) / rows;
  return size > INT_MAX ? INT_MAX : static_cast<int>(size);
}

}  // namespace

template <Grid grid, typename T>
void evaluate_cuda(Pass pass,
                   const Lookup<grid, T>& lookup,
                   cudaStream_t stream) {
  if (pass == Pass::Pullback) {
    pullback<<<blocks(lookup.count, kWarpsPerBlock), kWarpSize * kWarpsPerBlock,
               0, stream>>>(lookup);
  } else {
    constexpr int max_columns = 16;
    const int columns = lookup.width < max_columns ? lookup.width : max_columns;
    const int rows = 256 / columns;
    const dim3 block(columns, rows);
    const auto size = blocks(lookup.count, rows);
    if (pass == Pass::Value) {
      evaluate_rows<Pass::Value><<<size, block, 0, stream>>>(lookup);
    } else {
      evaluate_rows<Pass::Directional><<<size, block, 0, stream>>>(lookup);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template void evaluate_cuda(Pass,
                            const Lookup<Grid::Radial, float>&,
                            cudaStream_t);
template void evaluate_cuda(Pass,
                            const Lookup<Grid::Radial, double>&,
                            cudaStream_t);
template void evaluate_cuda(Pass,
                            const Lookup<Grid::Angular, float>&,
                            cudaStream_t);
template void evaluate_cuda(Pass,
                            const Lookup<Grid::Angular, double>&,
                            cudaStream_t);

}  // namespace deepmd::spline
