// SPDX-License-Identifier: LGPL-3.0-or-later
#include <algorithm>
#include <limits>
#include <type_traits>

#include "device/nv/workspace/workspace.h"
#include "frozen_weights.h"

namespace deepmd {
namespace {

using Index = std::int64_t;
constexpr int kTile = 16;

// Each thread visits the contraction in ascending order. FP32 products
// are exact in FP64, so the only intermediate rounding is the sum.
template <class Entry>
__global__ void compose_tiles(FrozenMatrix left,
                              FrozenMatrix right,
                              Entry* output,
                              Index stride) {
  __shared__ float a[kTile][kTile], b[kTile][kTile];
  const int x = threadIdx.x, y = threadIdx.y;
  const Index col = Index(blockIdx.x) * kTile + x;
  for (Index start = Index(blockIdx.y) * kTile; start < left.rows;
       start += Index(gridDim.y) * kTile) {
    const Index row = start + y;
    double value = 0.;
    for (Index k = 0; k < left.cols; k += kTile) {
      a[y][x] = row < left.rows && k + x < left.cols
                    ? left.data[row * left.cols + k + x]
                    : 0.f;
      b[y][x] = k + y < left.cols && col < right.cols
                    ? right.data[(k + y) * right.cols + col]
                    : 0.f;
      __syncthreads();
#pragma unroll
      for (int t = 0; t < kTile; ++t) {
        value = fma(double(a[y][t]), double(b[t][x]), value);
      }
      __syncthreads();
    }
    if (row < left.rows && col < right.cols) {
      const float high = float(value);
      auto& entry = output[row * stride + col];
      if constexpr (std::is_same_v<Entry, float>) {
        entry = high;
      } else {
        entry = {high, float(value - double(high))};
      }
    }
  }
}

}  // namespace

template <class Entry>
void compose_weights(cudaStream_t stream,
                     FrozenMatrix left,
                     FrozenMatrix right,
                     Entry* output,
                     Index stride) {
  workspace::require(left.rows >= 0 && left.cols >= 0 &&
                         right.rows >= left.cols && right.cols >= 0 &&
                         stride >= right.cols,
                     "Invalid frozen matrix dimensions or output stride");
  if (!left.rows || !right.cols) {
    return;
  }
  workspace::require(output && (!left.cols || (left.data && right.data)),
                     "Missing frozen matrix storage");
  constexpr Index bytes = std::numeric_limits<Index>::max();
  constexpr Index inputs = bytes / sizeof(float);
  constexpr Index entries = bytes / sizeof(Entry);
  const Index tiles = (right.cols - 1) / kTile + 1;
  workspace::require(left.rows <= entries / stride &&
                         left.cols <= inputs / left.rows &&
                         left.cols <= inputs / right.cols &&
                         tiles <= std::numeric_limits<int>::max(),
                     "Frozen matrix exceeds CUDA indexing limits");
  const dim3 grid(tiles, std::min<Index>((left.rows - 1) / kTile + 1, 65535));
  compose_tiles<<<grid, dim3(kTile, kTile), 0, stream>>>(left, right, output,
                                                         stride);
  workspace::check_cuda(cudaGetLastError());
}

template void compose_weights(
    cudaStream_t, FrozenMatrix, FrozenMatrix, float*, Index);
template void compose_weights(
    cudaStream_t, FrozenMatrix, FrozenMatrix, fp32::Compensated*, Index);

}  // namespace deepmd
