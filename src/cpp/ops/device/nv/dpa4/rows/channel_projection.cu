// SPDX-License-Identifier: LGPL-3.0-or-later
// Each channel dot belongs to one thread. The order of the FP32 fused
// multiply-adds depends only on the contraction axis, even when migration
// changes the number or order of rows or the alignment of a feature view.
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include "device/nv/dispatch/launch_check.h"
#include "device/nv/math/linear/simt_gemm.cuh"
#include "device/nv/registration/operators.h"

namespace {
using namespace deepmd_gemm;
using Tile = GemmTile<32, 32, 4, 4, 8, 2, 1, 3>;

template <bool Vector, bool Reverse>
__global__ void project(const float* x,
                        const float* weight,
                        float* y,
                        int64_t rows,
                        int inner,
                        int width,
                        int64_t pitch,
                        int64_t row_stride,
                        int64_t col_stride) {
  __shared__ GemmStorage<Tile> storage;
  const auto tile = tile_index<Tile>(width);
  const auto lane = lane_origin<Tile>();
  InputStager<Tile, Vector, false> input(x, tile.row0, rows, inner, pitch);
  using Dense = std::conditional_t<Reverse, WeightTransposeStager<Tile>,
                                   WeightStager<Tile>>;
  using Weight =
      std::conditional_t<Vector, Dense, ScalarWeightStager<Tile, Reverse>>;
  Weight w{weight, tile.col0, inner, width};
  Accumulators<Tile> sums;
  gemm_mainloop<Tile, true>(storage, input, w, inner, lane, sums);
#pragma unroll
  for (int i = 0; i < Tile::tm; ++i) {
    const auto row = tile.row0 + accumulator_row<Tile>(lane, i);
#pragma unroll
    for (int j = 0; j < Tile::tn; ++j) {
      const int col = tile.col0 + accumulator_col<Tile>(lane, j / 4) + j % 4;
      if (row < rows && col < width) {
        y[row * row_stride + col * col_stride] = sums[i][j];
      }
    }
  }
}

at::Tensor projection(const at::Tensor& a, const at::Tensor& b, bool left) {
  TORCH_CHECK(
      a.is_cuda() && a.device() == b.device() &&
          a.scalar_type() == at::kFloat && b.scalar_type() == at::kFloat,
      "Channel projections require float32 matrices on one CUDA device");
  TORCH_CHECK(a.dim() == b.dim() &&
                  (a.dim() == 2 ||
                   (a.dim() == 3 && a.size(0) == 1 && b.size(0) == 1)) &&
                  a.size(-1) == b.size(-2),
              "Expected compatible matrices or a single batch, got ", a.sizes(),
              " and ", b.sizes());
  const c10::cuda::CUDAGuard guard(a.device());
  auto shape = a.sizes().vec();
  shape.back() = b.size(-1);
  auto result = at::empty(shape, a.options());
  if (!result.numel()) {
    return result;
  }
  if (!a.size(-1)) {
    return result.zero_();
  }

  // For W @ G.T the same kernel computes G @ W.T and stores the result
  // directly into the transposed view of the contiguous output.
  auto x = left ? b.transpose(-2, -1) : a;
  auto w = left ? a.transpose(-2, -1) : b;
  auto y = left ? result.transpose(-2, -1) : result;
  const auto rows = x.size(-2), inner = x.size(-1), width = w.size(-1);
  TORCH_CHECK(
      inner <= INT_MAX - 2 * Tile::depth && width <= INT_MAX - Tile::cols,
      "Channel dimensions exceed CUDA projection limits");
  const bool reverse =
      !w.is_contiguous() && w.transpose(-2, -1).is_contiguous();
  if (!reverse) {
    w = w.contiguous();
  }
  if (x.stride(-1) != 1) {
    x = x.contiguous();
  }
  const auto blocks = Tile::blocks(rows, width);
  TORCH_CHECK(blocks <= INT_MAX, "Projection needs too many CUDA blocks");
  const auto* input = x.const_data_ptr<float>();
  const auto* weight = w.const_data_ptr<float>();
  const bool vector = inner % 4 == 0 && width % 4 == 0 &&
                      x.stride(-2) % 4 == 0 &&
                      (reinterpret_cast<uintptr_t>(input) & 15) == 0 &&
                      (reinterpret_cast<uintptr_t>(weight) & 15) == 0;
  auto stream = c10::cuda::getCurrentCUDAStream();
  auto launch = [&](auto transposed) {
    constexpr bool transpose = decltype(transposed)::value;
    auto kernel = vector ? project<true, transpose> : project<false, transpose>;
    kernel<<<blocks, Tile::threads, 0, stream>>>(
        input, weight, y.mutable_data_ptr<float>(), rows, inner, width,
        x.stride(-2), y.stride(-2), y.stride(-1));
  };
  if (reverse) {
    launch(std::true_type{});
  } else {
    launch(std::false_type{});
  }
  dpa4::check_launch("dpa4_channel_projection");
  return result;
}
}  // namespace

namespace deepmd {
void register_cuda_channel_projection(torch::Library& definitions,
                                      torch::Library& cuda) {
  definitions.def(
      "dpa4_channel_projection(Tensor a, Tensor b, bool left) -> Tensor");
  cuda.impl("dpa4_channel_projection", TORCH_FN(projection));
}
}  // namespace deepmd
