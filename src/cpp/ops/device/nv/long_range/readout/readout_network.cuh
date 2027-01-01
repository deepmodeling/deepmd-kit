// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/ops/empty.h>

#include <cstdint>
#include <type_traits>
#include <vector>

#include "device/nv/dispatch/device_profile.h"
#include "device/nv/math/linear/simt_gemm.cuh"
#include "device/nv/math/reduction.cuh"
#include "readout.h"

namespace deepmd::long_range::readout {
// Independent feature readouts may use a local affine network. The
// descriptor fitting runs own their activation and gating conventions.
// Non-owning FP32 view of a row-major (in, out) matrix. The bias and
// per-channel timestep are optional. For a GLU, out counts both halves.
struct Layer {
  const float *w, *b, *dt;
  int in, out;
};

namespace {
using Index = std::int64_t;

constexpr int kThreads = 256;

inline Index blocks(Index n) { return (n + kThreads - 1) / kThreads; }

__device__ __forceinline__ Index row_index() {
  return Index(blockIdx.x) * blockDim.x + threadIdx.x;
}

// The transpose folds the residual gradient into the product before
// accumulating into a strided descriptor tile. A doubled residual width
// contributes one gradient from each copy of the input.
struct Product {
  const float *x, *w, *bias, *skip;
  float* y;
  Index rows, input_stride, output_stride;
  int inner, width, skip_stride;
  bool add;

  __device__ __forceinline__ void store(Index i, int j, float value) const {
    if (bias) {
      value += bias[j];
    }
    if (skip) {
      value += skip[i * skip_stride + j];
      if (skip_stride != width) {
        value += skip[i * skip_stride + width + j];
      }
    }
    auto& result = y[i * output_stride + j];
    result = add ? result + value : value;
  }
};

template <bool Reverse, bool Aligned, class Tile>
__global__ void __launch_bounds__(Tile::threads, Tile::min_blocks)
    affine_kernel(Product p) {
  using namespace deepmd_gemm;
  __shared__ __align__(16) GemmStorage<Tile> store;
  const auto tile = tile_index<Tile>(p.width);
  const auto lane = lane_origin<Tile>();
  InputStager<Tile, Aligned> a(p.x, tile.row0, p.rows, p.inner, p.input_stride);
  using AlignedWeight = std::conditional_t<Reverse, WeightTransposeStager<Tile>,
                                           WeightStager<Tile>>;
  using Weight = std::conditional_t<Aligned, AlignedWeight,
                                    ScalarWeightStager<Tile, Reverse>>;
  Weight b{p.w, tile.col0, p.inner, p.width};
  Accumulators<Tile> result;
  gemm_mainloop<Tile, true>(store, a, b, p.inner, lane, result);
#pragma unroll
  for (int i = 0; i < Tile::tm; ++i) {
    const auto row = tile.row0 + accumulator_row<Tile>(lane, i);
#pragma unroll
    for (int j = 0; j < Tile::tn; ++j) {
      const int col = tile.col0 + accumulator_col<Tile>(lane, j / 4) + j % 4;
      if (row < p.rows && col < p.width) {
        p.store(row, col, result[i][j]);
      }
    }
  }
}

template <bool Reverse>
__global__ void scalar_head(Product p) {
  const Index row = row_index() / 32;
  const int lane = threadIdx.x % 32;
  if (row >= p.rows) {
    return;
  }
  const float* x = p.x + row * p.input_stride;
  if constexpr (Reverse) {
    for (int j = lane; j < p.width; j += 32) {
      p.store(row, j, x[0] * p.w[j]);
    }
  } else {
    float sum = 0;
    for (int j = lane; j < p.inner; j += 32) {
      sum += x[j] * p.w[j];
    }
    sum = warp_reduce(sum);
    if (!lane) {
      p.store(row, 0, sum);
    }
  }
}

// Zero strides select packed rows. An explicit target stride accumulates
// the product into the destination instead of overwriting it.
template <bool Reverse = false>
void affine(cudaStream_t stream,
            Index rows,
            Layer l,
            const float* x,
            Index stride,
            float* out,
            Index target_stride = 0,
            const float* skip = nullptr) {
  const int inner = Reverse ? l.out : l.in;
  const int width = Reverse ? l.in : l.out;
  const Product p{x,
                  l.w,
                  Reverse ? nullptr : l.b,
                  skip,
                  out,
                  rows,
                  stride ? stride : inner,
                  target_stride ? target_stride : width,
                  inner,
                  width,
                  l.out,
                  target_stride != 0};
  using deepmd_gemm::GemmTile;
  using Wide = GemmTile<64, 64, 8, 4, 16, 2, 2, 3>;
  if (l.out == 1 && !l.b) {
    scalar_head<Reverse><<<blocks(rows * 32), kThreads, 0, stream>>>(p);
  } else if ((uintptr_t(x) | uintptr_t(l.w)) % 16 ||
             (p.input_stride | inner | width) % 4) {
    using Tile = GemmTile<32, 64, 4, 4, 16, 2, 2, 2>;
    affine_kernel<Reverse, false, Tile>
        <<<Tile::blocks(rows, width), Tile::threads, 0, stream>>>(p);
  } else if (Wide::blocks(rows, width) < current_device_caps().sm_count) {
    // Smaller tiles expose more blocks without splitting the contraction.
    using Tile = GemmTile<32, 32, 2, 4, 16, 4, 1, 4>;
    affine_kernel<Reverse, true, Tile>
        <<<Tile::blocks(rows, width), Tile::threads, 0, stream>>>(p);
  } else {
    affine_kernel<Reverse, true, Wide>
        <<<Wide::blocks(rows, width), Wide::threads, 0, stream>>>(p);
  }
}

inline bool residual(Layer l) { return l.out == l.in || l.out == 2LL * l.in; }

// A GLU computes value * tanh(gate). A plain tanh layer supports a
// per-channel timestep and an identity or duplicated residual. The reverse
// pass reads the activated gate and, for a GLU, the unmodified value.
template <bool Gated, bool Reverse>
__global__ void local_activation(Index size,
                                 Layer layer,
                                 const float* x,
                                 Index stride,
                                 float* pre,
                                 float* hidden,
                                 bool skip) {
  const Index i = row_index();
  if (i >= size) {
    return;
  }
  const int width = Gated ? layer.out / 2 : layer.out;
  const Index row = i / width;
  const int j = i % width;
  float* values = pre + row * layer.out;
  auto& gate = values[j + (Gated ? width : 0)];
  const float scale = layer.dt ? layer.dt[j] : 1.f;
  if constexpr (Reverse) {
    const float grad = hidden[i];
    const float slope =
        grad * (Gated ? values[j] : scale) * (1.f - gate * gate);
    if constexpr (Gated) {
      values[j] = grad * gate;
    }
    gate = slope;
  } else {
    gate = tanhf(gate);
    const float base = skip ? x[row * stride + j % layer.in] : 0.f;
    hidden[i] = (Gated ? values[j] : scale) * gate + base;
  }
}

// The last layer is linear. A non-null seed requests a pullback whether
// or not the output is materialized. Each transpose replaces the preceding
// hidden activation, except the first, which adds to the descriptor gradient.
template <bool Gated>
void local_readout(cudaStream_t stream,
                   const std::vector<Layer>& layers,
                   const FeatureReadout::Features& tile,
                   const at::TensorOptions& options,
                   float* output,
                   float* seed = nullptr,
                   FeatureReadout::Gradient gradient = {}) {
  const Index rows = tile.count;
  if (!rows) {
    return;
  }
  const int count = layers.size() - 1;
  Index columns = 0;
  for (int i = 0; i < count; ++i) {
    columns += Index(layers[i].out) + layers[i + 1].in;
  }
  auto storage = at::empty({rows, columns}, options);
  auto* cursor = storage.data_ptr<float>();
  const float* x = tile.descriptor;
  for (int i = 0; i < count; ++i) {
    const auto l = layers[i];
    const Index size = rows * layers[i + 1].in;
    const Index pitch = i ? l.in : tile.stride;
    auto* pre = cursor;
    auto* hidden = pre + rows * l.out;
    affine(stream, rows, l, x, pitch, pre);
    local_activation<Gated, false><<<blocks(size), kThreads, 0, stream>>>(
        size, l, x, pitch, pre, hidden, !Gated && residual(l));
    x = hidden;
    cursor = hidden + size;
  }
  if (output) {
    affine(stream, rows, layers.back(), x, count ? 0 : tile.stride, output);
  }
  if (!seed) {
    return;
  }
  float* dy = seed;
  for (int i = count; i >= 0; --i) {
    const auto l = layers[i];
    const float* input = dy;
    if (i < count) {
      const Index size = rows * layers[i + 1].in;
      cursor -= rows * l.out + size;
      local_activation<Gated, true><<<blocks(size), kThreads, 0, stream>>>(
          size, l, nullptr, 0, cursor, dy, false);
      input = cursor;
    }
    auto* dx = i ? cursor - rows * l.in : gradient.descriptor;
    const bool skip = !Gated && i < count && residual(l);
    affine<true>(stream, rows, l, input, 0, dx, i ? 0 : gradient.stride,
                 skip ? dy : nullptr);
    dy = dx;
  }
}

}  // namespace
}  // namespace deepmd::long_range::readout
