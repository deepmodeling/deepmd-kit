// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <stdexcept>
#include <type_traits>

#include "device/nv/dispatch/hw_dispatch.cuh"
#include "math_utils.cuh"
#include "radial_mlp.h"

namespace deepmd::training::radial_mlp {

constexpr int N_RBF = 16;
constexpr int WARP_SIZE = 32;
constexpr unsigned FULL_MASK = 0xFFFFFFFFu;

// Each block processes one network. The second grid dimension batches
// networks with a common hidden width and, for gradients, output width.
template <class T>
struct Batch {
  static constexpr int capacity = 3;
  T br[capacity];
  const int* pair_count;
};

struct Projection {
  const float *x, *centers, *w0, *w1, *w2;
  float *value, *slope;
  float coeff;
  int c_out;
};

struct WeightVjp {
  const float *x, *centers, *w0, *w1, *w2;
  const float *value_grad, *slope_grad;
  double *dw0, *dw1, *dw2;
  float coeff;
};

using Projections = Batch<Projection>;
using WeightGradients = Batch<WeightVjp>;

template <class Pack>
inline void launch(void (*kernel)(Pack, Index),
                   int threads,
                   int tile,
                   size_t smem,
                   const Pack& pack,
                   int count,
                   Index rows,
                   cudaStream_t stream) {
  const int resident = resident_blocks(kernel, threads, smem);
  require(resident > 0, "Insufficient shared memory for the radial MLP");
  const Index tiles = (rows + tile - 1) / tile;
  const int blocks = persistent_grid_per_branch(resident, tiles, count, 1);
  const dim3 grid(blocks, count);
  kernel<<<grid, threads, smem, stream>>>(pack, rows);
}

// A unit input direction gives the slope with respect to the radial input.
__device__ __forceinline__ float2 gaussian(float x, float center, float coeff) {
  const float d = x - center;
  const float value = expf(coeff * d * d);
  return make_float2(value, 2.f * coeff * d * value);
}

// Full tiles use a fixed trip count. The tail reads only initialized groups.
template <int Groups, class Accumulate>
__device__ __forceinline__ void reduce_groups(bool full,
                                              int valid,
                                              Accumulate accumulate) {
  if (full) {
#pragma unroll 2
    for (int g = 0; g < Groups; ++g) {
      accumulate(g);
    }
  } else {
    for (int g = 0; g < valid; ++g) {
      accumulate(g);
    }
  }
}

// Each warp accumulates eight hidden rows. Ordinary gradients keep the
// Gaussian basis in shared memory only for H=32. The wider kernel and the
// joint VJP recompute it after the hidden activations expire.
template <int H, int C, bool Joint>
struct GradientTile {
  static_assert(C > 0 && C <= (H == 32 ? 16 : WARP_SIZE));
  static_assert(Joint || H == 32 || C > 8);
  static constexpr int warps = H / 8;
  static constexpr int threads = warps * WARP_SIZE;
  static constexpr int groups = Joint ? 8 : 2 * warps;
  static constexpr int rows = 4 * groups;
  static constexpr int stride = 2 * H + 4;
  static constexpr int output_stride = C | 1;
  // The output projection and layer-2 adjoints have disjoint lifetimes.
  // Each hidden plane holds four edges per group. A pair of planes fits
  // both halves of the gated projection or a value and its output seed.
  static constexpr int plane = groups * H;
  static constexpr int gates = Joint ? 2 * plane : plane;
  static constexpr int slopes = gates + 2 * plane;
  static constexpr int end = Joint ? slopes + 2 * plane : slopes;
  static constexpr bool keep_basis = !Joint && H == 32;
  static constexpr int basis = keep_basis ? end : 0;
  static constexpr size_t w1 =
      (end + (keep_basis ? groups * N_RBF : 0)) * sizeof(float4);
  static constexpr size_t w0 = w1 + H * stride * sizeof(float);
  static constexpr size_t w2 = w0 + N_RBF * stride * sizeof(float);
  static constexpr size_t centers = w2 + H * output_stride * sizeof(float);
  static constexpr size_t bytes = centers + N_RBF * sizeof(float);

  float4 *h1, *dh1, *gv, *gv_slope, *h2, *dh2, *gy, *primal, *rbf;
  float *hidden, *up, *down, *center;

  __device__ GradientTile(const WeightVjp& br, unsigned char* smem)
      : h1(reinterpret_cast<float4*>(smem)),
        dh1(h1 + plane),
        gv(h1 + gates),
        gv_slope(h1 + slopes),
        h2(Joint ? gv_slope : gv),
        dh2(gv),
        gy(gv + plane),
        primal(h2 + plane),
        rbf(h1 + basis),
        hidden(reinterpret_cast<float*>(smem + w1)),
        up(reinterpret_cast<float*>(smem + w0)),
        down(reinterpret_cast<float*>(smem + w2)),
        center(reinterpret_cast<float*>(smem + centers)) {
    const int tid = threadIdx.x;
    if (tid < N_RBF) {
      center[tid] = br.centers[tid];
    }
    for (int i = tid; i < H * 2 * H; i += threads) {
      hidden[i / (2 * H) * stride + i % (2 * H)] = br.w1[i];
    }
    for (int i = tid; i < N_RBF * 2 * H; i += threads) {
      up[i / (2 * H) * stride + i % (2 * H)] = br.w0[i];
    }
    for (int i = tid; i < H * C; i += threads) {
      down[i / C * output_stride + i % C] = br.w2[i];
    }
    __syncthreads();
  }
};

// The supported widths determine the compiled gradient specializations.
template <class Fn>
inline void dispatch_width(int width, Fn fn) {
  switch (width) {
    case 4:
      return fn(std::integral_constant<int, 4>{});
    case 8:
      return fn(std::integral_constant<int, 8>{});
    case 12:
      return fn(std::integral_constant<int, 12>{});
    case 16:
      return fn(std::integral_constant<int, 16>{});
    case 18:
      return fn(std::integral_constant<int, 18>{});
    case 22:
      return fn(std::integral_constant<int, 22>{});
    case 24:
      return fn(std::integral_constant<int, 24>{});
    default:
      throw std::invalid_argument("Unsupported radial MLP output width");
  }
}

constexpr int hidden_width(int width) { return width <= 12 ? 32 : 64; }

void mixed_weights(int width,
                   const WeightGradients& pack,
                   int count,
                   Index rows,
                   cudaStream_t stream);

// Each warp owns four rows of the input projection and eight rows of
// each following projection. A missing destination denotes a frozen matrix.
template <int H, int C, bool Joint>
__device__ __forceinline__ void accumulate_weights(
    double* dw0,
    double* dw1,
    double* dw2,
    const float (&up)[4][2],
    const float (&hidden)[8][H / 16],
    const float (&down)[8]) {
  const int warp = threadIdx.x / WARP_SIZE;
  const int lane = threadIdx.x % WARP_SIZE;
  if (dw0) {
    const int row = H == 32 ? warp * 4 : (warp / 2) * 4;
    const int col = (H == 32 ? 0 : warp % 2 * 64) + lane;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      atomicAdd(dw0 + (row + r) * (2 * H) + col, up[r][0]);
      atomicAdd(dw0 + (row + r) * (2 * H) + col + 32, up[r][1]);
    }
  }
  if (dw1) {
#pragma unroll
    for (int r = 0; r < 8; ++r) {
#pragma unroll
      for (int c = 0; c < H / 16; ++c) {
        atomicAdd(dw1 + (warp * 8 + r) * (2 * H) + c * WARP_SIZE + lane,
                  hidden[r][c]);
      }
    }
  }
  if (dw2) {
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      float sum = down[r];
      if constexpr (Joint || H == 64) {
#pragma unroll
        for (int step = WARP_SIZE / 2; step >= channel_group(C); step /= 2) {
          sum += __shfl_xor_sync(FULL_MASK, sum, step);
        }
      }
      if (lane < C) {
        atomicAdd(dw2 + (warp * 8 + r) * C + lane, sum);
      }
    }
  }
}

}  // namespace deepmd::training::radial_mlp
