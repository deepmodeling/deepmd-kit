// SPDX-License-Identifier: LGPL-3.0-or-later
// Joint parameter VJP of the radial network values and slopes.
#include "radial_mlp.cuh"

namespace deepmd::training::radial_mlp {
namespace {

using namespace math;

// A narrow network assigns two groups to a warp. A wide one assigns
// one group and combines the two half-warp results before storing.
template <int H, int Stride, int C>
__device__ __forceinline__ void load_gaussians(
    const WeightVjp& br,
    const GradientTile<H, C, true>& tile,
    int group,
    int64_t first,
    int64_t edges) {
  constexpr int rows = H == 32 ? 8 : 4;
  const int lane = threadIdx.x & 31, half = lane >> 4, col = lane & 15;
  const float x =
      lane < rows && first + lane < edges ? br.x[first + lane] : 0.f;
  const float center = tile.center[col];
  auto entry = [&](int i) {
    const float input = __shfl_sync(FULL_MASK, x, i);
    return first + i < edges ? gaussian(input, center, br.coeff)
                             : make_float2(0.f, 0.f);
  };
  if constexpr (H == 32) {
    float2 v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v[i] = entry(4 * half + i);
    }
    const int index = (group + half) * Stride + col;
    tile.h1[index] = make_float4(v[0].x, v[1].x, v[2].x, v[3].x);
    tile.dh1[index] = make_float4(v[0].y, v[1].y, v[2].y, v[3].y);
  } else {
    const float2 a = entry(2 * half), b = entry(2 * half + 1);
    const float x2 = __shfl_xor_sync(FULL_MASK, a.x, 16);
    const float x3 = __shfl_xor_sync(FULL_MASK, b.x, 16);
    const float y2 = __shfl_xor_sync(FULL_MASK, a.y, 16);
    const float y3 = __shfl_xor_sync(FULL_MASK, b.y, 16);
    if (!half) {
      const int index = group * Stride + col;
      tile.h1[index] = make_float4(a.x, b.x, x2, x3);
      tile.dh1[index] = make_float4(a.y, b.y, y2, y3);
    }
  }
}

// The pair (y, dy/dx) has two adjoints per output channel. The weight
// gradient adds their two outer products. Eight warps (H=64) or four
// warps (H=32) partition rows in groups of eight.
template <int H, int C_OUT>
__device__ __forceinline__ void dual_projection_grad(float (&acc)[8],
                                                     const float4* h,
                                                     const float4* dh,
                                                     const float4* gy,
                                                     const float4* gd,
                                                     int valid_groups) {
  const int lane = threadIdx.x & 31;
  // Pad the channel axis so split-K partials align with the XOR reduction.
  constexpr int group = channel_group(C_OUT);
  constexpr int splits = WARP_SIZE / group;
  const int c = lane % group;
  const int start = lane / group;
  const int r0 = (threadIdx.x >> 5) * 8;
  if (c < C_OUT) {
#pragma unroll 2
    for (int g = start; g < valid_groups; g += splits) {
      const float4 v = gy[g * C_OUT + c];
      const float4 d = gd[g * C_OUT + c];
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const float4 a = h[g * H + r0 + r];
        const float4 b = dh[g * H + r0 + r];
        acc[r] += a.x * v.x + a.y * v.y + a.z * v.z + a.w * v.w;
        acc[r] += b.x * d.x + b.y * d.y + b.z * d.z + b.w * d.w;
      }
    }
  }
}

template <int C_OUT>
__device__ __forceinline__ float4
load_adjoints(const float* __restrict__ grad, int64_t e, int c, int64_t edges) {
  float g[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    g[i] = e + i < edges ? grad[(e + i) * C_OUT + c] : 0.0f;
  }
  return make_float4(g[0], g[1], g[2], g[3]);
}

template <int Stride, int Rows, int C>
__device__ __forceinline__ void narrow_gradient(
    const GradientTile<32, C, true>& tile,
    float (&acc)[Rows][2],
    bool full,
    int valid) {
  const int row = (threadIdx.x >> 5) * Rows;
  const int lane = threadIdx.x & 31;
  reduce_groups<GradientTile<32, C, true>::groups>(full, valid, [&](int g) {
    auto add = [&](const float4* inputs, const float4* gradients) {
      const float4 a = gradients[g * 64 + lane];
      const float4 b = gradients[g * 64 + 32 + lane];
#pragma unroll
      for (int r = 0; r < Rows; ++r) {
        const float4 x = inputs[g * Stride + row + r];
        acc[r][0] += x.x * a.x + x.y * a.y + x.z * a.z + x.w * a.w;
        acc[r][1] += x.x * b.x + x.y * b.y + x.z * b.z + x.w * b.w;
      }
    };
    add(tile.h1, tile.gv);
    add(tile.dh1, tile.gv_slope);
  });
}

template <int C_OUT>
__global__ void __launch_bounds__(128, 2)
    mixed_weights_32_fp32_kernel(WeightGradients pack, int64_t E) {
  constexpr int H = 32;
  using G = GradientTile<H, C_OUT, true>;
  constexpr int T_E = G::rows;
  if (pack.pair_count) {
    E = *pack.pair_count;
    if (int64_t(blockIdx.x) * T_E >= E) {
      return;
    }
  }
  constexpr int W0_STRIDE = G::stride;
  constexpr int W1_STRIDE = G::stride;
  constexpr int W1_F4 = W1_STRIDE / 4;
  constexpr int W2_STRIDE = G::output_stride;

  extern __shared__ __align__(16) unsigned char smem_raw[];
  const G tile(pack.br[blockIdx.y], smem_raw);

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int lane16 = lane & 15;
  const int half = lane >> 4;
  const int g0 = warp_id * 2;
  const int g1 = g0 + 1;

  const float4* sw1_f4 = reinterpret_cast<const float4*>(tile.hidden);

  float acc_w0[4][2]{};
  float acc_w1[8][H / 16]{};
  float acc_w2[8]{};

  const int num_tiles = static_cast<int>((E + T_E - 1) / T_E);
  for (int tile_idx = static_cast<int>(blockIdx.x); tile_idx < num_tiles;
       tile_idx += static_cast<int>(gridDim.x)) {
    const int64_t tile_base = static_cast<int64_t>(tile_idx) * T_E;
    const int valid_te = static_cast<int>(t_min<int64_t>(T_E, E - tile_base));
    const int valid_g4 = (valid_te + 3) >> 2;
    const bool full_tile = (valid_te == T_E);
    const int64_t e_base = tile_base + warp_id * 8;

    if (e_base < E) {
      load_gaussians<H, H>(pack.br[blockIdx.y], tile, g0, e_base, E);
    }
    __syncwarp();

    // Evaluate first-layer values and slopes.
    float4 g1_0 = make_float4(0, 0, 0, 0), v1_0 = make_float4(0, 0, 0, 0);
    float4 dg1_0 = make_float4(0, 0, 0, 0), dv1_0 = make_float4(0, 0, 0, 0);
    float4 g1_1 = make_float4(0, 0, 0, 0), v1_1 = make_float4(0, 0, 0, 0);
    float4 dg1_1 = make_float4(0, 0, 0, 0), dv1_1 = make_float4(0, 0, 0, 0);
    if (e_base < E) {
#pragma unroll 4
      for (int k = 0; k < N_RBF; ++k) {
        const float4 b0 = tile.h1[g0 * H + k];
        const float4 b1 = tile.h1[g1 * H + k];
        const float4 db0 = tile.dh1[g0 * H + k];
        const float4 db1 = tile.dh1[g1 * H + k];
        const float wg = tile.up[k * W0_STRIDE + lane];
        const float wv = tile.up[k * W0_STRIDE + H + lane];
        accumulate_scaled(g1_0, b0, wg);
        accumulate_scaled(v1_0, b0, wv);
        accumulate_scaled(dg1_0, db0, wg);
        accumulate_scaled(dv1_0, db0, wv);
        accumulate_scaled(g1_1, b1, wg);
        accumulate_scaled(v1_1, b1, wv);
        accumulate_scaled(dg1_1, db1, wg);
        accumulate_scaled(dv1_1, db1, wv);
      }
    }
    __syncwarp();

    if (e_base < E) {
      float4 h0, dh0, h1, dh1;
      swiglu_d012_cache_f4(g1_0, v1_0, dg1_0, dv1_0, h0, dh0);
      swiglu_d012_cache_f4(g1_1, v1_1, dg1_1, dv1_1, h1, dh1);
      tile.h1[g0 * H + lane] = h0;
      tile.dh1[g0 * H + lane] = dh0;
      tile.h1[g1 * H + lane] = h1;
      tile.dh1[g1 * H + lane] = dh1;
    }
    __syncwarp();

    // Evaluate second-layer values and slopes.
    float4 g2_0 = make_float4(0, 0, 0, 0), v2_0 = make_float4(0, 0, 0, 0);
    float4 dg2_0 = make_float4(0, 0, 0, 0), dv2_0 = make_float4(0, 0, 0, 0);
    float4 g2_1 = make_float4(0, 0, 0, 0), v2_1 = make_float4(0, 0, 0, 0);
    float4 dg2_1 = make_float4(0, 0, 0, 0), dv2_1 = make_float4(0, 0, 0, 0);
    if (e_base < E) {
#pragma unroll 8
      for (int i = 0; i < H; ++i) {
        const float4 h0 = tile.h1[g0 * H + i];
        const float4 h1 = tile.h1[g1 * H + i];
        const float4 dh0 = tile.dh1[g0 * H + i];
        const float4 dh1 = tile.dh1[g1 * H + i];
        const float wg = tile.hidden[i * W1_STRIDE + lane];
        const float wv = tile.hidden[i * W1_STRIDE + H + lane];
        accumulate_scaled(g2_0, h0, wg);
        accumulate_scaled(v2_0, h0, wv);
        accumulate_scaled(dg2_0, dh0, wg);
        accumulate_scaled(dv2_0, dh0, wv);
        accumulate_scaled(g2_1, h1, wg);
        accumulate_scaled(v2_1, h1, wv);
        accumulate_scaled(dg2_1, dh1, wg);
        accumulate_scaled(dv2_1, dh1, wv);
      }
      float4 u0, dh2_0, u1, dh2_1;
      swiglu_d012_cache_f4(g2_0, v2_0, dg2_0, dv2_0, u0, dh2_0);
      swiglu_d012_cache_f4(g2_1, v2_1, dg2_1, dv2_1, u1, dh2_1);

      tile.h2[g0 * H + lane] = u0;
      tile.h2[g1 * H + lane] = u1;

      tile.dh2[g0 * H + lane] = dh2_0;
      tile.dh2[g1 * H + lane] = dh2_1;
    }
    __syncwarp();

    // Load the adjoints of the projected values and unit slopes.
    const int g = g0 + half;
    if (lane16 < C_OUT) {
      const auto& br = pack.br[blockIdx.y];
      const int64_t e = tile_base + 4 * g;
      tile.gy[g * C_OUT + lane16] =
          load_adjoints<C_OUT>(br.slope_grad, e, lane16, E);
      tile.primal[g * C_OUT + lane16] =
          load_adjoints<C_OUT>(br.value_grad, e, lane16, E);
    }

    __syncthreads();

    // Accumulate dW2 and propagate the output adjoint to h2.

    dual_projection_grad<H, C_OUT>(acc_w2, tile.h2, tile.dh2, tile.primal,
                                   tile.gy, valid_g4);

    float4 th2_0 = make_float4(0, 0, 0, 0), th2_1 = make_float4(0, 0, 0, 0);
    float4 hh2_0 = make_float4(0, 0, 0, 0), hh2_1 = make_float4(0, 0, 0, 0);
    if (e_base < E) {
#pragma unroll
      for (int c = 0; c < C_OUT; ++c) {
        const float4 gy0 = tile.gy[g0 * C_OUT + c];
        const float4 gy1 = tile.gy[g1 * C_OUT + c];
        const float w = tile.down[lane * W2_STRIDE + c];
        accumulate_scaled(hh2_0, gy0, w);
        accumulate_scaled(hh2_1, gy1, w);

        const float4 gp0 = tile.primal[g0 * C_OUT + c];
        const float4 gp1 = tile.primal[g1 * C_OUT + c];
        accumulate_scaled(th2_0, gp0, w);
        accumulate_scaled(th2_1, gp1, w);
      }
    }
    __syncthreads();

    // Propagate the second SwiGLU adjoint.
    if (e_base < E) {
      tile.gv[g0 * (2 * H) + lane] = sum_products4(th2_0, g2_0, hh2_0, dg2_0);
      tile.gv[g1 * (2 * H) + lane] = sum_products4(th2_1, g2_1, hh2_1, dg2_1);
      tile.gv[g0 * (2 * H) + H + lane] =
          sum_products4(th2_0, v2_0, hh2_0, dv2_0);
      tile.gv[g1 * (2 * H) + H + lane] =
          sum_products4(th2_1, v2_1, hh2_1, dv2_1);
      tile.gv_slope[g0 * (2 * H) + lane] = mul4(hh2_0, g2_0);
      tile.gv_slope[g1 * (2 * H) + lane] = mul4(hh2_1, g2_1);
      tile.gv_slope[g0 * (2 * H) + H + lane] = mul4(hh2_0, v2_0);
      tile.gv_slope[g1 * (2 * H) + H + lane] = mul4(hh2_1, v2_1);
    }
    __syncthreads();

    narrow_gradient<H>(tile, acc_w1, full_tile, valid_g4);

    // Propagate layer 2 adjoints using float4 weight loads.
    float4 th1_0 = make_float4(0, 0, 0, 0), hh1_0 = make_float4(0, 0, 0, 0);
    float4 th1_1 = make_float4(0, 0, 0, 0), hh1_1 = make_float4(0, 0, 0, 0);
    if (e_base < E) {
      float4 w = sw1_f4[lane * W1_F4 + 0];
#pragma unroll 8
      for (int j4 = 0; j4 < 16; ++j4) {
        const int j = j4 * 4;
        const float4 t0a = tile.gv[g0 * (2 * H) + j + 0];
        const float4 t0b = tile.gv[g0 * (2 * H) + j + 1];
        const float4 t0c = tile.gv[g0 * (2 * H) + j + 2];
        const float4 t0d = tile.gv[g0 * (2 * H) + j + 3];
        const float4 h0a = tile.gv_slope[g0 * (2 * H) + j + 0];
        const float4 h0b = tile.gv_slope[g0 * (2 * H) + j + 1];
        const float4 h0c = tile.gv_slope[g0 * (2 * H) + j + 2];
        const float4 h0d = tile.gv_slope[g0 * (2 * H) + j + 3];
        const float4 t1a = tile.gv[g1 * (2 * H) + j + 0];
        const float4 t1b = tile.gv[g1 * (2 * H) + j + 1];
        const float4 t1c = tile.gv[g1 * (2 * H) + j + 2];
        const float4 t1d = tile.gv[g1 * (2 * H) + j + 3];
        const float4 h1a = tile.gv_slope[g1 * (2 * H) + j + 0];
        const float4 h1b = tile.gv_slope[g1 * (2 * H) + j + 1];
        const float4 h1c = tile.gv_slope[g1 * (2 * H) + j + 2];
        const float4 h1d = tile.gv_slope[g1 * (2 * H) + j + 3];
        float4 nw = w;
        if (j4 + 1 < 16) {
          nw = sw1_f4[lane * W1_F4 + j4 + 1];
        }
        th1_0.x += t0a.x * w.x + t0b.x * w.y + t0c.x * w.z + t0d.x * w.w;
        th1_0.y += t0a.y * w.x + t0b.y * w.y + t0c.y * w.z + t0d.y * w.w;
        th1_0.z += t0a.z * w.x + t0b.z * w.y + t0c.z * w.z + t0d.z * w.w;
        th1_0.w += t0a.w * w.x + t0b.w * w.y + t0c.w * w.z + t0d.w * w.w;
        hh1_0.x += h0a.x * w.x + h0b.x * w.y + h0c.x * w.z + h0d.x * w.w;
        hh1_0.y += h0a.y * w.x + h0b.y * w.y + h0c.y * w.z + h0d.y * w.w;
        hh1_0.z += h0a.z * w.x + h0b.z * w.y + h0c.z * w.z + h0d.z * w.w;
        hh1_0.w += h0a.w * w.x + h0b.w * w.y + h0c.w * w.z + h0d.w * w.w;
        th1_1.x += t1a.x * w.x + t1b.x * w.y + t1c.x * w.z + t1d.x * w.w;
        th1_1.y += t1a.y * w.x + t1b.y * w.y + t1c.y * w.z + t1d.y * w.w;
        th1_1.z += t1a.z * w.x + t1b.z * w.y + t1c.z * w.z + t1d.z * w.w;
        th1_1.w += t1a.w * w.x + t1b.w * w.y + t1c.w * w.z + t1d.w * w.w;
        hh1_1.x += h1a.x * w.x + h1b.x * w.y + h1c.x * w.z + h1d.x * w.w;
        hh1_1.y += h1a.y * w.x + h1b.y * w.y + h1c.y * w.z + h1d.y * w.w;
        hh1_1.z += h1a.z * w.x + h1b.z * w.y + h1c.z * w.z + h1d.z * w.w;
        hh1_1.w += h1a.w * w.x + h1b.w * w.y + h1c.w * w.z + h1d.w * w.w;
        w = nw;
      }
    }
    __syncthreads();

    // The first weight gradient reuses the expired hidden planes.
    if (e_base < E) {
      load_gaussians<H, N_RBF>(pack.br[blockIdx.y], tile, g0, e_base, E);
      tile.gv[g0 * (2 * H) + lane] = sum_products4(th1_0, g1_0, hh1_0, dg1_0);
      tile.gv[g1 * (2 * H) + lane] = sum_products4(th1_1, g1_1, hh1_1, dg1_1);
      tile.gv[g0 * (2 * H) + H + lane] =
          sum_products4(th1_0, v1_0, hh1_0, dv1_0);
      tile.gv[g1 * (2 * H) + H + lane] =
          sum_products4(th1_1, v1_1, hh1_1, dv1_1);
      tile.gv_slope[g0 * (2 * H) + lane] = mul4(hh1_0, g1_0);
      tile.gv_slope[g1 * (2 * H) + lane] = mul4(hh1_1, g1_1);
      tile.gv_slope[g0 * (2 * H) + H + lane] = mul4(hh1_0, v1_0);
      tile.gv_slope[g1 * (2 * H) + H + lane] = mul4(hh1_1, v1_1);
    }
    __syncthreads();

    narrow_gradient<N_RBF>(tile, acc_w0, full_tile, valid_g4);
    __syncthreads();
  }

  const auto& out = pack.br[blockIdx.y];
  accumulate_weights<H, C_OUT, true>(out.dw0, out.dw1, out.dw2, acc_w0, acc_w1,
                                     acc_w2);
}

template <int C_OUT>
__global__ void __launch_bounds__(256, 1)
    mixed_weights_64_fp32_kernel(WeightGradients pack, int64_t E) {
  constexpr int H = 64;
  using G = GradientTile<H, C_OUT, true>;
  constexpr int N_GRPS = G::groups;
  constexpr int T_E = G::rows;
  if (pack.pair_count) {
    E = *pack.pair_count;
    if (int64_t(blockIdx.x) * T_E >= E) {
      return;
    }
  }
  constexpr int W0_STRIDE = G::stride;
  constexpr int W1_STRIDE = G::stride;
  constexpr int W1_F4 = W1_STRIDE / 4;
  constexpr int W2_STRIDE = G::output_stride;

  extern __shared__ __align__(16) unsigned char smem_raw[];
  const G tile(pack.br[blockIdx.y], smem_raw);

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int grp = warp_id;
  const int n0 = lane;
  const int n1 = lane + 32;

  const float4* sw1_f4 = reinterpret_cast<const float4*>(tile.hidden);

  float acc_w0[4][2]{};
  float acc_w1[8][H / 16]{};
  float acc_w2[8]{};

  const int num_tiles = static_cast<int>((E + T_E - 1) / T_E);
  for (int tile_idx = static_cast<int>(blockIdx.x); tile_idx < num_tiles;
       tile_idx += static_cast<int>(gridDim.x)) {
    const int64_t tile_base = static_cast<int64_t>(tile_idx) * T_E;
    const int valid_te = static_cast<int>(t_min<int64_t>(T_E, E - tile_base));
    const int valid_grps = (valid_te + 3) >> 2;
    const bool full_tile = (valid_te == T_E);
    const int64_t g_e0 = tile_base + grp * 4;

    if (g_e0 < E) {
      load_gaussians<H, H>(pack.br[blockIdx.y], tile, grp, g_e0, E);
    }
    __syncwarp();

    // Pipeline two first-layer values and slopes per lane.
    float4 g1_0 = make_float4(0, 0, 0, 0), v1_0 = make_float4(0, 0, 0, 0);
    float4 dg1_0 = make_float4(0, 0, 0, 0), dv1_0 = make_float4(0, 0, 0, 0);
    float4 g1_1 = make_float4(0, 0, 0, 0), v1_1 = make_float4(0, 0, 0, 0);
    float4 dg1_1 = make_float4(0, 0, 0, 0), dv1_1 = make_float4(0, 0, 0, 0);
    if (g_e0 < E) {
      float4 bv = tile.h1[grp * H + 0];
      float4 dbv = tile.dh1[grp * H + 0];
      float wg0 = tile.up[0 * W0_STRIDE + n0];
      float wg1 = tile.up[0 * W0_STRIDE + n1];
      float wv0 = tile.up[0 * W0_STRIDE + H + n0];
      float wv1 = tile.up[0 * W0_STRIDE + H + n1];
#pragma unroll 2
      for (int k = 0; k < N_RBF; ++k) {
        float4 nbv = bv, ndbv = dbv;
        float nwg0 = wg0, nwg1 = wg1, nwv0 = wv0, nwv1 = wv1;
        if (k + 1 < N_RBF) {
          nbv = tile.h1[grp * H + k + 1];
          ndbv = tile.dh1[grp * H + k + 1];
          nwg0 = tile.up[(k + 1) * W0_STRIDE + n0];
          nwg1 = tile.up[(k + 1) * W0_STRIDE + n1];
          nwv0 = tile.up[(k + 1) * W0_STRIDE + H + n0];
          nwv1 = tile.up[(k + 1) * W0_STRIDE + H + n1];
        }
        accumulate_scaled(g1_0, bv, wg0);
        accumulate_scaled(v1_0, bv, wv0);
        accumulate_scaled(dg1_0, dbv, wg0);
        accumulate_scaled(dv1_0, dbv, wv0);
        accumulate_scaled(g1_1, bv, wg1);
        accumulate_scaled(v1_1, bv, wv1);
        accumulate_scaled(dg1_1, dbv, wg1);
        accumulate_scaled(dv1_1, dbv, wv1);
        bv = nbv;
        dbv = ndbv;
        wg0 = nwg0;
        wg1 = nwg1;
        wv0 = nwv0;
        wv1 = nwv1;
      }
    }
    __syncwarp();

    if (g_e0 < E) {
      float4 h0, dh0, h1, dh1;
      swiglu_d012_cache_f4(g1_0, v1_0, dg1_0, dv1_0, h0, dh0);
      swiglu_d012_cache_f4(g1_1, v1_1, dg1_1, dv1_1, h1, dh1);
      tile.h1[grp * H + n0] = h0;
      tile.dh1[grp * H + n0] = dh0;
      tile.h1[grp * H + n1] = h1;
      tile.dh1[grp * H + n1] = dh1;
    }
    __syncwarp();

    // Pipeline two second-layer values and slopes per lane.
    float4 g2_0 = make_float4(0, 0, 0, 0), v2_0 = make_float4(0, 0, 0, 0);
    float4 dg2_0 = make_float4(0, 0, 0, 0), dv2_0 = make_float4(0, 0, 0, 0);
    float4 g2_1 = make_float4(0, 0, 0, 0), v2_1 = make_float4(0, 0, 0, 0);
    float4 dg2_1 = make_float4(0, 0, 0, 0), dv2_1 = make_float4(0, 0, 0, 0);
    if (g_e0 < E) {
      float4 hv = tile.h1[grp * H + 0];
      float4 dhv = tile.dh1[grp * H + 0];
      float wg0 = tile.hidden[0 * W1_STRIDE + n0];
      float wg1 = tile.hidden[0 * W1_STRIDE + n1];
      float wv0 = tile.hidden[0 * W1_STRIDE + H + n0];
      float wv1 = tile.hidden[0 * W1_STRIDE + H + n1];
#pragma unroll 8
      for (int i = 0; i < H; ++i) {
        float4 nhv = hv, ndhv = dhv;
        float nwg0 = wg0, nwg1 = wg1, nwv0 = wv0, nwv1 = wv1;
        if (i + 1 < H) {
          nhv = tile.h1[grp * H + i + 1];
          ndhv = tile.dh1[grp * H + i + 1];
          nwg0 = tile.hidden[(i + 1) * W1_STRIDE + n0];
          nwg1 = tile.hidden[(i + 1) * W1_STRIDE + n1];
          nwv0 = tile.hidden[(i + 1) * W1_STRIDE + H + n0];
          nwv1 = tile.hidden[(i + 1) * W1_STRIDE + H + n1];
        }
        accumulate_scaled(g2_0, hv, wg0);
        accumulate_scaled(v2_0, hv, wv0);
        accumulate_scaled(dg2_0, dhv, wg0);
        accumulate_scaled(dv2_0, dhv, wv0);
        accumulate_scaled(g2_1, hv, wg1);
        accumulate_scaled(v2_1, hv, wv1);
        accumulate_scaled(dg2_1, dhv, wg1);
        accumulate_scaled(dv2_1, dhv, wv1);
        hv = nhv;
        dhv = ndhv;
        wg0 = nwg0;
        wg1 = nwg1;
        wv0 = nwv0;
        wv1 = nwv1;
      }
      float4 u0, dh2_0, u1, dh2_1;
      swiglu_d012_cache_f4(g2_0, v2_0, dg2_0, dv2_0, u0, dh2_0);
      swiglu_d012_cache_f4(g2_1, v2_1, dg2_1, dv2_1, u1, dh2_1);

      tile.h2[grp * H + n0] = u0;
      tile.h2[grp * H + n1] = u1;

      tile.dh2[grp * H + n0] = dh2_0;
      tile.dh2[grp * H + n1] = dh2_1;
    }
    __syncwarp();

    // Load the adjoints of the projected values and unit slopes.
    const int g = grp;
    if (lane < C_OUT) {
      const auto& br = pack.br[blockIdx.y];
      const int64_t e = tile_base + 4 * g;
      tile.gy[g * C_OUT + lane] =
          load_adjoints<C_OUT>(br.slope_grad, e, lane, E);
      tile.primal[g * C_OUT + lane] =
          load_adjoints<C_OUT>(br.value_grad, e, lane, E);
    }

    __syncthreads();

    // Split the dW2 reduction for up to 16 output channels.

    dual_projection_grad<H, C_OUT>(acc_w2, tile.h2, tile.dh2, tile.primal,
                                   tile.gy, valid_grps);

    float4 th2_0 = make_float4(0, 0, 0, 0), th2_1 = make_float4(0, 0, 0, 0);
    float4 hh2_0 = make_float4(0, 0, 0, 0), hh2_1 = make_float4(0, 0, 0, 0);
    if (g_e0 < E) {
#pragma unroll 2
      for (int c = 0; c < C_OUT; ++c) {
        const float4 gy4 = tile.gy[grp * C_OUT + c];
        const float w0 = tile.down[n0 * W2_STRIDE + c];
        const float w1 = tile.down[n1 * W2_STRIDE + c];
        accumulate_scaled(hh2_0, gy4, w0);
        accumulate_scaled(hh2_1, gy4, w1);

        const float4 gp4 = tile.primal[grp * C_OUT + c];
        accumulate_scaled(th2_0, gp4, w0);
        accumulate_scaled(th2_1, gp4, w1);
      }
    }
    __syncthreads();

    // Propagate the second SwiGLU adjoint.
    if (g_e0 < E) {
      tile.gv[grp * (2 * H) + n0] = sum_products4(th2_0, g2_0, hh2_0, dg2_0);
      tile.gv[grp * (2 * H) + n1] = sum_products4(th2_1, g2_1, hh2_1, dg2_1);
      tile.gv[grp * (2 * H) + H + n0] =
          sum_products4(th2_0, v2_0, hh2_0, dv2_0);
      tile.gv[grp * (2 * H) + H + n1] =
          sum_products4(th2_1, v2_1, hh2_1, dv2_1);
      tile.gv_slope[grp * (2 * H) + n0] = mul4(hh2_0, g2_0);
      tile.gv_slope[grp * (2 * H) + n1] = mul4(hh2_1, g2_1);
      tile.gv_slope[grp * (2 * H) + H + n0] = mul4(hh2_0, v2_0);
      tile.gv_slope[grp * (2 * H) + H + n1] = mul4(hh2_1, v2_1);
    }
    __syncthreads();

    // Pipeline the columns of an 8-by-4 tile of dW1.
    {
      const int row_base = warp_id * 8;
      if (full_tile) {
        float4 gvt_cur = tile.gv[0 * (2 * H) + lane];
#pragma unroll 2
        for (int g = 0; g < N_GRPS; ++g) {
          float4 hr[8];
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            hr[r] = tile.h1[g * H + row_base + r];
          }
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            float4 gvt_nxt;
            if (c + 1 < 4) {
              gvt_nxt = tile.gv[g * (2 * H) + (c + 1) * WARP_SIZE + lane];
            } else {
              gvt_nxt = tile.gv_slope[g * (2 * H) + lane];
            }
#pragma unroll
            for (int r = 0; r < 8; ++r) {
              acc_w1[r][c] += hr[r].x * gvt_cur.x + hr[r].y * gvt_cur.y +
                              hr[r].z * gvt_cur.z + hr[r].w * gvt_cur.w;
            }
            gvt_cur = gvt_nxt;
          }
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            hr[r] = tile.dh1[g * H + row_base + r];
          }
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            float4 gvh_nxt = gvt_cur;
            if (c + 1 < 4) {
              gvh_nxt = tile.gv_slope[g * (2 * H) + (c + 1) * WARP_SIZE + lane];
            } else if (g + 1 < N_GRPS) {
              gvh_nxt = tile.gv[(g + 1) * (2 * H) + lane];
            }
#pragma unroll
            for (int r = 0; r < 8; ++r) {
              acc_w1[r][c] += hr[r].x * gvt_cur.x + hr[r].y * gvt_cur.y +
                              hr[r].z * gvt_cur.z + hr[r].w * gvt_cur.w;
            }
            gvt_cur = gvh_nxt;
          }
        }
      } else {
        for (int g = 0; g < valid_grps; ++g) {
          float4 hr[8];
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            hr[r] = tile.h1[g * H + row_base + r];
          }
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const float4 gvt = tile.gv[g * (2 * H) + c * WARP_SIZE + lane];
#pragma unroll
            for (int r = 0; r < 8; ++r) {
              acc_w1[r][c] += hr[r].x * gvt.x + hr[r].y * gvt.y +
                              hr[r].z * gvt.z + hr[r].w * gvt.w;
            }
          }
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            hr[r] = tile.dh1[g * H + row_base + r];
          }
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const float4 gvh =
                tile.gv_slope[g * (2 * H) + c * WARP_SIZE + lane];
#pragma unroll
            for (int r = 0; r < 8; ++r) {
              acc_w1[r][c] += hr[r].x * gvh.x + hr[r].y * gvh.y +
                              hr[r].z * gvh.z + hr[r].w * gvh.w;
            }
          }
        }
      }
    }

    // Interleave the value and slope adjoints of the second layer.
    float4 th1_0 = make_float4(0, 0, 0, 0), hh1_0 = make_float4(0, 0, 0, 0);
    float4 th1_1 = make_float4(0, 0, 0, 0), hh1_1 = make_float4(0, 0, 0, 0);
    if (g_e0 < E) {
      float4 t0 = tile.gv[grp * (2 * H) + 0];
      float4 t1 = tile.gv[grp * (2 * H) + 1];
      float4 t2 = tile.gv[grp * (2 * H) + 2];
      float4 t3 = tile.gv[grp * (2 * H) + 3];
      float4 w0 = sw1_f4[n0 * W1_F4 + 0];
      float4 w1 = sw1_f4[n1 * W1_F4 + 0];
#pragma unroll 8
      for (int j4 = 0; j4 < 32; ++j4) {
        const int j = j4 * 4;
        const float4 h0 = tile.gv_slope[grp * (2 * H) + j + 0];
        const float4 h1 = tile.gv_slope[grp * (2 * H) + j + 1];
        const float4 h2 = tile.gv_slope[grp * (2 * H) + j + 2];
        const float4 h3 = tile.gv_slope[grp * (2 * H) + j + 3];
        th1_0.x += t0.x * w0.x + t1.x * w0.y + t2.x * w0.z + t3.x * w0.w;
        th1_0.y += t0.y * w0.x + t1.y * w0.y + t2.y * w0.z + t3.y * w0.w;
        th1_0.z += t0.z * w0.x + t1.z * w0.y + t2.z * w0.z + t3.z * w0.w;
        th1_0.w += t0.w * w0.x + t1.w * w0.y + t2.w * w0.z + t3.w * w0.w;
        th1_1.x += t0.x * w1.x + t1.x * w1.y + t2.x * w1.z + t3.x * w1.w;
        th1_1.y += t0.y * w1.x + t1.y * w1.y + t2.y * w1.z + t3.y * w1.w;
        th1_1.z += t0.z * w1.x + t1.z * w1.y + t2.z * w1.z + t3.z * w1.w;
        th1_1.w += t0.w * w1.x + t1.w * w1.y + t2.w * w1.z + t3.w * w1.w;
        float4 nw0 = w0, nw1 = w1;
        if (j4 + 1 < 32) {
          const int nj = (j4 + 1) * 4;
          t0 = tile.gv[grp * (2 * H) + nj + 0];
          t1 = tile.gv[grp * (2 * H) + nj + 1];
          t2 = tile.gv[grp * (2 * H) + nj + 2];
          t3 = tile.gv[grp * (2 * H) + nj + 3];
          nw0 = sw1_f4[n0 * W1_F4 + j4 + 1];
          nw1 = sw1_f4[n1 * W1_F4 + j4 + 1];
        }
        hh1_0.x += h0.x * w0.x + h1.x * w0.y + h2.x * w0.z + h3.x * w0.w;
        hh1_0.y += h0.y * w0.x + h1.y * w0.y + h2.y * w0.z + h3.y * w0.w;
        hh1_0.z += h0.z * w0.x + h1.z * w0.y + h2.z * w0.z + h3.z * w0.w;
        hh1_0.w += h0.w * w0.x + h1.w * w0.y + h2.w * w0.z + h3.w * w0.w;
        hh1_1.x += h0.x * w1.x + h1.x * w1.y + h2.x * w1.z + h3.x * w1.w;
        hh1_1.y += h0.y * w1.x + h1.y * w1.y + h2.y * w1.z + h3.y * w1.w;
        hh1_1.z += h0.z * w1.x + h1.z * w1.y + h2.z * w1.z + h3.z * w1.w;
        hh1_1.w += h0.w * w1.x + h1.w * w1.y + h2.w * w1.z + h3.w * w1.w;
        w0 = nw0;
        w1 = nw1;
      }
    }
    __syncthreads();

    // The first weight gradient reuses the expired hidden planes.
    if (g_e0 < E) {
      load_gaussians<H, N_RBF>(pack.br[blockIdx.y], tile, grp, g_e0, E);
      tile.gv[grp * (2 * H) + n0] = sum_products4(th1_0, g1_0, hh1_0, dg1_0);
      tile.gv[grp * (2 * H) + n1] = sum_products4(th1_1, g1_1, hh1_1, dg1_1);
      tile.gv[grp * (2 * H) + H + n0] =
          sum_products4(th1_0, v1_0, hh1_0, dv1_0);
      tile.gv[grp * (2 * H) + H + n1] =
          sum_products4(th1_1, v1_1, hh1_1, dv1_1);
      tile.gv_slope[grp * (2 * H) + n0] = mul4(hh1_0, g1_0);
      tile.gv_slope[grp * (2 * H) + n1] = mul4(hh1_1, g1_1);
      tile.gv_slope[grp * (2 * H) + H + n0] = mul4(hh1_0, v1_0);
      tile.gv_slope[grp * (2 * H) + H + n1] = mul4(hh1_1, v1_1);
    }
    __syncthreads();

    // Pipelined wavefront-balanced dW0 (R=4, C=2).
    {
      const int row_base = (warp_id >> 1) * 4;
      const int col_base = (warp_id & 1) * 64 + lane;
      if (full_tile) {
        float4 gvt0 = tile.gv[0 * (2 * H) + col_base];
        float4 gvt1 = tile.gv[0 * (2 * H) + col_base + 32];
#pragma unroll 2
        for (int g = 0; g < N_GRPS; ++g) {
          float4 br[4];
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            br[r] = tile.rbf[g * N_RBF + row_base + r];
          }
          const float4 gvh0 = tile.gv_slope[g * (2 * H) + col_base];
          const float4 gvh1 = tile.gv_slope[g * (2 * H) + col_base + 32];
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            acc_w0[r][0] += br[r].x * gvt0.x + br[r].y * gvt0.y +
                            br[r].z * gvt0.z + br[r].w * gvt0.w;
            acc_w0[r][1] += br[r].x * gvt1.x + br[r].y * gvt1.y +
                            br[r].z * gvt1.z + br[r].w * gvt1.w;
          }
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            br[r] = tile.dh1[g * N_RBF + row_base + r];
          }
          if (g + 1 < N_GRPS) {
            gvt0 = tile.gv[(g + 1) * (2 * H) + col_base];
            gvt1 = tile.gv[(g + 1) * (2 * H) + col_base + 32];
          }
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            acc_w0[r][0] += br[r].x * gvh0.x + br[r].y * gvh0.y +
                            br[r].z * gvh0.z + br[r].w * gvh0.w;
            acc_w0[r][1] += br[r].x * gvh1.x + br[r].y * gvh1.y +
                            br[r].z * gvh1.z + br[r].w * gvh1.w;
          }
        }
      } else {
        for (int g = 0; g < valid_grps; ++g) {
          const float4 gvt0 = tile.gv[g * (2 * H) + col_base];
          const float4 gvt1 = tile.gv[g * (2 * H) + col_base + 32];
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            const float4 br = tile.rbf[g * N_RBF + row_base + r];
            acc_w0[r][0] +=
                br.x * gvt0.x + br.y * gvt0.y + br.z * gvt0.z + br.w * gvt0.w;
            acc_w0[r][1] +=
                br.x * gvt1.x + br.y * gvt1.y + br.z * gvt1.z + br.w * gvt1.w;
          }
          const float4 gvh0 = tile.gv_slope[g * (2 * H) + col_base];
          const float4 gvh1 = tile.gv_slope[g * (2 * H) + col_base + 32];
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            const float4 dbr = tile.dh1[g * N_RBF + row_base + r];
            acc_w0[r][0] += dbr.x * gvh0.x + dbr.y * gvh0.y + dbr.z * gvh0.z +
                            dbr.w * gvh0.w;
            acc_w0[r][1] += dbr.x * gvh1.x + dbr.y * gvh1.y + dbr.z * gvh1.z +
                            dbr.w * gvh1.w;
          }
        }
      }
    }
    __syncthreads();
  }

  const auto& out = pack.br[blockIdx.y];
  accumulate_weights<H, C_OUT, true>(out.dw0, out.dw1, out.dw2, acc_w0, acc_w1,
                                     acc_w2);
}

}  // namespace

void mixed_weights(int width,
                   const WeightGradients& pack,
                   int count,
                   Index rows,
                   cudaStream_t stream) {
  dispatch_width(width, [&](auto channels) {
    constexpr int C = channels.value;
    constexpr int H = hidden_width(C);
    using G = GradientTile<H, C, true>;
    auto kernel = [] {
      if constexpr (H == 32) {
        return mixed_weights_32_fp32_kernel<C>;
      } else {
        return mixed_weights_64_fp32_kernel<C>;
      }
    }();
    launch(kernel, G::threads, G::rows, G::bytes, pack, count, rows, stream);
  });
}

}  // namespace deepmd::training::radial_mlp
