// SPDX-License-Identifier: LGPL-3.0-or-later
// Joint parameter VJP of the radial network values and slopes.
#include "radial_mlp.cuh"

namespace deepmd::training::radial_mlp {
namespace {

using namespace math;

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

template <int C_OUT>
__global__ void __launch_bounds__(128, 2)
    mixed_weights_32_fp32_kernel(WeightGradients pack, int64_t E) {
  constexpr int H = 32;
  using G = GradientTile<H, C_OUT, true>;
  constexpr int N_G4 = G::groups;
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

  constexpr size_t OFF_H1 = 0;
  constexpr size_t OFF_DH1 = OFF_H1 + N_G4 * H * sizeof(float4);
  constexpr size_t OFF_GV_T = OFF_DH1 + N_G4 * H * sizeof(float4);
  constexpr size_t OFF_GV_H = OFF_GV_T + N_G4 * (2 * H) * sizeof(float4);
  constexpr size_t OFF_DH2 = OFF_GV_T;
  constexpr size_t OFF_GY = OFF_DH2 + N_G4 * H * sizeof(float4);

  extern __shared__ unsigned char smem_raw[];
  auto s_h1 = [&](int idx) __attribute__((always_inline)) -> float4& {
    return reinterpret_cast<float4*>(smem_raw + OFF_H1)[idx];
  };
  auto s_dh1 = [&](int idx) __attribute__((always_inline)) -> float4& {
    return reinterpret_cast<float4*>(smem_raw + OFF_DH1)[idx];
  };
  auto s_gv_t = [&](int idx) __attribute__((always_inline)) -> float4& {
    return reinterpret_cast<float4*>(smem_raw + OFF_GV_T)[idx];
  };
  auto s_gv_h = [&](int idx) __attribute__((always_inline)) -> float4& {
    return reinterpret_cast<float4*>(smem_raw + OFF_GV_H)[idx];
  };
  auto s_dh2 = [&](int idx) __attribute__((always_inline)) -> float4& {
    return reinterpret_cast<float4*>(smem_raw + OFF_DH2)[idx];
  };
  // The output projection and layer-2 adjoints have disjoint lifetimes.
  float4* s_h2 = reinterpret_cast<float4*>(smem_raw + OFF_GV_H);
  float4* s_primal = s_h2 + N_G4 * H;
  auto s_gy = [&](int idx) __attribute__((always_inline)) -> float4& {
    return reinterpret_cast<float4*>(smem_raw + OFF_GY)[idx];
  };
  auto s_b_re = [&](int idx) __attribute__((always_inline)) -> float4& {
    return reinterpret_cast<float4*>(smem_raw + OFF_H1)[idx];
  };
  auto s_db_re = [&](int idx) __attribute__((always_inline)) -> float4& {
    return reinterpret_cast<float4*>(smem_raw + OFF_DH1)[idx];
  };
  const auto* s_w1 = reinterpret_cast<const float*>(smem_raw + G::w1);
  const auto* s_w0 = reinterpret_cast<const float*>(smem_raw + G::w0);
  const auto* s_w2 = reinterpret_cast<const float*>(smem_raw + G::w2);
  const auto* s_c = reinterpret_cast<const float*>(smem_raw + G::centers);
  G::stage(pack.br[blockIdx.y], smem_raw);

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int lane16 = lane & 15;
  const int half = lane >> 4;
  const int g0 = warp_id * 2;
  const int g1 = g0 + 1;

  const float4* sw1_f4 = reinterpret_cast<const float4*>(s_w1);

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

    // Step 1: Dual RBF into warp's own s_h1 / s_dh1 slice (zero cross-warp
    // sync).
    if (e_base < E) {
      const float* __restrict__ x = pack.br[blockIdx.y].x;
      const float coeff = pack.br[blockIdx.y].coeff;
      const float x_in =
          (lane < 8 && (e_base + lane) < E) ? x[e_base + lane] : 0.0f;
      const float p_in = 1.f;
      const float ck = s_c[lane16];
      float bv[4], dbv[4];
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const int idx = half * 4 + m;
        const float xe = __shfl_sync(FULL_MASK, x_in, idx);
        const float pe = __shfl_sync(FULL_MASK, p_in, idx);
        if (e_base + idx < E) {
          const float d = xe - ck;
          const float b = expf(coeff * d * d);
          bv[m] = b;
          dbv[m] = pe * (2.0f * coeff * d * b);
        } else {
          bv[m] = 0.0f;
          dbv[m] = 0.0f;
        }
      }
      s_h1((g0 + half) * H + lane16) = make_float4(bv[0], bv[1], bv[2], bv[3]);
      s_dh1((g0 + half) * H + lane16) =
          make_float4(dbv[0], dbv[1], dbv[2], dbv[3]);
    }
    __syncwarp();

    // Step 2: Dual Layer 1 forward.
    float4 g1_0 = make_float4(0, 0, 0, 0), v1_0 = make_float4(0, 0, 0, 0);
    float4 dg1_0 = make_float4(0, 0, 0, 0), dv1_0 = make_float4(0, 0, 0, 0);
    float4 g1_1 = make_float4(0, 0, 0, 0), v1_1 = make_float4(0, 0, 0, 0);
    float4 dg1_1 = make_float4(0, 0, 0, 0), dv1_1 = make_float4(0, 0, 0, 0);
    if (e_base < E) {
#pragma unroll 4
      for (int k = 0; k < N_RBF; ++k) {
        const float4 b0 = s_h1(g0 * H + k);
        const float4 b1 = s_h1(g1 * H + k);
        const float4 db0 = s_dh1(g0 * H + k);
        const float4 db1 = s_dh1(g1 * H + k);
        const float wg = s_w0[k * W0_STRIDE + lane];
        const float wv = s_w0[k * W0_STRIDE + H + lane];
        g1_0.x += b0.x * wg;
        g1_0.y += b0.y * wg;
        g1_0.z += b0.z * wg;
        g1_0.w += b0.w * wg;
        v1_0.x += b0.x * wv;
        v1_0.y += b0.y * wv;
        v1_0.z += b0.z * wv;
        v1_0.w += b0.w * wv;
        dg1_0.x += db0.x * wg;
        dg1_0.y += db0.y * wg;
        dg1_0.z += db0.z * wg;
        dg1_0.w += db0.w * wg;
        dv1_0.x += db0.x * wv;
        dv1_0.y += db0.y * wv;
        dv1_0.z += db0.z * wv;
        dv1_0.w += db0.w * wv;
        g1_1.x += b1.x * wg;
        g1_1.y += b1.y * wg;
        g1_1.z += b1.z * wg;
        g1_1.w += b1.w * wg;
        v1_1.x += b1.x * wv;
        v1_1.y += b1.y * wv;
        v1_1.z += b1.z * wv;
        v1_1.w += b1.w * wv;
        dg1_1.x += db1.x * wg;
        dg1_1.y += db1.y * wg;
        dg1_1.z += db1.z * wg;
        dg1_1.w += db1.w * wg;
        dv1_1.x += db1.x * wv;
        dv1_1.y += db1.y * wv;
        dv1_1.z += db1.z * wv;
        dv1_1.w += db1.w * wv;
      }
    }
    __syncwarp();

    if (e_base < E) {
      float4 h0, dh0, h1, dh1;
      swiglu_d012_cache_f4(g1_0, v1_0, dg1_0, dv1_0, h0, dh0);
      swiglu_d012_cache_f4(g1_1, v1_1, dg1_1, dv1_1, h1, dh1);
      s_h1(g0 * H + lane) = h0;
      s_dh1(g0 * H + lane) = dh0;
      s_h1(g1 * H + lane) = h1;
      s_dh1(g1 * H + lane) = dh1;
    }
    __syncwarp();

    // Step 3: Dual Layer 2 forward.
    float4 g2_0 = make_float4(0, 0, 0, 0), v2_0 = make_float4(0, 0, 0, 0);
    float4 dg2_0 = make_float4(0, 0, 0, 0), dv2_0 = make_float4(0, 0, 0, 0);
    float4 g2_1 = make_float4(0, 0, 0, 0), v2_1 = make_float4(0, 0, 0, 0);
    float4 dg2_1 = make_float4(0, 0, 0, 0), dv2_1 = make_float4(0, 0, 0, 0);
    if (e_base < E) {
#pragma unroll 8
      for (int i = 0; i < H; ++i) {
        const float4 h0 = s_h1(g0 * H + i);
        const float4 h1 = s_h1(g1 * H + i);
        const float4 dh0 = s_dh1(g0 * H + i);
        const float4 dh1 = s_dh1(g1 * H + i);
        const float wg = s_w1[i * W1_STRIDE + lane];
        const float wv = s_w1[i * W1_STRIDE + H + lane];
        g2_0.x += h0.x * wg;
        g2_0.y += h0.y * wg;
        g2_0.z += h0.z * wg;
        g2_0.w += h0.w * wg;
        v2_0.x += h0.x * wv;
        v2_0.y += h0.y * wv;
        v2_0.z += h0.z * wv;
        v2_0.w += h0.w * wv;
        dg2_0.x += dh0.x * wg;
        dg2_0.y += dh0.y * wg;
        dg2_0.z += dh0.z * wg;
        dg2_0.w += dh0.w * wg;
        dv2_0.x += dh0.x * wv;
        dv2_0.y += dh0.y * wv;
        dv2_0.z += dh0.z * wv;
        dv2_0.w += dh0.w * wv;
        g2_1.x += h1.x * wg;
        g2_1.y += h1.y * wg;
        g2_1.z += h1.z * wg;
        g2_1.w += h1.w * wg;
        v2_1.x += h1.x * wv;
        v2_1.y += h1.y * wv;
        v2_1.z += h1.z * wv;
        v2_1.w += h1.w * wv;
        dg2_1.x += dh1.x * wg;
        dg2_1.y += dh1.y * wg;
        dg2_1.z += dh1.z * wg;
        dg2_1.w += dh1.w * wg;
        dv2_1.x += dh1.x * wv;
        dv2_1.y += dh1.y * wv;
        dv2_1.z += dh1.z * wv;
        dv2_1.w += dh1.w * wv;
      }
      float4 u0, dh2_0, u1, dh2_1;
      swiglu_d012_cache_f4(g2_0, v2_0, dg2_0, dv2_0, u0, dh2_0);
      swiglu_d012_cache_f4(g2_1, v2_1, dg2_1, dv2_1, u1, dh2_1);

      s_h2[g0 * H + lane] = u0;
      s_h2[g1 * H + lane] = u1;

      s_dh2(g0 * H + lane) = dh2_0;
      s_dh2(g1 * H + lane) = dh2_1;
    }
    __syncwarp();

    // Step 4: Read the two output adjoints or emit the JVP for a force VJP.

    const int g = g0 + half;
    if (lane16 < C_OUT) {
      const auto& br = pack.br[blockIdx.y];
      const int64_t e = tile_base + 4 * g;
      s_gy(g * C_OUT + lane16) =
          load_adjoints<C_OUT>(br.slope_grad, e, lane16, E);
      s_primal[g * C_OUT + lane16] =
          load_adjoints<C_OUT>(br.value_grad, e, lane16, E);
    }

    __syncthreads();

    // Stage A1: Accumulate dW2 + compute hat_h2.

    dual_projection_grad<H, C_OUT>(acc_w2, s_h2, &s_dh2(0), s_primal, &s_gy(0),
                                   valid_g4);

    float4 th2_0 = make_float4(0, 0, 0, 0), th2_1 = make_float4(0, 0, 0, 0);
    float4 hh2_0 = make_float4(0, 0, 0, 0), hh2_1 = make_float4(0, 0, 0, 0);
    if (e_base < E) {
#pragma unroll
      for (int c = 0; c < C_OUT; ++c) {
        const float4 gy0 = s_gy(g0 * C_OUT + c);
        const float4 gy1 = s_gy(g1 * C_OUT + c);
        const float w = s_w2[lane * W2_STRIDE + c];
        hh2_0.x += gy0.x * w;
        hh2_0.y += gy0.y * w;
        hh2_0.z += gy0.z * w;
        hh2_0.w += gy0.w * w;
        hh2_1.x += gy1.x * w;
        hh2_1.y += gy1.y * w;
        hh2_1.z += gy1.z * w;
        hh2_1.w += gy1.w * w;

        const float4 gp0 = s_primal[g0 * C_OUT + c];
        const float4 gp1 = s_primal[g1 * C_OUT + c];
        th2_0.x += gp0.x * w;
        th2_0.y += gp0.y * w;
        th2_0.z += gp0.z * w;
        th2_0.w += gp0.w * w;
        th2_1.x += gp1.x * w;
        th2_1.y += gp1.y * w;
        th2_1.z += gp1.z * w;
        th2_1.w += gp1.w * w;
      }
    }
    __syncthreads();

    // Step 5: Layer 2 SwiGLU reverse.
    if (e_base < E) {
      s_gv_t(g0 * (2 * H) + lane) = fma4(th2_0, g2_0, hh2_0, dg2_0);
      s_gv_t(g1 * (2 * H) + lane) = fma4(th2_1, g2_1, hh2_1, dg2_1);
      s_gv_t(g0 * (2 * H) + H + lane) = fma4(th2_0, v2_0, hh2_0, dv2_0);
      s_gv_t(g1 * (2 * H) + H + lane) = fma4(th2_1, v2_1, hh2_1, dv2_1);
      s_gv_h(g0 * (2 * H) + lane) = mul4(hh2_0, g2_0);
      s_gv_h(g1 * (2 * H) + lane) = mul4(hh2_1, g2_1);
      s_gv_h(g0 * (2 * H) + H + lane) = mul4(hh2_0, v2_0);
      s_gv_h(g1 * (2 * H) + H + lane) = mul4(hh2_1, v2_1);
    }
    __syncthreads();

    // Stage A2: Wavefront-balanced dW1 (R=8, C=2).
    {
      const int row_base = warp_id * 8;
      if (full_tile) {
#pragma unroll 2
        for (int g = 0; g < N_G4; ++g) {
          const float4 gvt0 = s_gv_t(g * (2 * H) + lane);
          const float4 gvt1 = s_gv_t(g * (2 * H) + 32 + lane);
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            const float4 hr = s_h1(g * H + row_base + r);
            acc_w1[r][0] +=
                hr.x * gvt0.x + hr.y * gvt0.y + hr.z * gvt0.z + hr.w * gvt0.w;
            acc_w1[r][1] +=
                hr.x * gvt1.x + hr.y * gvt1.y + hr.z * gvt1.z + hr.w * gvt1.w;
          }
          const float4 gvh0 = s_gv_h(g * (2 * H) + lane);
          const float4 gvh1 = s_gv_h(g * (2 * H) + 32 + lane);
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            const float4 dhr = s_dh1(g * H + row_base + r);
            acc_w1[r][0] += dhr.x * gvh0.x + dhr.y * gvh0.y + dhr.z * gvh0.z +
                            dhr.w * gvh0.w;
            acc_w1[r][1] += dhr.x * gvh1.x + dhr.y * gvh1.y + dhr.z * gvh1.z +
                            dhr.w * gvh1.w;
          }
        }
      } else {
        for (int g = 0; g < valid_g4; ++g) {
          const float4 gvt0 = s_gv_t(g * (2 * H) + lane);
          const float4 gvt1 = s_gv_t(g * (2 * H) + 32 + lane);
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            const float4 hr = s_h1(g * H + row_base + r);
            acc_w1[r][0] +=
                hr.x * gvt0.x + hr.y * gvt0.y + hr.z * gvt0.z + hr.w * gvt0.w;
            acc_w1[r][1] +=
                hr.x * gvt1.x + hr.y * gvt1.y + hr.z * gvt1.z + hr.w * gvt1.w;
          }
          const float4 gvh0 = s_gv_h(g * (2 * H) + lane);
          const float4 gvh1 = s_gv_h(g * (2 * H) + 32 + lane);
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            const float4 dhr = s_dh1(g * H + row_base + r);
            acc_w1[r][0] += dhr.x * gvh0.x + dhr.y * gvh0.y + dhr.z * gvh0.z +
                            dhr.w * gvh0.w;
            acc_w1[r][1] += dhr.x * gvh1.x + dhr.y * gvh1.y + dhr.z * gvh1.z +
                            dhr.w * gvh1.w;
          }
        }
      }
    }

    // Step 6: Layer 2 Linear reverse with float4 sw1_f4 loads.
    float4 th1_0 = make_float4(0, 0, 0, 0), hh1_0 = make_float4(0, 0, 0, 0);
    float4 th1_1 = make_float4(0, 0, 0, 0), hh1_1 = make_float4(0, 0, 0, 0);
    if (e_base < E) {
      float4 w = sw1_f4[lane * W1_F4 + 0];
#pragma unroll 8
      for (int j4 = 0; j4 < 16; ++j4) {
        const int j = j4 * 4;
        const float4 t0a = s_gv_t(g0 * (2 * H) + j + 0);
        const float4 t0b = s_gv_t(g0 * (2 * H) + j + 1);
        const float4 t0c = s_gv_t(g0 * (2 * H) + j + 2);
        const float4 t0d = s_gv_t(g0 * (2 * H) + j + 3);
        const float4 h0a = s_gv_h(g0 * (2 * H) + j + 0);
        const float4 h0b = s_gv_h(g0 * (2 * H) + j + 1);
        const float4 h0c = s_gv_h(g0 * (2 * H) + j + 2);
        const float4 h0d = s_gv_h(g0 * (2 * H) + j + 3);
        const float4 t1a = s_gv_t(g1 * (2 * H) + j + 0);
        const float4 t1b = s_gv_t(g1 * (2 * H) + j + 1);
        const float4 t1c = s_gv_t(g1 * (2 * H) + j + 2);
        const float4 t1d = s_gv_t(g1 * (2 * H) + j + 3);
        const float4 h1a = s_gv_h(g1 * (2 * H) + j + 0);
        const float4 h1b = s_gv_h(g1 * (2 * H) + j + 1);
        const float4 h1c = s_gv_h(g1 * (2 * H) + j + 2);
        const float4 h1d = s_gv_h(g1 * (2 * H) + j + 3);
        float4 nw;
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

    // Recompute Gaussian values and slopes for the first weight gradient.
    float4 bd1_loc = make_float4(0, 0, 0, 0);
    float4 pbd2_loc = make_float4(0, 0, 0, 0);
    if (e_base < E) {
      const float* __restrict__ x = pack.br[blockIdx.y].x;
      const float coeff = pack.br[blockIdx.y].coeff;
      const float x_in =
          (lane < 8 && (e_base + lane) < E) ? x[e_base + lane] : 0.0f;
      const float p_in = 1.f;
      const float ck = s_c[lane16];
      float bv[4], dbv[4];
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const int idx = half * 4 + m;
        const float xe = __shfl_sync(FULL_MASK, x_in, idx);
        const float pe = __shfl_sync(FULL_MASK, p_in, idx);
        if (e_base + idx < E) {
          const float d = xe - ck;
          const float b = expf(coeff * d * d);
          const float two_a_d = 2.0f * coeff * d;
          const float bd = two_a_d * b;
          bv[m] = b;
          dbv[m] = pe * bd;

        } else {
          bv[m] = 0.0f;
          dbv[m] = 0.0f;
        }
      }
      s_b_re((g0 + half) * N_RBF + lane16) =
          make_float4(bv[0], bv[1], bv[2], bv[3]);
      s_db_re((g0 + half) * N_RBF + lane16) =
          make_float4(dbv[0], dbv[1], dbv[2], dbv[3]);

      s_gv_t(g0 * (2 * H) + lane) = fma4(th1_0, g1_0, hh1_0, dg1_0);
      s_gv_t(g1 * (2 * H) + lane) = fma4(th1_1, g1_1, hh1_1, dg1_1);
      s_gv_t(g0 * (2 * H) + H + lane) = fma4(th1_0, v1_0, hh1_0, dv1_0);
      s_gv_t(g1 * (2 * H) + H + lane) = fma4(th1_1, v1_1, hh1_1, dv1_1);
      s_gv_h(g0 * (2 * H) + lane) = mul4(hh1_0, g1_0);
      s_gv_h(g1 * (2 * H) + lane) = mul4(hh1_1, g1_1);
      s_gv_h(g0 * (2 * H) + H + lane) = mul4(hh1_0, v1_0);
      s_gv_h(g1 * (2 * H) + H + lane) = mul4(hh1_1, v1_1);
    }
    __syncthreads();

    // Wavefront-balanced dW0 (R=4, C=2).
    {
      const int row_base = warp_id * 4;
      if (full_tile) {
#pragma unroll 2
        for (int g = 0; g < N_G4; ++g) {
          const float4 gvt0 = s_gv_t(g * (2 * H) + lane);
          const float4 gvt1 = s_gv_t(g * (2 * H) + 32 + lane);
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            const float4 br = s_b_re(g * N_RBF + row_base + r);
            acc_w0[r][0] +=
                br.x * gvt0.x + br.y * gvt0.y + br.z * gvt0.z + br.w * gvt0.w;
            acc_w0[r][1] +=
                br.x * gvt1.x + br.y * gvt1.y + br.z * gvt1.z + br.w * gvt1.w;
          }
          const float4 gvh0 = s_gv_h(g * (2 * H) + lane);
          const float4 gvh1 = s_gv_h(g * (2 * H) + 32 + lane);
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            const float4 dbr = s_db_re(g * N_RBF + row_base + r);
            acc_w0[r][0] += dbr.x * gvh0.x + dbr.y * gvh0.y + dbr.z * gvh0.z +
                            dbr.w * gvh0.w;
            acc_w0[r][1] += dbr.x * gvh1.x + dbr.y * gvh1.y + dbr.z * gvh1.z +
                            dbr.w * gvh1.w;
          }
        }
      } else {
        for (int g = 0; g < valid_g4; ++g) {
          const float4 gvt0 = s_gv_t(g * (2 * H) + lane);
          const float4 gvt1 = s_gv_t(g * (2 * H) + 32 + lane);
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            const float4 br = s_b_re(g * N_RBF + row_base + r);
            acc_w0[r][0] +=
                br.x * gvt0.x + br.y * gvt0.y + br.z * gvt0.z + br.w * gvt0.w;
            acc_w0[r][1] +=
                br.x * gvt1.x + br.y * gvt1.y + br.z * gvt1.z + br.w * gvt1.w;
          }
          const float4 gvh0 = s_gv_h(g * (2 * H) + lane);
          const float4 gvh1 = s_gv_h(g * (2 * H) + 32 + lane);
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            const float4 dbr = s_db_re(g * N_RBF + row_base + r);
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

  constexpr size_t OFF_H1 = 0;
  constexpr size_t OFF_DH1 = OFF_H1 + N_GRPS * H * sizeof(float4);
  constexpr size_t OFF_GV_T = OFF_DH1 + N_GRPS * H * sizeof(float4);
  constexpr size_t OFF_GV_H = OFF_GV_T + N_GRPS * (2 * H) * sizeof(float4);
  constexpr size_t OFF_DH2 = OFF_GV_T;
  constexpr size_t OFF_GY = OFF_DH2 + N_GRPS * H * sizeof(float4);

  extern __shared__ unsigned char smem_raw[];
  auto s_h1 = [&](int idx) __attribute__((always_inline)) -> float4& {
    return reinterpret_cast<float4*>(smem_raw + OFF_H1)[idx];
  };
  auto s_dh1 = [&](int idx) __attribute__((always_inline)) -> float4& {
    return reinterpret_cast<float4*>(smem_raw + OFF_DH1)[idx];
  };
  auto s_gv_t = [&](int idx) __attribute__((always_inline)) -> float4& {
    return reinterpret_cast<float4*>(smem_raw + OFF_GV_T)[idx];
  };
  auto s_gv_h = [&](int idx) __attribute__((always_inline)) -> float4& {
    return reinterpret_cast<float4*>(smem_raw + OFF_GV_H)[idx];
  };
  auto s_dh2 = [&](int idx) __attribute__((always_inline)) -> float4& {
    return reinterpret_cast<float4*>(smem_raw + OFF_DH2)[idx];
  };
  // The output projection and layer-2 adjoints have disjoint lifetimes.
  float4* s_h2 = reinterpret_cast<float4*>(smem_raw + OFF_GV_H);
  float4* s_primal = s_h2 + N_GRPS * H;
  auto s_gy = [&](int idx) __attribute__((always_inline)) -> float4& {
    return reinterpret_cast<float4*>(smem_raw + OFF_GY)[idx];
  };
  auto s_b_re = [&](int idx) __attribute__((always_inline)) -> float4& {
    return reinterpret_cast<float4*>(smem_raw + OFF_H1)[idx];
  };
  auto s_db_re = [&](int idx) __attribute__((always_inline)) -> float4& {
    return reinterpret_cast<float4*>(smem_raw + OFF_DH1)[idx];
  };
  const auto* s_w1 = reinterpret_cast<const float*>(smem_raw + G::w1);
  const auto* s_w0 = reinterpret_cast<const float*>(smem_raw + G::w0);
  const auto* s_w2 = reinterpret_cast<const float*>(smem_raw + G::w2);
  const auto* s_c = reinterpret_cast<const float*>(smem_raw + G::centers);
  G::stage(pack.br[blockIdx.y], smem_raw);

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int lane16 = lane & 15;
  const int half = lane >> 4;
  const int grp = warp_id;
  const int n0 = lane;
  const int n1 = lane + 32;

  const float4* sw1_f4 = reinterpret_cast<const float4*>(s_w1);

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

    // Step 1: Parallel 32-lane dual RBF into warp's own s_h1 / s_dh1 slice.
    if (g_e0 < E) {
      const float* __restrict__ x = pack.br[blockIdx.y].x;
      const float coeff = pack.br[blockIdx.y].coeff;
      const float x_in =
          (lane < 4 && (g_e0 + lane) < E) ? x[g_e0 + lane] : 0.0f;
      const float p_in = 1.f;
      const float ck = s_c[lane16];
      const float x0 = __shfl_sync(FULL_MASK, x_in, half * 2);
      const float x1 = __shfl_sync(FULL_MASK, x_in, half * 2 + 1);
      const float p0 = __shfl_sync(FULL_MASK, p_in, half * 2);
      const float p1 = __shfl_sync(FULL_MASK, p_in, half * 2 + 1);
      float b0 = 0.0f, b1 = 0.0f, db0 = 0.0f, db1 = 0.0f;
      if (g_e0 + half * 2 < E) {
        const float d = x0 - ck;
        b0 = expf(coeff * d * d);
        db0 = p0 * (2.0f * coeff * d * b0);
      }
      if (g_e0 + half * 2 + 1 < E) {
        const float d = x1 - ck;
        b1 = expf(coeff * d * d);
        db1 = p1 * (2.0f * coeff * d * b1);
      }
      const float b2 = __shfl_xor_sync(FULL_MASK, b0, 16);
      const float b3 = __shfl_xor_sync(FULL_MASK, b1, 16);
      const float db2 = __shfl_xor_sync(FULL_MASK, db0, 16);
      const float db3 = __shfl_xor_sync(FULL_MASK, db1, 16);
      if (lane < 16) {
        s_h1(grp * H + lane) = make_float4(b0, b1, b2, b3);
        s_dh1(grp * H + lane) = make_float4(db0, db1, db2, db3);
      }
    }
    __syncwarp();

    // Step 2: Dual Layer 1 forward (pipelined, 2 neurons/lane).
    float4 g1_0 = make_float4(0, 0, 0, 0), v1_0 = make_float4(0, 0, 0, 0);
    float4 dg1_0 = make_float4(0, 0, 0, 0), dv1_0 = make_float4(0, 0, 0, 0);
    float4 g1_1 = make_float4(0, 0, 0, 0), v1_1 = make_float4(0, 0, 0, 0);
    float4 dg1_1 = make_float4(0, 0, 0, 0), dv1_1 = make_float4(0, 0, 0, 0);
    if (g_e0 < E) {
      float4 bv = s_h1(grp * H + 0);
      float4 dbv = s_dh1(grp * H + 0);
      float wg0 = s_w0[0 * W0_STRIDE + n0];
      float wg1 = s_w0[0 * W0_STRIDE + n1];
      float wv0 = s_w0[0 * W0_STRIDE + H + n0];
      float wv1 = s_w0[0 * W0_STRIDE + H + n1];
#pragma unroll 2
      for (int k = 0; k < N_RBF; ++k) {
        float4 nbv, ndbv;
        float nwg0, nwg1, nwv0, nwv1;
        if (k + 1 < N_RBF) {
          nbv = s_h1(grp * H + k + 1);
          ndbv = s_dh1(grp * H + k + 1);
          nwg0 = s_w0[(k + 1) * W0_STRIDE + n0];
          nwg1 = s_w0[(k + 1) * W0_STRIDE + n1];
          nwv0 = s_w0[(k + 1) * W0_STRIDE + H + n0];
          nwv1 = s_w0[(k + 1) * W0_STRIDE + H + n1];
        }
        g1_0.x += bv.x * wg0;
        g1_0.y += bv.y * wg0;
        g1_0.z += bv.z * wg0;
        g1_0.w += bv.w * wg0;
        v1_0.x += bv.x * wv0;
        v1_0.y += bv.y * wv0;
        v1_0.z += bv.z * wv0;
        v1_0.w += bv.w * wv0;
        dg1_0.x += dbv.x * wg0;
        dg1_0.y += dbv.y * wg0;
        dg1_0.z += dbv.z * wg0;
        dg1_0.w += dbv.w * wg0;
        dv1_0.x += dbv.x * wv0;
        dv1_0.y += dbv.y * wv0;
        dv1_0.z += dbv.z * wv0;
        dv1_0.w += dbv.w * wv0;
        g1_1.x += bv.x * wg1;
        g1_1.y += bv.y * wg1;
        g1_1.z += bv.z * wg1;
        g1_1.w += bv.w * wg1;
        v1_1.x += bv.x * wv1;
        v1_1.y += bv.y * wv1;
        v1_1.z += bv.z * wv1;
        v1_1.w += bv.w * wv1;
        dg1_1.x += dbv.x * wg1;
        dg1_1.y += dbv.y * wg1;
        dg1_1.z += dbv.z * wg1;
        dg1_1.w += dbv.w * wg1;
        dv1_1.x += dbv.x * wv1;
        dv1_1.y += dbv.y * wv1;
        dv1_1.z += dbv.z * wv1;
        dv1_1.w += dbv.w * wv1;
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
      s_h1(grp * H + n0) = h0;
      s_dh1(grp * H + n0) = dh0;
      s_h1(grp * H + n1) = h1;
      s_dh1(grp * H + n1) = dh1;
    }
    __syncwarp();

    // Step 3: Dual Layer 2 forward (pipelined, 2 neurons/lane).
    float4 g2_0 = make_float4(0, 0, 0, 0), v2_0 = make_float4(0, 0, 0, 0);
    float4 dg2_0 = make_float4(0, 0, 0, 0), dv2_0 = make_float4(0, 0, 0, 0);
    float4 g2_1 = make_float4(0, 0, 0, 0), v2_1 = make_float4(0, 0, 0, 0);
    float4 dg2_1 = make_float4(0, 0, 0, 0), dv2_1 = make_float4(0, 0, 0, 0);
    if (g_e0 < E) {
      float4 hv = s_h1(grp * H + 0);
      float4 dhv = s_dh1(grp * H + 0);
      float wg0 = s_w1[0 * W1_STRIDE + n0];
      float wg1 = s_w1[0 * W1_STRIDE + n1];
      float wv0 = s_w1[0 * W1_STRIDE + H + n0];
      float wv1 = s_w1[0 * W1_STRIDE + H + n1];
#pragma unroll 8
      for (int i = 0; i < H; ++i) {
        float4 nhv, ndhv;
        float nwg0, nwg1, nwv0, nwv1;
        if (i + 1 < H) {
          nhv = s_h1(grp * H + i + 1);
          ndhv = s_dh1(grp * H + i + 1);
          nwg0 = s_w1[(i + 1) * W1_STRIDE + n0];
          nwg1 = s_w1[(i + 1) * W1_STRIDE + n1];
          nwv0 = s_w1[(i + 1) * W1_STRIDE + H + n0];
          nwv1 = s_w1[(i + 1) * W1_STRIDE + H + n1];
        }
        g2_0.x += hv.x * wg0;
        g2_0.y += hv.y * wg0;
        g2_0.z += hv.z * wg0;
        g2_0.w += hv.w * wg0;
        v2_0.x += hv.x * wv0;
        v2_0.y += hv.y * wv0;
        v2_0.z += hv.z * wv0;
        v2_0.w += hv.w * wv0;
        dg2_0.x += dhv.x * wg0;
        dg2_0.y += dhv.y * wg0;
        dg2_0.z += dhv.z * wg0;
        dg2_0.w += dhv.w * wg0;
        dv2_0.x += dhv.x * wv0;
        dv2_0.y += dhv.y * wv0;
        dv2_0.z += dhv.z * wv0;
        dv2_0.w += dhv.w * wv0;
        g2_1.x += hv.x * wg1;
        g2_1.y += hv.y * wg1;
        g2_1.z += hv.z * wg1;
        g2_1.w += hv.w * wg1;
        v2_1.x += hv.x * wv1;
        v2_1.y += hv.y * wv1;
        v2_1.z += hv.z * wv1;
        v2_1.w += hv.w * wv1;
        dg2_1.x += dhv.x * wg1;
        dg2_1.y += dhv.y * wg1;
        dg2_1.z += dhv.z * wg1;
        dg2_1.w += dhv.w * wg1;
        dv2_1.x += dhv.x * wv1;
        dv2_1.y += dhv.y * wv1;
        dv2_1.z += dhv.z * wv1;
        dv2_1.w += dhv.w * wv1;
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

      s_h2[grp * H + n0] = u0;
      s_h2[grp * H + n1] = u1;

      s_dh2(grp * H + n0) = dh2_0;
      s_dh2(grp * H + n1) = dh2_1;
    }
    __syncwarp();

    // Step 4: Read the two output adjoints or emit the JVP for a force VJP.

    const int g = grp;
    if (lane < C_OUT) {
      const auto& br = pack.br[blockIdx.y];
      const int64_t e = tile_base + 4 * g;
      s_gy(g * C_OUT + lane) = load_adjoints<C_OUT>(br.slope_grad, e, lane, E);
      s_primal[g * C_OUT + lane] =
          load_adjoints<C_OUT>(br.value_grad, e, lane, E);
    }

    __syncthreads();

    // Stage A1: Split-K dW2 (C_OUT <= 16) or full-lane dW2 + hat_h2.

    dual_projection_grad<H, C_OUT>(acc_w2, s_h2, &s_dh2(0), s_primal, &s_gy(0),
                                   valid_grps);

    float4 th2_0 = make_float4(0, 0, 0, 0), th2_1 = make_float4(0, 0, 0, 0);
    float4 hh2_0 = make_float4(0, 0, 0, 0), hh2_1 = make_float4(0, 0, 0, 0);
    if (g_e0 < E) {
#pragma unroll 2
      for (int c = 0; c < C_OUT; ++c) {
        const float4 gy4 = s_gy(grp * C_OUT + c);
        const float w0 = s_w2[n0 * W2_STRIDE + c];
        const float w1 = s_w2[n1 * W2_STRIDE + c];
        hh2_0.x += gy4.x * w0;
        hh2_0.y += gy4.y * w0;
        hh2_0.z += gy4.z * w0;
        hh2_0.w += gy4.w * w0;
        hh2_1.x += gy4.x * w1;
        hh2_1.y += gy4.y * w1;
        hh2_1.z += gy4.z * w1;
        hh2_1.w += gy4.w * w1;

        const float4 gp4 = s_primal[grp * C_OUT + c];
        th2_0.x += gp4.x * w0;
        th2_0.y += gp4.y * w0;
        th2_0.z += gp4.z * w0;
        th2_0.w += gp4.w * w0;
        th2_1.x += gp4.x * w1;
        th2_1.y += gp4.y * w1;
        th2_1.z += gp4.z * w1;
        th2_1.w += gp4.w * w1;
      }
    }
    __syncthreads();

    // Step 5: Layer 2 SwiGLU reverse.
    if (g_e0 < E) {
      s_gv_t(grp * (2 * H) + n0) = fma4(th2_0, g2_0, hh2_0, dg2_0);
      s_gv_t(grp * (2 * H) + n1) = fma4(th2_1, g2_1, hh2_1, dg2_1);
      s_gv_t(grp * (2 * H) + H + n0) = fma4(th2_0, v2_0, hh2_0, dv2_0);
      s_gv_t(grp * (2 * H) + H + n1) = fma4(th2_1, v2_1, hh2_1, dv2_1);
      s_gv_h(grp * (2 * H) + n0) = mul4(hh2_0, g2_0);
      s_gv_h(grp * (2 * H) + n1) = mul4(hh2_1, g2_1);
      s_gv_h(grp * (2 * H) + H + n0) = mul4(hh2_0, v2_0);
      s_gv_h(grp * (2 * H) + H + n1) = mul4(hh2_1, v2_1);
    }
    __syncthreads();

    // Stage A2: C-pipelined wavefront-balanced dW1 (R=8, C=4).
    {
      const int row_base = warp_id * 8;
      if (full_tile) {
        float4 gvt_cur = s_gv_t(0 * (2 * H) + lane);
#pragma unroll 2
        for (int g = 0; g < N_GRPS; ++g) {
          float4 hr[8];
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            hr[r] = s_h1(g * H + row_base + r);
          }
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            float4 gvt_nxt;
            if (c + 1 < 4) {
              gvt_nxt = s_gv_t(g * (2 * H) + (c + 1) * WARP_SIZE + lane);
            } else {
              gvt_nxt = s_gv_h(g * (2 * H) + lane);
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
            hr[r] = s_dh1(g * H + row_base + r);
          }
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            float4 gvh_nxt;
            if (c + 1 < 4) {
              gvh_nxt = s_gv_h(g * (2 * H) + (c + 1) * WARP_SIZE + lane);
            } else if (g + 1 < N_GRPS) {
              gvh_nxt = s_gv_t((g + 1) * (2 * H) + lane);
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
            hr[r] = s_h1(g * H + row_base + r);
          }
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const float4 gvt = s_gv_t(g * (2 * H) + c * WARP_SIZE + lane);
#pragma unroll
            for (int r = 0; r < 8; ++r) {
              acc_w1[r][c] += hr[r].x * gvt.x + hr[r].y * gvt.y +
                              hr[r].z * gvt.z + hr[r].w * gvt.w;
            }
          }
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            hr[r] = s_dh1(g * H + row_base + r);
          }
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const float4 gvh = s_gv_h(g * (2 * H) + c * WARP_SIZE + lane);
#pragma unroll
            for (int r = 0; r < 8; ++r) {
              acc_w1[r][c] += hr[r].x * gvh.x + hr[r].y * gvh.y +
                              hr[r].z * gvh.z + hr[r].w * gvh.w;
            }
          }
        }
      }
    }

    // Step 6: Layer 2 Linear reverse with interleaved t/h pipeline.
    float4 th1_0 = make_float4(0, 0, 0, 0), hh1_0 = make_float4(0, 0, 0, 0);
    float4 th1_1 = make_float4(0, 0, 0, 0), hh1_1 = make_float4(0, 0, 0, 0);
    if (g_e0 < E) {
      float4 t0 = s_gv_t(grp * (2 * H) + 0);
      float4 t1 = s_gv_t(grp * (2 * H) + 1);
      float4 t2 = s_gv_t(grp * (2 * H) + 2);
      float4 t3 = s_gv_t(grp * (2 * H) + 3);
      float4 w0 = sw1_f4[n0 * W1_F4 + 0];
      float4 w1 = sw1_f4[n1 * W1_F4 + 0];
#pragma unroll 8
      for (int j4 = 0; j4 < 32; ++j4) {
        const int j = j4 * 4;
        const float4 h0 = s_gv_h(grp * (2 * H) + j + 0);
        const float4 h1 = s_gv_h(grp * (2 * H) + j + 1);
        const float4 h2 = s_gv_h(grp * (2 * H) + j + 2);
        const float4 h3 = s_gv_h(grp * (2 * H) + j + 3);
        th1_0.x += t0.x * w0.x + t1.x * w0.y + t2.x * w0.z + t3.x * w0.w;
        th1_0.y += t0.y * w0.x + t1.y * w0.y + t2.y * w0.z + t3.y * w0.w;
        th1_0.z += t0.z * w0.x + t1.z * w0.y + t2.z * w0.z + t3.z * w0.w;
        th1_0.w += t0.w * w0.x + t1.w * w0.y + t2.w * w0.z + t3.w * w0.w;
        th1_1.x += t0.x * w1.x + t1.x * w1.y + t2.x * w1.z + t3.x * w1.w;
        th1_1.y += t0.y * w1.x + t1.y * w1.y + t2.y * w1.z + t3.y * w1.w;
        th1_1.z += t0.z * w1.x + t1.z * w1.y + t2.z * w1.z + t3.z * w1.w;
        th1_1.w += t0.w * w1.x + t1.w * w1.y + t2.w * w1.z + t3.w * w1.w;
        float4 nw0, nw1;
        if (j4 + 1 < 32) {
          const int nj = (j4 + 1) * 4;
          t0 = s_gv_t(grp * (2 * H) + nj + 0);
          t1 = s_gv_t(grp * (2 * H) + nj + 1);
          t2 = s_gv_t(grp * (2 * H) + nj + 2);
          t3 = s_gv_t(grp * (2 * H) + nj + 3);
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

    // Recompute Gaussian values and slopes for the first weight gradient.
    float2 bd1_loc = make_float2(0.0f, 0.0f);
    float2 pbd2_loc = make_float2(0.0f, 0.0f);
    if (g_e0 < E) {
      const float* __restrict__ x = pack.br[blockIdx.y].x;
      const float coeff = pack.br[blockIdx.y].coeff;
      const float x_in =
          (lane < 4 && (g_e0 + lane) < E) ? x[g_e0 + lane] : 0.0f;
      const float p_in = 1.f;
      const float ck = s_c[lane16];
      const float x0 = __shfl_sync(FULL_MASK, x_in, half * 2);
      const float x1 = __shfl_sync(FULL_MASK, x_in, half * 2 + 1);
      const float p0 = __shfl_sync(FULL_MASK, p_in, half * 2);
      const float p1 = __shfl_sync(FULL_MASK, p_in, half * 2 + 1);
      float b0 = 0.0f, b1 = 0.0f, db0 = 0.0f, db1 = 0.0f;
      if (g_e0 + half * 2 < E) {
        const float d = x0 - ck;
        b0 = expf(coeff * d * d);
        const float two_a_d = 2.0f * coeff * d;
        const float bd = two_a_d * b0;
        db0 = p0 * bd;
      }
      if (g_e0 + half * 2 + 1 < E) {
        const float d = x1 - ck;
        b1 = expf(coeff * d * d);
        const float two_a_d = 2.0f * coeff * d;
        const float bd = two_a_d * b1;
        db1 = p1 * bd;
      }
      const float b2 = __shfl_xor_sync(FULL_MASK, b0, 16);
      const float b3 = __shfl_xor_sync(FULL_MASK, b1, 16);
      const float db2 = __shfl_xor_sync(FULL_MASK, db0, 16);
      const float db3 = __shfl_xor_sync(FULL_MASK, db1, 16);
      if (lane < 16) {
        s_b_re(grp * N_RBF + lane) = make_float4(b0, b1, b2, b3);
        s_db_re(grp * N_RBF + lane) = make_float4(db0, db1, db2, db3);
      }

      s_gv_t(grp * (2 * H) + n0) = fma4(th1_0, g1_0, hh1_0, dg1_0);
      s_gv_t(grp * (2 * H) + n1) = fma4(th1_1, g1_1, hh1_1, dg1_1);
      s_gv_t(grp * (2 * H) + H + n0) = fma4(th1_0, v1_0, hh1_0, dv1_0);
      s_gv_t(grp * (2 * H) + H + n1) = fma4(th1_1, v1_1, hh1_1, dv1_1);
      s_gv_h(grp * (2 * H) + n0) = mul4(hh1_0, g1_0);
      s_gv_h(grp * (2 * H) + n1) = mul4(hh1_1, g1_1);
      s_gv_h(grp * (2 * H) + H + n0) = mul4(hh1_0, v1_0);
      s_gv_h(grp * (2 * H) + H + n1) = mul4(hh1_1, v1_1);
    }
    __syncthreads();

    // Pipelined wavefront-balanced dW0 (R=4, C=2).
    {
      const int row_base = (warp_id >> 1) * 4;
      const int col_base = (warp_id & 1) * 64 + lane;
      if (full_tile) {
        float4 gvt0 = s_gv_t(0 * (2 * H) + col_base);
        float4 gvt1 = s_gv_t(0 * (2 * H) + col_base + 32);
#pragma unroll 2
        for (int g = 0; g < N_GRPS; ++g) {
          float4 br[4];
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            br[r] = s_b_re(g * N_RBF + row_base + r);
          }
          const float4 gvh0 = s_gv_h(g * (2 * H) + col_base);
          const float4 gvh1 = s_gv_h(g * (2 * H) + col_base + 32);
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            acc_w0[r][0] += br[r].x * gvt0.x + br[r].y * gvt0.y +
                            br[r].z * gvt0.z + br[r].w * gvt0.w;
            acc_w0[r][1] += br[r].x * gvt1.x + br[r].y * gvt1.y +
                            br[r].z * gvt1.z + br[r].w * gvt1.w;
          }
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            br[r] = s_db_re(g * N_RBF + row_base + r);
          }
          if (g + 1 < N_GRPS) {
            gvt0 = s_gv_t((g + 1) * (2 * H) + col_base);
            gvt1 = s_gv_t((g + 1) * (2 * H) + col_base + 32);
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
          const float4 gvt0 = s_gv_t(g * (2 * H) + col_base);
          const float4 gvt1 = s_gv_t(g * (2 * H) + col_base + 32);
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            const float4 br = s_b_re(g * N_RBF + row_base + r);
            acc_w0[r][0] +=
                br.x * gvt0.x + br.y * gvt0.y + br.z * gvt0.z + br.w * gvt0.w;
            acc_w0[r][1] +=
                br.x * gvt1.x + br.y * gvt1.y + br.z * gvt1.z + br.w * gvt1.w;
          }
          const float4 gvh0 = s_gv_h(g * (2 * H) + col_base);
          const float4 gvh1 = s_gv_h(g * (2 * H) + col_base + 32);
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            const float4 dbr = s_db_re(g * N_RBF + row_base + r);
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
