// SPDX-License-Identifier: LGPL-3.0-or-later
// Radial values, unit input slopes and ordinary parameter VJPs.
#include "radial_mlp.cuh"

namespace deepmd::training::radial_mlp {
namespace {

using namespace math;

// The last projection uses each branch's output width. The launch reserves
// enough space for the widest branch, including its Gaussian centers.
template <int H, int Warps, int Edges, bool Slopes>
struct ProjectionTile {
  static constexpr int columns = 2 * H / WARP_SIZE;
  static constexpr int rows = Edges * (Slopes ? 2 : 1);
  static constexpr int warp_elements = H * rows;
  static constexpr int w1 = N_RBF * 2 * H;
  static constexpr int hidden = w1 + H * 2 * H;
  static constexpr int w2 = hidden + Warps * warp_elements;

  __host__ __device__ static constexpr int centers(int width) {
    return w2 + H * width;
  }

  static constexpr size_t bytes(int width) {
    return (centers(width) + N_RBF) * sizeof(float);
  }

  float *up, *weights, *down, *center;
  float4* values;

  __device__ ProjectionTile(const Projection& br, float* data)
      : up(data),
        weights(data + w1),
        down(data + w2),
        center(data + centers(br.c_out)),
        values(reinterpret_cast<float4*>(
            data + hidden + (threadIdx.x / WARP_SIZE) * warp_elements)) {
    constexpr int threads = Warps * WARP_SIZE;
    const int tid = threadIdx.x;
    for (int i = tid; i < w1; i += threads) {
      up[i] = br.w0[i];
    }
    // Both projections read the hidden rows in the order in which the
    // two half-warps emit their gate products.
    auto stage = [&](float* target, const float* source, int width) {
      for (int i = tid; i < H * width; i += threads) {
        const int slot = i / width;
        const int original = (slot & 15) * columns + (slot >> 4);
        target[i] = source[original * width + i - slot * width];
      }
    };
    stage(weights, br.w1, 2 * H);
    stage(down, br.w2, br.c_out);
    if (tid < N_RBF) {
      center[tid] = br.centers[tid];
    }
    __syncthreads();
  }

  // A packet holds four values or two values followed by their slopes.
  // The two half-warps exchange opposite edge halves to align gate and
  // value channels. Both projections reuse the same hidden plane.
  __device__ __forceinline__ void store_gate(
      const float (&acc)[rows][columns]) const {
    constexpr int chunks = rows / 8;
    constexpr int entries = Slopes ? 2 : 4;
    const int lane = threadIdx.x & 31, half = lane >> 4;
    __syncwarp();
#pragma unroll
    for (int c = 0; c < columns; ++c) {
#pragma unroll
      for (int ch = 0; ch < chunks; ++ch) {
        float out[4];
        auto exchange = [&](int i) {
          const float lo = acc[4 * ch + i][c];
          const float hi = acc[4 * (chunks + ch) + i][c];
          const float other = __shfl_xor_sync(FULL_MASK, half ? lo : hi, 16);
          return half ? make_float2(other, hi) : make_float2(lo, other);
        };
#pragma unroll
        for (int i = 0; i < entries; ++i) {
          const float2 pair = exchange(i);
          if constexpr (Slopes) {
            const float2 tangent = exchange(2 + i);
            float s, ds;
            silu_d01(pair.x, s, ds);
            out[i] = s * pair.y;
            out[2 + i] = ds * tangent.x * pair.y + s * tangent.y;
          } else {
            out[i] = silu_s(pair.x) * pair.y;
          }
        }
        const int slot = c * 16 + (lane & 15);
        values[(half * chunks + ch) * H + slot] =
            make_float4(out[0], out[1], out[2], out[3]);
      }
    }
    __syncwarp();
  }
};

template <int H, int N_WARPS, int B_EDGES, int MIN_BLKS, int UNROLL_L2>
__global__ void __launch_bounds__(N_WARPS* WARP_SIZE, MIN_BLKS)
    radial_mlp_2l_fwd_fp32_kernel(Projections pack, int64_t E) {
  static_assert(H == 32 || H == 64, "H must be 32 or 64");
  static_assert(B_EDGES == 8 || B_EDGES == 16, "B_EDGES must be 8 or 16");
  using Tile = ProjectionTile<H, N_WARPS, B_EDGES, false>;
  constexpr int HALF_B = B_EDGES / 2;
  constexpr int W_COLS = Tile::columns;
  constexpr int F4_PER_HALF = Tile::rows / 8;
  extern __shared__ __align__(16) float storage[];
  const Tile tile(pack.br[blockIdx.y], storage);

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int lane16 = lane & 15;
  const int half = lane >> 4;
  float4* wh_f4 = tile.values;
  const float4* sw0_f4 = reinterpret_cast<const float4*>(tile.up);
  const float4* sw1_f4 = reinterpret_cast<const float4*>(tile.weights);
  const float2* sw0_f2 = reinterpret_cast<const float2*>(tile.up);
  const float2* sw1_f2 = reinterpret_cast<const float2*>(tile.weights);

  const int64_t num_wtiles = (E + B_EDGES - 1) / B_EDGES;
  const int64_t stride_w = static_cast<int64_t>(gridDim.x) * N_WARPS;
  for (int64_t wt = static_cast<int64_t>(blockIdx.x) +
                    static_cast<int64_t>(warp_id) * gridDim.x;
       wt < num_wtiles; wt += stride_w) {
    const int64_t e_base = wt * B_EDGES;

    // Step 1: RBF [16, B_EDGES] via warp-shuffle broadcast of x.
    {
      const float* __restrict__ x = pack.br[blockIdx.y].x;
      const float coeff = pack.br[blockIdx.y].coeff;
      const float x_in =
          (lane < B_EDGES && (e_base + lane) < E) ? x[e_base + lane] : 0.0f;
      const float ck = tile.center[lane16];
#pragma unroll
      for (int ch = 0; ch < F4_PER_HALF; ++ch) {
        float bv[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          const int bidx = (half * F4_PER_HALF + ch) * 4 + m;
          const float xe = __shfl_sync(FULL_MASK, x_in, bidx);
          if (e_base + bidx < E) {
            bv[m] = gaussian(xe, ck, coeff).x;
          } else {
            bv[m] = 0.0f;
          }
        }
        wh_f4[(half * F4_PER_HALF + ch) * N_RBF + lane16] =
            make_float4(bv[0], bv[1], bv[2], bv[3]);
      }
    }
    __syncwarp();

    // Step 2: Layer 1 ([B_EDGES, 16] @ [16, 2H]) -> acc[B_EDGES][W_COLS].
    float acc[B_EDGES][W_COLS];
#pragma unroll
    for (int b = 0; b < B_EDGES; ++b) {
#pragma unroll
      for (int c = 0; c < W_COLS; ++c) {
        acc[b][c] = 0.0f;
      }
    }

#pragma unroll 4
    for (int k = 0; k < N_RBF; ++k) {
      float wv[W_COLS];
      if constexpr (W_COLS == 4) {
        const float4 wf = sw0_f4[k * WARP_SIZE + lane];
        wv[0] = wf.x;
        wv[1] = wf.y;
        wv[2] = wf.z;
        wv[3] = wf.w;
      } else {
        const float2 wf = sw0_f2[k * WARP_SIZE + lane];
        wv[0] = wf.x;
        wv[1] = wf.y;
      }
#pragma unroll
      for (int ch = 0; ch < B_EDGES / 4; ++ch) {
        const float4 bf = wh_f4[ch * N_RBF + k];
#pragma unroll
        for (int c = 0; c < W_COLS; ++c) {
          acc[ch * 4 + 0][c] += bf.x * wv[c];
          acc[ch * 4 + 1][c] += bf.y * wv[c];
          acc[ch * 4 + 2][c] += bf.z * wv[c];
          acc[ch * 4 + 3][c] += bf.w * wv[c];
        }
      }
    }

    tile.store_gate(acc);

    // Step 3: Layer 2 ([B_EDGES, H] @ [H, 2H]) over permuted rows.
#pragma unroll
    for (int b = 0; b < B_EDGES; ++b) {
#pragma unroll
      for (int c = 0; c < W_COLS; ++c) {
        acc[b][c] = 0.0f;
      }
    }

#pragma unroll UNROLL_L2
    for (int slot = 0; slot < H; ++slot) {
      float wv[W_COLS];
      if constexpr (W_COLS == 4) {
        const float4 wf = sw1_f4[slot * WARP_SIZE + lane];
        wv[0] = wf.x;
        wv[1] = wf.y;
        wv[2] = wf.z;
        wv[3] = wf.w;
      } else {
        const float2 wf = sw1_f2[slot * WARP_SIZE + lane];
        wv[0] = wf.x;
        wv[1] = wf.y;
      }
#pragma unroll
      for (int ch = 0; ch < B_EDGES / 4; ++ch) {
        const float4 hf = wh_f4[ch * H + slot];
#pragma unroll
        for (int c = 0; c < W_COLS; ++c) {
          acc[ch * 4 + 0][c] += hf.x * wv[c];
          acc[ch * 4 + 1][c] += hf.y * wv[c];
          acc[ch * 4 + 2][c] += hf.z * wv[c];
          acc[ch * 4 + 3][c] += hf.w * wv[c];
        }
      }
    }

    tile.store_gate(acc);

    // Step 4: Output projection ([B_EDGES, H] @ [H, c_out]), parallelized
    // across 4 edge groups when c_out <= 8 and 2 edge halves when c_out <= 16.
    {
      const int c_out = pack.br[blockIdx.y].c_out;
      float* __restrict__ y = pack.br[blockIdx.y].value;
      if (c_out <= 8) {
        const int c = lane & 7;
        const int q = lane >> 3;
        if (c < c_out) {
          if constexpr (B_EDGES == 8) {
            float y0 = 0.f, y1 = 0.f;
            const float2* wh_f2 = reinterpret_cast<const float2*>(wh_f4);
            const int ch = q >> 1;
            const int sub = q & 1;
#pragma unroll 4
            for (int slot = 0; slot < H; ++slot) {
              const float2 h2 = wh_f2[(ch * H + slot) * 2 + sub];
              const float w = tile.down[slot * c_out + c];
              y0 += h2.x * w;
              y1 += h2.y * w;
            }
            const int64_t e0 = e_base + q * 2;
            if (e0 < E) {
              y[e0 * c_out + c] = y0;
            }
            if (e0 + 1 < E) {
              y[(e0 + 1) * c_out + c] = y1;
            }
          } else {
            float ya[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
            for (int slot = 0; slot < H; ++slot) {
              const float4 hf = wh_f4[q * H + slot];
              const float w = tile.down[slot * c_out + c];
              ya[0] += hf.x * w;
              ya[1] += hf.y * w;
              ya[2] += hf.z * w;
              ya[3] += hf.w * w;
            }
#pragma unroll
            for (int m = 0; m < 4; ++m) {
              const int64_t e = e_base + q * 4 + m;
              if (e < E) {
                y[e * c_out + c] = ya[m];
              }
            }
          }
        }
      } else if (c_out <= 16) {
        if (lane16 < c_out) {
          float ya[HALF_B];
#pragma unroll
          for (int b = 0; b < HALF_B; ++b) {
            ya[b] = 0.0f;
          }
#pragma unroll 4
          for (int slot = 0; slot < H; ++slot) {
            const float w = tile.down[slot * c_out + lane16];
#pragma unroll
            for (int ch = 0; ch < F4_PER_HALF; ++ch) {
              const float4 hf = wh_f4[(half * F4_PER_HALF + ch) * H + slot];
              ya[ch * 4 + 0] += hf.x * w;
              ya[ch * 4 + 1] += hf.y * w;
              ya[ch * 4 + 2] += hf.z * w;
              ya[ch * 4 + 3] += hf.w * w;
            }
          }
#pragma unroll
          for (int b = 0; b < HALF_B; ++b) {
            const int64_t e = e_base + half * HALF_B + b;
            if (e < E) {
              y[e * c_out + lane16] = ya[b];
            }
          }
        }
      } else {
        if (lane < c_out) {
          float ya[B_EDGES];
#pragma unroll
          for (int b = 0; b < B_EDGES; ++b) {
            ya[b] = 0.0f;
          }
#pragma unroll 4
          for (int slot = 0; slot < H; ++slot) {
            const float w = tile.down[slot * c_out + lane];
#pragma unroll
            for (int ch = 0; ch < B_EDGES / 4; ++ch) {
              const float4 hf = wh_f4[ch * H + slot];
              ya[ch * 4 + 0] += hf.x * w;
              ya[ch * 4 + 1] += hf.y * w;
              ya[ch * 4 + 2] += hf.z * w;
              ya[ch * 4 + 3] += hf.w * w;
            }
          }
#pragma unroll
          for (int b = 0; b < B_EDGES; ++b) {
            const int64_t e = e_base + b;
            if (e < E) {
              y[e * c_out + lane] = ya[b];
            }
          }
        }
      }
    }
    __syncwarp();
  }
}

template <int H, int N_WARPS, int B_EDGES, int MIN_BLKS, int UNROLL_L2>
__global__ void __launch_bounds__(N_WARPS* WARP_SIZE, MIN_BLKS)
    radial_mlp_2l_jvp_fp32_kernel(Projections pack, int64_t E) {
  if (pack.pair_count) {
    E = *pack.pair_count;
    if (int64_t(blockIdx.x) * B_EDGES >= E) {
      return;
    }
  }
  static_assert(H == 32 || H == 64, "H must be 32 or 64");
  static_assert(B_EDGES == 4 || B_EDGES == 8, "B_EDGES must be 4 or 8");
  using Tile = ProjectionTile<H, N_WARPS, B_EDGES, true>;
  constexpr int W_COLS = Tile::columns;
  constexpr int F4_PER_HALF = Tile::rows / 8;
  extern __shared__ __align__(16) float storage[];
  const Tile tile(pack.br[blockIdx.y], storage);

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int lane16 = lane & 15;
  const int half = lane >> 4;
  float4* wh_f4 = tile.values;
  const float4* sw0_f4 = reinterpret_cast<const float4*>(tile.up);
  const float4* sw1_f4 = reinterpret_cast<const float4*>(tile.weights);
  const float2* sw0_f2 = reinterpret_cast<const float2*>(tile.up);
  const float2* sw1_f2 = reinterpret_cast<const float2*>(tile.weights);

  const int64_t num_wtiles = (E + B_EDGES - 1) / B_EDGES;
  const int64_t stride_w = static_cast<int64_t>(gridDim.x) * N_WARPS;
  for (int64_t wt = static_cast<int64_t>(blockIdx.x) +
                    static_cast<int64_t>(warp_id) * gridDim.x;
       wt < num_wtiles; wt += stride_w) {
    const int64_t e_base = wt * B_EDGES;

    // Step 1: Dual RBF packed as float4(b0, b1, db0, db1) per chunk.
    {
      const float* __restrict__ x = pack.br[blockIdx.y].x;
      const float coeff = pack.br[blockIdx.y].coeff;
      const float x_in =
          (lane < B_EDGES && (e_base + lane) < E) ? x[e_base + lane] : 0.0f;
      const float ck = tile.center[lane16];
#pragma unroll
      for (int ch = 0; ch < F4_PER_HALF; ++ch) {
        const int b0 = (half * F4_PER_HALF + ch) * 2;
        const int b1 = b0 + 1;
        const float x0 = __shfl_sync(FULL_MASK, x_in, b0);
        const float x1 = __shfl_sync(FULL_MASK, x_in, b1);
        const auto a =
            e_base + b0 < E ? gaussian(x0, ck, coeff) : make_float2(0.f, 0.f);
        const auto b =
            e_base + b1 < E ? gaussian(x1, ck, coeff) : make_float2(0.f, 0.f);
        wh_f4[(half * F4_PER_HALF + ch) * N_RBF + lane16] =
            make_float4(a.x, b.x, a.y, b.y);
      }
    }
    __syncwarp();

    // Step 2: Dual Layer 1 ([2*B_EDGES, 16] @ [16, 2H]).
    float acc[2 * B_EDGES][W_COLS];
#pragma unroll
    for (int b = 0; b < 2 * B_EDGES; ++b) {
#pragma unroll
      for (int c = 0; c < W_COLS; ++c) {
        acc[b][c] = 0.0f;
      }
    }
#pragma unroll 4
    for (int k = 0; k < N_RBF; ++k) {
      float vs[2 * B_EDGES];
#pragma unroll
      for (int ch = 0; ch < B_EDGES / 2; ++ch) {
        const float4 f = wh_f4[ch * N_RBF + k];
        vs[ch * 4 + 0] = f.x;
        vs[ch * 4 + 1] = f.y;
        vs[ch * 4 + 2] = f.z;
        vs[ch * 4 + 3] = f.w;
      }
      float wv[W_COLS];
      if constexpr (W_COLS == 4) {
        const float4 wf = sw0_f4[k * WARP_SIZE + lane];
        wv[0] = wf.x;
        wv[1] = wf.y;
        wv[2] = wf.z;
        wv[3] = wf.w;
      } else {
        const float2 wf = sw0_f2[k * WARP_SIZE + lane];
        wv[0] = wf.x;
        wv[1] = wf.y;
      }
#pragma unroll
      for (int b = 0; b < 2 * B_EDGES; ++b) {
#pragma unroll
        for (int c = 0; c < W_COLS; ++c) {
          acc[b][c] += vs[b] * wv[c];
        }
      }
    }

    tile.store_gate(acc);

    // Step 3: Dual Layer 2 ([2*B_EDGES, H] @ [H, 2H]) over permuted rows.
#pragma unroll
    for (int b = 0; b < 2 * B_EDGES; ++b) {
#pragma unroll
      for (int c = 0; c < W_COLS; ++c) {
        acc[b][c] = 0.0f;
      }
    }
#pragma unroll UNROLL_L2
    for (int slot = 0; slot < H; ++slot) {
      float vs[2 * B_EDGES];
#pragma unroll
      for (int ch = 0; ch < B_EDGES / 2; ++ch) {
        const float4 f = wh_f4[ch * H + slot];
        vs[ch * 4 + 0] = f.x;
        vs[ch * 4 + 1] = f.y;
        vs[ch * 4 + 2] = f.z;
        vs[ch * 4 + 3] = f.w;
      }
      float wv[W_COLS];
      if constexpr (W_COLS == 4) {
        const float4 wf = sw1_f4[slot * WARP_SIZE + lane];
        wv[0] = wf.x;
        wv[1] = wf.y;
        wv[2] = wf.z;
        wv[3] = wf.w;
      } else {
        const float2 wf = sw1_f2[slot * WARP_SIZE + lane];
        wv[0] = wf.x;
        wv[1] = wf.y;
      }
#pragma unroll
      for (int b = 0; b < 2 * B_EDGES; ++b) {
#pragma unroll
        for (int c = 0; c < W_COLS; ++c) {
          acc[b][c] += vs[b] * wv[c];
        }
      }
    }

    tile.store_gate(acc);

    // Step 4: Project values and directional slopes.

    // Each lane computes two consecutive edges in one output channel.
    const auto& br = pack.br[blockIdx.y];
    const int cols = channel_group(br.c_out);
    const int col = lane % cols;
    for (int p = lane / cols; p < B_EDGES / 2; p += WARP_SIZE / cols) {
      if (col < br.c_out) {
        float4 y = make_float4(0, 0, 0, 0);
#pragma unroll 4
        for (int j = 0; j < H; ++j) {
          const float4 h = wh_f4[p * H + j];
          const float w = tile.down[j * br.c_out + col];
          y.x += h.x * w;
          y.y += h.y * w;
          y.z += h.z * w;
          y.w += h.w * w;
        }
        const int64_t e = e_base + 2 * p;
        const int64_t out = e * br.c_out + col;
        if (e < E) {
          br.value[out] = y.x;
          br.slope[out] = y.z;
        }
        if (e + 1 < E) {
          br.value[out + br.c_out] = y.y;
          br.slope[out + br.c_out] = y.w;
        }
      }
    }

    __syncwarp();
  }
}

__device__ __forceinline__ float4 load_basis(const WeightVjp& br,
                                             const float* centers,
                                             int64_t first,
                                             int64_t edges) {
  const int lane = threadIdx.x & 31;
  const float x = lane < 8 && first + lane < edges ? br.x[first + lane] : 0.f;
  const float center = centers[lane & 15];
  float values[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int index = (lane >> 4) * 4 + i;
    const float input = __shfl_sync(FULL_MASK, x, index);
    values[i] =
        first + index < edges ? gaussian(input, center, br.coeff).x : 0.f;
  }
  return make_float4(values[0], values[1], values[2], values[3]);
}

template <int C_OUT>
__global__ void __launch_bounds__(128, 3)
    weights_32_fp32_kernel(WeightGradients pack, int64_t E) {
  constexpr int H = 32;
  using G = GradientTile<H, C_OUT, false>;
  constexpr int N_G4 = G::groups;
  constexpr int T_E = G::rows;
  constexpr int W0_STRIDE = G::stride;
  constexpr int W1_STRIDE = G::stride;
  constexpr int W1_F4 = W1_STRIDE / 4;
  constexpr int W2_STRIDE = G::output_stride;
  constexpr int ROWS_W0 = N_RBF / G::warps;
  constexpr int ROWS_W1 = H / G::warps;
  constexpr int ROWS_W2 = H / G::warps;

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

    // Keep the Gaussian basis until the first weight reduction.
    if (e_base < E) {
      tile.rbf[(g0 + half) * N_RBF + lane16] =
          load_basis(pack.br[blockIdx.y], tile.center, e_base, E);
    }
    __syncwarp();

    // Compute the first hidden layer.
    float4 dg1_0, dv1_0, dg1_1, dv1_1;
    if (e_base < E) {
      float4 g_0 = make_float4(0, 0, 0, 0), g_1 = make_float4(0, 0, 0, 0);
      float4 v_0 = make_float4(0, 0, 0, 0), v_1 = make_float4(0, 0, 0, 0);
#pragma unroll 4
      for (int k = 0; k < N_RBF; ++k) {
        const float4 b0 = tile.rbf[g0 * N_RBF + k];
        const float4 b1 = tile.rbf[g1 * N_RBF + k];
        const float wg = tile.up[k * W0_STRIDE + lane];
        const float wv = tile.up[k * W0_STRIDE + H + lane];
        g_0.x += b0.x * wg;
        g_0.y += b0.y * wg;
        g_0.z += b0.z * wg;
        g_0.w += b0.w * wg;
        g_1.x += b1.x * wg;
        g_1.y += b1.y * wg;
        g_1.z += b1.z * wg;
        g_1.w += b1.w * wg;
        v_0.x += b0.x * wv;
        v_0.y += b0.y * wv;
        v_0.z += b0.z * wv;
        v_0.w += b0.w * wv;
        v_1.x += b1.x * wv;
        v_1.y += b1.y * wv;
        v_1.z += b1.z * wv;
        v_1.w += b1.w * wv;
      }
      tile.h1[g0 * H + lane] = swiglu_d01_f4(g_0, v_0, dg1_0, dv1_0);
      tile.h1[g1 * H + lane] = swiglu_d01_f4(g_1, v_1, dg1_1, dv1_1);
    }
    __syncwarp();

    // Project the second layer and load its output adjoints.
    float4 dg2_0, dv2_0, dg2_1, dv2_1;
    if (e_base < E) {
      float4 g_0 = make_float4(0, 0, 0, 0), g_1 = make_float4(0, 0, 0, 0);
      float4 v_0 = make_float4(0, 0, 0, 0), v_1 = make_float4(0, 0, 0, 0);
#pragma unroll 8
      for (int i = 0; i < H; ++i) {
        const float4 h0 = tile.h1[g0 * H + i];
        const float4 h1 = tile.h1[g1 * H + i];
        const float wg = tile.hidden[i * W1_STRIDE + lane];
        const float wv = tile.hidden[i * W1_STRIDE + H + lane];
        g_0.x += h0.x * wg;
        g_0.y += h0.y * wg;
        g_0.z += h0.z * wg;
        g_0.w += h0.w * wg;
        g_1.x += h1.x * wg;
        g_1.y += h1.y * wg;
        g_1.z += h1.z * wg;
        g_1.w += h1.w * wg;
        v_0.x += h0.x * wv;
        v_0.y += h0.y * wv;
        v_0.z += h0.z * wv;
        v_0.w += h0.w * wv;
        v_1.x += h1.x * wv;
        v_1.y += h1.y * wv;
        v_1.z += h1.z * wv;
        v_1.w += h1.w * wv;
      }
      tile.h2[g0 * H + lane] = swiglu_d01_f4(g_0, v_0, dg2_0, dv2_0);
      tile.h2[g1 * H + lane] = swiglu_d01_f4(g_1, v_1, dg2_1, dv2_1);

      if (lane16 < C_OUT) {
        const float* __restrict__ gy = pack.br[blockIdx.y].value_grad;
        float gyv[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          const int64_t e = e_base + half * 4 + m;
          gyv[m] = (e < E) ? gy[e * C_OUT + lane16] : 0.0f;
        }
        tile.gy[(g0 + half) * C_OUT + lane16] =
            make_float4(gyv[0], gyv[1], gyv[2], gyv[3]);
      }
    }
    __syncthreads();

    // Finish the output contraction before reusing both planes.
    if (lane < C_OUT) {
      const int row_base = warp_id * ROWS_W2;
      reduce_groups<N_G4>(full_tile, valid_g4, [&](int g) {
        const float4 gy = tile.gy[g * C_OUT + lane];
#pragma unroll
        for (int r = 0; r < ROWS_W2; ++r) {
          const float4 h = tile.h2[g * H + row_base + r];
          acc_w2[r] += h.x * gy.x + h.y * gy.y + h.z * gy.z + h.w * gy.w;
        }
      });
    }

    float4 hb2_0 = make_float4(0, 0, 0, 0), hb2_1 = make_float4(0, 0, 0, 0);
    if (e_base < E) {
#pragma unroll
      for (int c = 0; c < C_OUT; ++c) {
        const float4 gy0 = tile.gy[g0 * C_OUT + c];
        const float4 gy1 = tile.gy[g1 * C_OUT + c];
        const float w = tile.down[lane * W2_STRIDE + c];
        hb2_0.x += gy0.x * w;
        hb2_0.y += gy0.y * w;
        hb2_0.z += gy0.z * w;
        hb2_0.w += gy0.w * w;
        hb2_1.x += gy1.x * w;
        hb2_1.y += gy1.y * w;
        hb2_1.z += gy1.z * w;
        hb2_1.w += gy1.w * w;
      }
    }
    __syncthreads();

    // The second gate adjoint replaces the output projection.
    if (e_base < E) {
      tile.gv[g0 * (2 * H) + lane] = mul4(hb2_0, dg2_0);
      tile.gv[g1 * (2 * H) + lane] = mul4(hb2_1, dg2_1);
      tile.gv[g0 * (2 * H) + H + lane] = mul4(hb2_0, dv2_0);
      tile.gv[g1 * (2 * H) + H + lane] = mul4(hb2_1, dv2_1);
    }
    __syncthreads();

    // Propagate layer 2 adjoints and accumulate dW1 in 8-by-2 tiles.
    float4 hb1_0 = make_float4(0, 0, 0, 0), hb1_1 = make_float4(0, 0, 0, 0);
    if (e_base < E) {
#pragma unroll 8
      for (int j4 = 0; j4 < 16; ++j4) {
        const int j = j4 * 4;
        const float4 g0a = tile.gv[g0 * (2 * H) + j + 0];
        const float4 g0b = tile.gv[g0 * (2 * H) + j + 1];
        const float4 g0c = tile.gv[g0 * (2 * H) + j + 2];
        const float4 g0d = tile.gv[g0 * (2 * H) + j + 3];
        const float4 g1a = tile.gv[g1 * (2 * H) + j + 0];
        const float4 g1b = tile.gv[g1 * (2 * H) + j + 1];
        const float4 g1c = tile.gv[g1 * (2 * H) + j + 2];
        const float4 g1d = tile.gv[g1 * (2 * H) + j + 3];
        const float4 w = sw1_f4[lane * W1_F4 + j4];
        hb1_0.x += g0a.x * w.x + g0b.x * w.y + g0c.x * w.z + g0d.x * w.w;
        hb1_0.y += g0a.y * w.x + g0b.y * w.y + g0c.y * w.z + g0d.y * w.w;
        hb1_0.z += g0a.z * w.x + g0b.z * w.y + g0c.z * w.z + g0d.z * w.w;
        hb1_0.w += g0a.w * w.x + g0b.w * w.y + g0c.w * w.z + g0d.w * w.w;
        hb1_1.x += g1a.x * w.x + g1b.x * w.y + g1c.x * w.z + g1d.x * w.w;
        hb1_1.y += g1a.y * w.x + g1b.y * w.y + g1c.y * w.z + g1d.y * w.w;
        hb1_1.z += g1a.z * w.x + g1b.z * w.y + g1c.z * w.z + g1d.z * w.w;
        hb1_1.w += g1a.w * w.x + g1b.w * w.y + g1c.w * w.z + g1d.w * w.w;
      }
    }

    {
      const int row_base = warp_id * ROWS_W1;
      if (full_tile) {
        float4 gv0 = tile.gv[0 * (2 * H) + lane];
        float4 gv1 = tile.gv[0 * (2 * H) + 32 + lane];
#pragma unroll 2
        for (int g = 0; g < N_G4; ++g) {
          float4 n0v = gv0, n1v = gv1;
          if (g + 1 < N_G4) {
            n0v = tile.gv[(g + 1) * (2 * H) + lane];
            n1v = tile.gv[(g + 1) * (2 * H) + 32 + lane];
          }
#pragma unroll
          for (int r = 0; r < ROWS_W1; ++r) {
            const float4 h1r = tile.h1[g * H + row_base + r];
            acc_w1[r][0] +=
                h1r.x * gv0.x + h1r.y * gv0.y + h1r.z * gv0.z + h1r.w * gv0.w;
            acc_w1[r][1] +=
                h1r.x * gv1.x + h1r.y * gv1.y + h1r.z * gv1.z + h1r.w * gv1.w;
          }
          gv0 = n0v;
          gv1 = n1v;
        }
      } else {
        for (int g = 0; g < valid_g4; ++g) {
          const float4 gv0 = tile.gv[g * (2 * H) + lane];
          const float4 gv1 = tile.gv[g * (2 * H) + 32 + lane];
#pragma unroll
          for (int r = 0; r < ROWS_W1; ++r) {
            const float4 h1r = tile.h1[g * H + row_base + r];
            acc_w1[r][0] +=
                h1r.x * gv0.x + h1r.y * gv0.y + h1r.z * gv0.z + h1r.w * gv0.w;
            acc_w1[r][1] +=
                h1r.x * gv1.x + h1r.y * gv1.y + h1r.z * gv1.z + h1r.w * gv1.w;
          }
        }
      }
    }
    __syncthreads();

    // The first gate adjoint shares storage with the second.
    if (e_base < E) {
      tile.gv[g0 * (2 * H) + lane] = mul4(hb1_0, dg1_0);
      tile.gv[g1 * (2 * H) + lane] = mul4(hb1_1, dg1_1);
      tile.gv[g0 * (2 * H) + H + lane] = mul4(hb1_0, dv1_0);
      tile.gv[g1 * (2 * H) + H + lane] = mul4(hb1_1, dv1_1);
    }
    __syncthreads();

    // Accumulate dW0 (R=4, C=2).
    {
      const int row_base = warp_id * ROWS_W0;
      if (full_tile) {
        float4 gv0 = tile.gv[0 * (2 * H) + lane];
        float4 gv1 = tile.gv[0 * (2 * H) + 32 + lane];
#pragma unroll 2
        for (int g = 0; g < N_G4; ++g) {
          float4 n0v = gv0, n1v = gv1;
          if (g + 1 < N_G4) {
            n0v = tile.gv[(g + 1) * (2 * H) + lane];
            n1v = tile.gv[(g + 1) * (2 * H) + 32 + lane];
          }
#pragma unroll
          for (int r = 0; r < ROWS_W0; ++r) {
            const float4 br = tile.rbf[g * N_RBF + row_base + r];
            acc_w0[r][0] +=
                br.x * gv0.x + br.y * gv0.y + br.z * gv0.z + br.w * gv0.w;
            acc_w0[r][1] +=
                br.x * gv1.x + br.y * gv1.y + br.z * gv1.z + br.w * gv1.w;
          }
          gv0 = n0v;
          gv1 = n1v;
        }
      } else {
        for (int g = 0; g < valid_g4; ++g) {
          const float4 gv0 = tile.gv[g * (2 * H) + lane];
          const float4 gv1 = tile.gv[g * (2 * H) + 32 + lane];
#pragma unroll
          for (int r = 0; r < ROWS_W0; ++r) {
            const float4 br = tile.rbf[g * N_RBF + row_base + r];
            acc_w0[r][0] +=
                br.x * gv0.x + br.y * gv0.y + br.z * gv0.z + br.w * gv0.w;
            acc_w0[r][1] +=
                br.x * gv1.x + br.y * gv1.y + br.z * gv1.z + br.w * gv1.w;
          }
        }
      }
    }
    __syncthreads();
  }

  const auto& out = pack.br[blockIdx.y];
  accumulate_weights<H, C_OUT, false>(out.dw0, out.dw1, out.dw2, acc_w0, acc_w1,
                                      acc_w2);
}

template <int C_OUT>
__global__ void __launch_bounds__(256, 1)
    weights_64_fp32_kernel(WeightGradients pack, int64_t E) {
  constexpr int H = 64;
  using G = GradientTile<H, C_OUT, false>;
  constexpr int N_G4 = G::groups;
  constexpr int T_E = G::rows;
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
    const int valid_g4 = (valid_te + 3) >> 2;
    const bool full_tile = (valid_te == T_E);
    const int64_t e_base = tile_base + warp_id * 8;

    // Each warp owns one disjoint slice of the hidden plane.
    if (e_base < E) {
      tile.h2[(g0 + half) * H + lane16] =
          load_basis(pack.br[blockIdx.y], tile.center, e_base, E);
    }
    __syncwarp();

    // Pipeline two first-layer neurons per lane.
    float4 dg1_m[2][2], dv1_m[2][2];
    if (e_base < E) {
      float4 g_00 = make_float4(0, 0, 0, 0), g_01 = make_float4(0, 0, 0, 0);
      float4 g_10 = make_float4(0, 0, 0, 0), g_11 = make_float4(0, 0, 0, 0);
      float4 v_00 = make_float4(0, 0, 0, 0), v_01 = make_float4(0, 0, 0, 0);
      float4 v_10 = make_float4(0, 0, 0, 0), v_11 = make_float4(0, 0, 0, 0);
      float4 b0 = tile.h2[g0 * H + 0], b1 = tile.h2[g1 * H + 0];
      float wg0 = tile.up[0 * W0_STRIDE + n0],
            wg1 = tile.up[0 * W0_STRIDE + n1];
      float wv0 = tile.up[0 * W0_STRIDE + H + n0],
            wv1 = tile.up[0 * W0_STRIDE + H + n1];
#pragma unroll 2
      for (int k = 0; k < N_RBF; ++k) {
        float4 nb0 = b0, nb1 = b1;
        float nwg0 = wg0, nwg1 = wg1, nwv0 = wv0, nwv1 = wv1;
        if (k + 1 < N_RBF) {
          nb0 = tile.h2[g0 * H + k + 1];
          nb1 = tile.h2[g1 * H + k + 1];
          nwg0 = tile.up[(k + 1) * W0_STRIDE + n0];
          nwg1 = tile.up[(k + 1) * W0_STRIDE + n1];
          nwv0 = tile.up[(k + 1) * W0_STRIDE + H + n0];
          nwv1 = tile.up[(k + 1) * W0_STRIDE + H + n1];
        }
        g_00.x += b0.x * wg0;
        g_00.y += b0.y * wg0;
        g_00.z += b0.z * wg0;
        g_00.w += b0.w * wg0;
        g_01.x += b1.x * wg0;
        g_01.y += b1.y * wg0;
        g_01.z += b1.z * wg0;
        g_01.w += b1.w * wg0;
        g_10.x += b0.x * wg1;
        g_10.y += b0.y * wg1;
        g_10.z += b0.z * wg1;
        g_10.w += b0.w * wg1;
        g_11.x += b1.x * wg1;
        g_11.y += b1.y * wg1;
        g_11.z += b1.z * wg1;
        g_11.w += b1.w * wg1;
        v_00.x += b0.x * wv0;
        v_00.y += b0.y * wv0;
        v_00.z += b0.z * wv0;
        v_00.w += b0.w * wv0;
        v_01.x += b1.x * wv0;
        v_01.y += b1.y * wv0;
        v_01.z += b1.z * wv0;
        v_01.w += b1.w * wv0;
        v_10.x += b0.x * wv1;
        v_10.y += b0.y * wv1;
        v_10.z += b0.z * wv1;
        v_10.w += b0.w * wv1;
        v_11.x += b1.x * wv1;
        v_11.y += b1.y * wv1;
        v_11.z += b1.z * wv1;
        v_11.w += b1.w * wv1;
        b0 = nb0;
        b1 = nb1;
        wg0 = nwg0;
        wg1 = nwg1;
        wv0 = nwv0;
        wv1 = nwv1;
      }
      tile.h1[g0 * H + n0] =
          swiglu_d01_f4(g_00, v_00, dg1_m[0][0], dv1_m[0][0]);
      tile.h1[g1 * H + n0] =
          swiglu_d01_f4(g_01, v_01, dg1_m[0][1], dv1_m[0][1]);
      tile.h1[g0 * H + n1] =
          swiglu_d01_f4(g_10, v_10, dg1_m[1][0], dv1_m[1][0]);
      tile.h1[g1 * H + n1] =
          swiglu_d01_f4(g_11, v_11, dg1_m[1][1], dv1_m[1][1]);
    }
    __syncwarp();

    // Pipeline the second projection and load its output adjoints.
    float4 dg2_m[2][2], dv2_m[2][2];
    if (e_base < E) {
      float4 g_00 = make_float4(0, 0, 0, 0), g_01 = make_float4(0, 0, 0, 0);
      float4 g_10 = make_float4(0, 0, 0, 0), g_11 = make_float4(0, 0, 0, 0);
      float4 v_00 = make_float4(0, 0, 0, 0), v_01 = make_float4(0, 0, 0, 0);
      float4 v_10 = make_float4(0, 0, 0, 0), v_11 = make_float4(0, 0, 0, 0);
      float4 h0 = tile.h1[g0 * H + 0], h1 = tile.h1[g1 * H + 0];
      float wg0 = tile.hidden[0 * W1_STRIDE + n0],
            wg1 = tile.hidden[0 * W1_STRIDE + n1];
      float wv0 = tile.hidden[0 * W1_STRIDE + H + n0],
            wv1 = tile.hidden[0 * W1_STRIDE + H + n1];
#pragma unroll 8
      for (int i = 0; i < H; ++i) {
        float4 nh0 = h0, nh1 = h1;
        float nwg0 = wg0, nwg1 = wg1, nwv0 = wv0, nwv1 = wv1;
        if (i + 1 < H) {
          nh0 = tile.h1[g0 * H + i + 1];
          nh1 = tile.h1[g1 * H + i + 1];
          nwg0 = tile.hidden[(i + 1) * W1_STRIDE + n0];
          nwg1 = tile.hidden[(i + 1) * W1_STRIDE + n1];
          nwv0 = tile.hidden[(i + 1) * W1_STRIDE + H + n0];
          nwv1 = tile.hidden[(i + 1) * W1_STRIDE + H + n1];
        }
        g_00.x += h0.x * wg0;
        g_00.y += h0.y * wg0;
        g_00.z += h0.z * wg0;
        g_00.w += h0.w * wg0;
        g_01.x += h1.x * wg0;
        g_01.y += h1.y * wg0;
        g_01.z += h1.z * wg0;
        g_01.w += h1.w * wg0;
        g_10.x += h0.x * wg1;
        g_10.y += h0.y * wg1;
        g_10.z += h0.z * wg1;
        g_10.w += h0.w * wg1;
        g_11.x += h1.x * wg1;
        g_11.y += h1.y * wg1;
        g_11.z += h1.z * wg1;
        g_11.w += h1.w * wg1;
        v_00.x += h0.x * wv0;
        v_00.y += h0.y * wv0;
        v_00.z += h0.z * wv0;
        v_00.w += h0.w * wv0;
        v_01.x += h1.x * wv0;
        v_01.y += h1.y * wv0;
        v_01.z += h1.z * wv0;
        v_01.w += h1.w * wv0;
        v_10.x += h0.x * wv1;
        v_10.y += h0.y * wv1;
        v_10.z += h0.z * wv1;
        v_10.w += h0.w * wv1;
        v_11.x += h1.x * wv1;
        v_11.y += h1.y * wv1;
        v_11.z += h1.z * wv1;
        v_11.w += h1.w * wv1;
        h0 = nh0;
        h1 = nh1;
        wg0 = nwg0;
        wg1 = nwg1;
        wv0 = nwv0;
        wv1 = nwv1;
      }
      tile.h2[g0 * H + n0] =
          swiglu_d01_f4(g_00, v_00, dg2_m[0][0], dv2_m[0][0]);
      tile.h2[g1 * H + n0] =
          swiglu_d01_f4(g_01, v_01, dg2_m[0][1], dv2_m[0][1]);
      tile.h2[g0 * H + n1] =
          swiglu_d01_f4(g_10, v_10, dg2_m[1][0], dv2_m[1][0]);
      tile.h2[g1 * H + n1] =
          swiglu_d01_f4(g_11, v_11, dg2_m[1][1], dv2_m[1][1]);

      const float* __restrict__ gy = pack.br[blockIdx.y].value_grad;
      if constexpr (C_OUT <= 16) {
        if (lane16 < C_OUT) {
          float gyv[4];
#pragma unroll
          for (int m = 0; m < 4; ++m) {
            const int64_t e = e_base + half * 4 + m;
            gyv[m] = (e < E) ? gy[e * C_OUT + lane16] : 0.0f;
          }
          tile.gy[(g0 + half) * C_OUT + lane16] =
              make_float4(gyv[0], gyv[1], gyv[2], gyv[3]);
        }
      } else {
        if (lane < C_OUT) {
          float gy0[4], gy1[4];
#pragma unroll
          for (int m = 0; m < 4; ++m) {
            const int64_t e0 = e_base + m;
            const int64_t e1 = e_base + 4 + m;
            gy0[m] = (e0 < E) ? gy[e0 * C_OUT + lane] : 0.0f;
            gy1[m] = (e1 < E) ? gy[e1 * C_OUT + lane] : 0.0f;
          }
          tile.gy[g0 * C_OUT + lane] =
              make_float4(gy0[0], gy0[1], gy0[2], gy0[3]);
          tile.gy[g1 * C_OUT + lane] =
              make_float4(gy1[0], gy1[1], gy1[2], gy1[3]);
        }
      }
    }
    __syncthreads();

    // Accumulate dW2 and hbar2. Up to 16 channels use a two-way split.
    if constexpr (C_OUT <= 16) {
      if (lane16 < C_OUT) {
        const int row_base = warp_id * 8;
        if (full_tile) {
          float4 gy4 = tile.gy[(half * 8) * C_OUT + lane16];
#pragma unroll 2
          for (int k = 0; k < 8; ++k) {
            const int g = half * 8 + k;
            float4 ngy = gy4;
            if (k + 1 < 8) {
              ngy = tile.gy[(g + 1) * C_OUT + lane16];
            }
#pragma unroll
            for (int r = 0; r < 8; ++r) {
              const float4 h2r = tile.h2[g * H + row_base + r];
              acc_w2[r] +=
                  h2r.x * gy4.x + h2r.y * gy4.y + h2r.z * gy4.z + h2r.w * gy4.w;
            }
            gy4 = ngy;
          }
        } else {
          for (int g = half; g < valid_g4; g += 2) {
            const float4 gy4 = tile.gy[g * C_OUT + lane16];
#pragma unroll
            for (int r = 0; r < 8; ++r) {
              const float4 h2r = tile.h2[g * H + row_base + r];
              acc_w2[r] +=
                  h2r.x * gy4.x + h2r.y * gy4.y + h2r.z * gy4.z + h2r.w * gy4.w;
            }
          }
        }
      }
    } else {
      if (lane < C_OUT) {
        const int row_base = warp_id * 8;
        if (full_tile) {
          float4 gy4 = tile.gy[0 * C_OUT + lane];
#pragma unroll 2
          for (int g = 0; g < N_G4; ++g) {
            float4 ngy = gy4;
            if (g + 1 < N_G4) {
              ngy = tile.gy[(g + 1) * C_OUT + lane];
            }
#pragma unroll
            for (int r = 0; r < 8; ++r) {
              const float4 h2r = tile.h2[g * H + row_base + r];
              acc_w2[r] +=
                  h2r.x * gy4.x + h2r.y * gy4.y + h2r.z * gy4.z + h2r.w * gy4.w;
            }
            gy4 = ngy;
          }
        } else {
          for (int g = 0; g < valid_g4; ++g) {
            const float4 gy4 = tile.gy[g * C_OUT + lane];
#pragma unroll
            for (int r = 0; r < 8; ++r) {
              const float4 h2r = tile.h2[g * H + row_base + r];
              acc_w2[r] +=
                  h2r.x * gy4.x + h2r.y * gy4.y + h2r.z * gy4.z + h2r.w * gy4.w;
            }
          }
        }
      }
    }

    float4 hb2_00 = make_float4(0, 0, 0, 0), hb2_01 = make_float4(0, 0, 0, 0);
    float4 hb2_10 = make_float4(0, 0, 0, 0), hb2_11 = make_float4(0, 0, 0, 0);
    if (e_base < E) {
#pragma unroll 2
      for (int c = 0; c < C_OUT; ++c) {
        const float4 gy0 = tile.gy[g0 * C_OUT + c];
        const float4 gy1 = tile.gy[g1 * C_OUT + c];
        const float w0 = tile.down[n0 * W2_STRIDE + c];
        const float w1 = tile.down[n1 * W2_STRIDE + c];
        hb2_00.x += gy0.x * w0;
        hb2_00.y += gy0.y * w0;
        hb2_00.z += gy0.z * w0;
        hb2_00.w += gy0.w * w0;
        hb2_01.x += gy1.x * w0;
        hb2_01.y += gy1.y * w0;
        hb2_01.z += gy1.z * w0;
        hb2_01.w += gy1.w * w0;
        hb2_10.x += gy0.x * w1;
        hb2_10.y += gy0.y * w1;
        hb2_10.z += gy0.z * w1;
        hb2_10.w += gy0.w * w1;
        hb2_11.x += gy1.x * w1;
        hb2_11.y += gy1.y * w1;
        hb2_11.z += gy1.z * w1;
        hb2_11.w += gy1.w * w1;
      }
    }
    __syncthreads();

    // The second gate adjoint replaces the output projection.
    if (e_base < E) {
      tile.gv[g0 * (2 * H) + n0] = mul4(hb2_00, dg2_m[0][0]);
      tile.gv[g1 * (2 * H) + n0] = mul4(hb2_01, dg2_m[0][1]);
      tile.gv[g0 * (2 * H) + n1] = mul4(hb2_10, dg2_m[1][0]);
      tile.gv[g1 * (2 * H) + n1] = mul4(hb2_11, dg2_m[1][1]);
      tile.gv[g0 * (2 * H) + H + n0] = mul4(hb2_00, dv2_m[0][0]);
      tile.gv[g1 * (2 * H) + H + n0] = mul4(hb2_01, dv2_m[0][1]);
      tile.gv[g0 * (2 * H) + H + n1] = mul4(hb2_10, dv2_m[1][0]);
      tile.gv[g1 * (2 * H) + H + n1] = mul4(hb2_11, dv2_m[1][1]);
    }
    __syncthreads();

    // Interleave the two second-layer gradients using float4 weight loads.
    float4 hb1_00 = make_float4(0, 0, 0, 0), hb1_01 = make_float4(0, 0, 0, 0);
    float4 hb1_10 = make_float4(0, 0, 0, 0), hb1_11 = make_float4(0, 0, 0, 0);
    if (e_base < E) {
      float4 g0a = tile.gv[g0 * (2 * H) + 0], g0b = tile.gv[g0 * (2 * H) + 1];
      float4 g0c = tile.gv[g0 * (2 * H) + 2], g0d = tile.gv[g0 * (2 * H) + 3];
      float4 w0 = sw1_f4[n0 * W1_F4 + 0], w1 = sw1_f4[n1 * W1_F4 + 0];
#pragma unroll 8
      for (int j4 = 0; j4 < 32; ++j4) {
        const int j = j4 * 4;
        const float4 g1a = tile.gv[g1 * (2 * H) + j + 0];
        const float4 g1b = tile.gv[g1 * (2 * H) + j + 1];
        const float4 g1c = tile.gv[g1 * (2 * H) + j + 2];
        const float4 g1d = tile.gv[g1 * (2 * H) + j + 3];
        hb1_00.x += g0a.x * w0.x + g0b.x * w0.y + g0c.x * w0.z + g0d.x * w0.w;
        hb1_00.y += g0a.y * w0.x + g0b.y * w0.y + g0c.y * w0.z + g0d.y * w0.w;
        hb1_00.z += g0a.z * w0.x + g0b.z * w0.y + g0c.z * w0.z + g0d.z * w0.w;
        hb1_00.w += g0a.w * w0.x + g0b.w * w0.y + g0c.w * w0.z + g0d.w * w0.w;
        hb1_10.x += g0a.x * w1.x + g0b.x * w1.y + g0c.x * w1.z + g0d.x * w1.w;
        hb1_10.y += g0a.y * w1.x + g0b.y * w1.y + g0c.y * w1.z + g0d.y * w1.w;
        hb1_10.z += g0a.z * w1.x + g0b.z * w1.y + g0c.z * w1.z + g0d.z * w1.w;
        hb1_10.w += g0a.w * w1.x + g0b.w * w1.y + g0c.w * w1.z + g0d.w * w1.w;
        float4 nw0 = w0, nw1 = w1;
        if (j4 + 1 < 32) {
          const int nj = (j4 + 1) * 4;
          g0a = tile.gv[g0 * (2 * H) + nj + 0];
          g0b = tile.gv[g0 * (2 * H) + nj + 1];
          g0c = tile.gv[g0 * (2 * H) + nj + 2];
          g0d = tile.gv[g0 * (2 * H) + nj + 3];
          nw0 = sw1_f4[n0 * W1_F4 + j4 + 1];
          nw1 = sw1_f4[n1 * W1_F4 + j4 + 1];
        }
        hb1_01.x += g1a.x * w0.x + g1b.x * w0.y + g1c.x * w0.z + g1d.x * w0.w;
        hb1_01.y += g1a.y * w0.x + g1b.y * w0.y + g1c.y * w0.z + g1d.y * w0.w;
        hb1_01.z += g1a.z * w0.x + g1b.z * w0.y + g1c.z * w0.z + g1d.z * w0.w;
        hb1_01.w += g1a.w * w0.x + g1b.w * w0.y + g1c.w * w0.z + g1d.w * w0.w;
        hb1_11.x += g1a.x * w1.x + g1b.x * w1.y + g1c.x * w1.z + g1d.x * w1.w;
        hb1_11.y += g1a.y * w1.x + g1b.y * w1.y + g1c.y * w1.z + g1d.y * w1.w;
        hb1_11.z += g1a.z * w1.x + g1b.z * w1.y + g1c.z * w1.z + g1d.z * w1.w;
        hb1_11.w += g1a.w * w1.x + g1b.w * w1.y + g1c.w * w1.z + g1d.w * w1.w;
        w0 = nw0;
        w1 = nw1;
      }
    }

    // Pipeline the columns of an 8-by-4 tile of dW1.
    {
      const int row_base = warp_id * 8;
      if (full_tile) {
        float4 gv_cur = tile.gv[0 * (2 * H) + lane];
#pragma unroll 2
        for (int g = 0; g < N_G4; ++g) {
          float4 hr[8];
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            hr[r] = tile.h1[g * H + row_base + r];
          }
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            float4 gv_nxt = gv_cur;
            if (c + 1 < 4) {
              gv_nxt = tile.gv[g * (2 * H) + (c + 1) * WARP_SIZE + lane];
            } else if (g + 1 < N_G4) {
              gv_nxt = tile.gv[(g + 1) * (2 * H) + lane];
            }
#pragma unroll
            for (int r = 0; r < 8; ++r) {
              acc_w1[r][c] += hr[r].x * gv_cur.x + hr[r].y * gv_cur.y +
                              hr[r].z * gv_cur.z + hr[r].w * gv_cur.w;
            }
            gv_cur = gv_nxt;
          }
        }
      } else {
        for (int g = 0; g < valid_g4; ++g) {
          float4 hr[8];
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            hr[r] = tile.h1[g * H + row_base + r];
          }
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const float4 gv = tile.gv[g * (2 * H) + c * WARP_SIZE + lane];
#pragma unroll
            for (int r = 0; r < 8; ++r) {
              acc_w1[r][c] += hr[r].x * gv.x + hr[r].y * gv.y + hr[r].z * gv.z +
                              hr[r].w * gv.w;
            }
          }
        }
      }
    }
    __syncthreads();

    // Recompute the Gaussian basis in the expired first hidden plane.
    if (e_base < E) {
      tile.rbf[(g0 + half) * N_RBF + lane16] =
          load_basis(pack.br[blockIdx.y], tile.center, e_base, E);

      tile.gv[g0 * (2 * H) + n0] = mul4(hb1_00, dg1_m[0][0]);
      tile.gv[g1 * (2 * H) + n0] = mul4(hb1_01, dg1_m[0][1]);
      tile.gv[g0 * (2 * H) + n1] = mul4(hb1_10, dg1_m[1][0]);
      tile.gv[g1 * (2 * H) + n1] = mul4(hb1_11, dg1_m[1][1]);
      tile.gv[g0 * (2 * H) + H + n0] = mul4(hb1_00, dv1_m[0][0]);
      tile.gv[g1 * (2 * H) + H + n0] = mul4(hb1_01, dv1_m[0][1]);
      tile.gv[g0 * (2 * H) + H + n1] = mul4(hb1_10, dv1_m[1][0]);
      tile.gv[g1 * (2 * H) + H + n1] = mul4(hb1_11, dv1_m[1][1]);
    }
    __syncthreads();

    // Pipelined dW0 (R=4, C=2).
    {
      const int row_base = (warp_id >> 1) * 4;
      const int col_base = (warp_id & 1) * 64 + lane;
      if (full_tile) {
        float4 gv0 = tile.gv[0 * (2 * H) + col_base];
        float4 gv1 = tile.gv[0 * (2 * H) + col_base + 32];
#pragma unroll 2
        for (int g = 0; g < N_G4; ++g) {
          float4 br[4];
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            br[r] = tile.rbf[g * N_RBF + row_base + r];
          }
          float4 n0v = gv0, n1v = gv1;
          if (g + 1 < N_G4) {
            n0v = tile.gv[(g + 1) * (2 * H) + col_base];
            n1v = tile.gv[(g + 1) * (2 * H) + col_base + 32];
          }
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            acc_w0[r][0] += br[r].x * gv0.x + br[r].y * gv0.y +
                            br[r].z * gv0.z + br[r].w * gv0.w;
            acc_w0[r][1] += br[r].x * gv1.x + br[r].y * gv1.y +
                            br[r].z * gv1.z + br[r].w * gv1.w;
          }
          gv0 = n0v;
          gv1 = n1v;
        }
      } else {
        for (int g = 0; g < valid_g4; ++g) {
          const float4 gv0 = tile.gv[g * (2 * H) + col_base];
          const float4 gv1 = tile.gv[g * (2 * H) + col_base + 32];
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            const float4 br = tile.rbf[g * N_RBF + row_base + r];
            acc_w0[r][0] +=
                br.x * gv0.x + br.y * gv0.y + br.z * gv0.z + br.w * gv0.w;
            acc_w0[r][1] +=
                br.x * gv1.x + br.y * gv1.y + br.z * gv1.z + br.w * gv1.w;
          }
        }
      }
    }
    __syncthreads();
  }

  const auto& out = pack.br[blockIdx.y];
  accumulate_weights<H, C_OUT, false>(out.dw0, out.dw1, out.dw2, acc_w0, acc_w1,
                                      acc_w2);
}

template <int H, bool Slopes>
void project(const Projections& pack,
             int count,
             Index rows,
             cudaStream_t stream) {
  constexpr int warps = H == 64 ? 24 : 8;
  constexpr int planes = Slopes ? 2 : 1;
  constexpr int edges = (H == 64 ? 8 : 16) / planes;
  constexpr int blocks = H == 64 ? 1 : (Slopes ? 2 : 3);
  constexpr int unroll = H == 64 ? 4 : 2;
  int width = 0;
  for (int b = 0; b < count; ++b) {
    width = std::max(width, pack.br[b].c_out);
  }
  const auto smem = ProjectionTile<H, warps, edges, Slopes>::bytes(width);
  auto kernel = [] {
    if constexpr (Slopes) {
      return radial_mlp_2l_jvp_fp32_kernel<H, warps, edges, blocks, unroll>;
    } else {
      return radial_mlp_2l_fwd_fp32_kernel<H, warps, edges, blocks, unroll>;
    }
  }();
  launch(kernel, warps * WARP_SIZE, warps * edges, smem, pack, count, rows,
         stream);
}

void weights(int width,
             const WeightGradients& pack,
             int count,
             Index rows,
             cudaStream_t stream) {
  dispatch_width(width, [&](auto channels) {
    constexpr int C = channels.value;
    constexpr int H = hidden_width(C);
    using G = GradientTile<H, C, false>;
    auto kernel = [] {
      if constexpr (H == 32) {
        return weights_32_fp32_kernel<C>;
      } else {
        return weights_64_fp32_kernel<C>;
      }
    }();
    launch(kernel, G::threads, G::rows, G::bytes, pack, count, rows, stream);
  });
}

// Branches share a projection kernel when their hidden widths match.
// Gradient kernels also specialize on the width of the output matrix.
template <bool Reverse>
void evaluate_tiles(
    Run run, const Tile* tiles, int count, Index rows, const int* pair_count) {
  using Pack = std::conditional_t<Reverse, WeightGradients, Projections>;
  Pack pack{};
  pack.pair_count = pair_count;
  int n = 0;
  for (int b = 0; b < count; ++b) {
    const auto& t = tiles[b];
    const auto& w = *t.branch;
    if constexpr (Reverse) {
      pack.br[n++] = {t.input,       w.centers,     w.up->v, w.hidden->v,
                      w.output->v,   t.value,       t.slope, t.up_grad,
                      t.hidden_grad, t.output_grad, w.coeff};
    } else {
      pack.br[n++] = {t.input, w.centers, w.up->v, w.hidden->v, w.output->v,
                      t.value, t.slope,   w.coeff, w.width()};
    }
    if (b + 1 < count && n < Pack::capacity) {
      const auto& next = *tiles[b + 1].branch;
      if (w.neurons() == next.neurons() &&
          (!Reverse || w.width() == next.width())) {
        continue;
      }
    }
    if constexpr (Reverse) {
      const auto pullback = run.dual() ? mixed_weights : weights;
      pullback(w.width(), pack, n, rows, run.stream);
    } else if (w.neurons() == 32) {
      const auto forward = t.slope ? project<32, true> : project<32, false>;
      forward(pack, n, rows, run.stream);
    } else {
      const auto forward = t.slope ? project<64, true> : project<64, false>;
      forward(pack, n, rows, run.stream);
    }
    n = 0;
  }
}

template <class S, bool Reverse>
__global__ void gaussian(Field x, const float* centers, float coeff, Field y) {
  const Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= y.size()) {
    return;
  }
  const Index e = i / N_RBF;
  const S delta = x.get<S>(e) - centers[i % N_RBF];
  if constexpr (Reverse) {
    float grad = y.g[i] * y.v[i] * (2.f * coeff * primal(delta));
#pragma unroll
    for (int j = N_RBF / 2; j; j /= 2) {
      grad += __shfl_down_sync(__activemask(), grad, j, N_RBF);
    }
    if (i % N_RBF == 0) {
      x.g[e] += grad;
    }
  } else {
    y.put(i, exp_s((delta * delta) * coeff));
  }
}

}  // namespace

void Branch::validate(int channels) const {
  dispatch_width(channels, [&](auto c) {
    constexpr int H = hidden_width(c.value);
    require(up->rows == N_RBF && up->width == 2 * H && hidden->rows == H &&
                hidden->width == 2 * H && output->rows == H && width() == c,
            "Inconsistent radial network shape");
  });
}

// Devices with a small shared-memory block limit factor the same network
// into ordinary matrix projections. The radial input is purely geometric.
bool can_fuse(const Branch* branches, int count) {
  for (int b = 0; b < count; ++b) {
    if (branches[b].neurons() == 64) {
      return current_device_caps().max_smem_optin >= 96 * 1024;
    }
  }
  return true;
}

Var factorized(Program& p, Branch w) {
  constexpr int threads = 256;
  Var x;
  {
    auto geometry = p.coordinates();
    x = p.temp(w.input->rows, N_RBF);
    p.step(x, [=](Run r) {
      dispatch(r, [&](auto value, auto backward) {
        gaussian<decltype(value), backward.value>
            <<<(x->size() + threads - 1) / threads, threads, 0, r.stream>>>(
                *w.input, w.centers, w.coeff, *x);
      });
    });
  }
  x = p.swiglu(p.exclusive(p.mm(x, w.up)));
  x = p.swiglu(p.exclusive(p.mm(x, w.hidden)));
  return p.mm(x, w.output);
}

void evaluate(
    Run run, const Tile* tiles, int count, Index rows, const int* pair_count) {
  const auto fn = run.reverse() ? evaluate_tiles<true> : evaluate_tiles<false>;
  fn(run, tiles, count, rows, pair_count);
}

}  // namespace deepmd::training::radial_mlp
