// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "activation.h"
#include "device/mma_primitives.cuh"

namespace fitting_mma {

constexpr int kTile = 16;
constexpr int kPanel = 256;  // One resident warp per 16 hidden columns.

// At the midpoint between zero and the smallest half, ties round to zero.
// Losing the leading plane also loses terms in the truncated product.
constexpr float kHalfZeroBoundary = 0x1p-25f;

template <bool Six>
__device__ __forceinline__ bool fits_operand(float x, bool descriptor) {
  // Only the first input may use a secondary plane as its leading term.
  constexpr float last = kHalfZeroBoundary * (Six ? 0x1p-22f : 0x1p-11f);
  const float a = fabsf(x);
  return a == 0.f ||
         (a > (descriptor ? last : kHalfZeroBoundary) && a <= 65504.f);
}

// Operand planes in X(t) = X0 + t X1 + t^2 X2, where t = 2^-11.
// The caller checks the admissible range before publishing a pair.
template <bool Six>
__device__ __forceinline__ void split_pair(float x,
                                           float y,
                                           __half* dst,
                                           int size) {
  const __half2 hi = __float22half2_rn(make_float2(x, y));
  const float2 a = __half22float2(hi);
  const float2 low = make_float2((x - a.x) * 0x1p11f, (y - a.y) * 0x1p11f);
  const __half2 lo = __float22half2_rn(low);
  *reinterpret_cast<__half2*>(dst) = hi;
  *reinterpret_cast<__half2*>(dst + size) = lo;
  if constexpr (Six) {
    const float2 b = __half22float2(lo);
    *reinterpret_cast<__half2*>(dst + 2 * size) = __float22half2_rn(
        make_float2((low.x - b.x) * 0x1p11f, (low.y - b.y) * 0x1p11f));
  }
}

template <bool Volta>
__device__ __forceinline__ int fragment_row(int lane) {
  return Volta ? (lane & 1) + 4 * (lane >> 4) + 8 * ((lane >> 2) & 1)
               : lane / 4;
}
template <bool Volta>
__device__ constexpr int fragment_gap() {
  return Volta ? 2 : 8;
}

template <bool Volta>
__device__ __forceinline__ int fragment_column(int lane, int warp, int n) {
  return 16 * warp + (Volta ? 8 * ((lane >> 3) & 1) + (lane & 2) + n * 4
                            : n * 8 + 2 * (lane & 3));
}

// The four lanes reducing each row follow the MMA accumulator layout.
template <bool Volta>
__device__ __forceinline__ void store_head(
    double* partial, int row, int stripes, int lane, int warp, double e) {
  e += dp_gpu::warp_shfl_xor(e, Volta ? 2 : 1);
  e += dp_gpu::warp_shfl_xor(e, Volta ? 8 : 2);
  if ((lane & (Volta ? 10 : 3)) == 0) {
    partial[row * stripes + warp] = e;
  }
}

using deepmd::activation;

// Exceptional rows and folded readout retries use the same FP32 dot product.
__device__ __forceinline__ float dot_fp32(const float* x,
                                          const float* w,
                                          int k,
                                          int weight_stride) {
  float sum = 0.f;
  for (int i = 0; i < k; ++i) {
    sum = fmaf(x[i], w[i * weight_stride], sum);
  }
  return sum;
}

// Pad the split operand by eight half-precision values per row.
__host__ __device__ constexpr int operand_stride(int columns) {
  return columns + 8;
}

__host__ __device__ constexpr int pitch(int d) { return (d + 15) / 16 * 16; }

__host__ __device__ constexpr int planes(int products) {
  return products == 6 ? 3 : 2;
}

template <bool Six>
__device__ __forceinline__ float merge(float high, float cross, float second) {
  if constexpr (Six) {
    cross = fmaf(second, 0x1p-11f, cross);
  }
  return fmaf(cross, 0x1p-11f, high);
}

// Volta reads rows 0..3 and 8..11 together. Stagger their bank groups
// within each 16-row panel on both sides of the operand exchange.
__device__ __forceinline__ int operand_row(int r) {
  return DP_GPU_MMA_M8N8K4 ? r ^ ((r & 12) >> 1) : r;
}

// Each warp reuses one packed weight fragment across all 16-row panels.
// Only the first layer is rectangular. Its transpose can have fewer
// output tiles than participating warps. A wider input is read or written
// one panel at a time; weight plane strides always span the whole matrix.
template <int BM,
          bool Six,
          bool PairK = false,
          int StaticWidth = 0,
          bool SeparateHigh = Six>
__device__ __forceinline__ void multiply(float (*acc)[2][4],
                                         const __half* ah,
                                         const __half* wh,
                                         int HStride,
                                         int kdim,
                                         int outdim,
                                         int storage_rows = BM,
                                         int k_begin = 0,
                                         int k_count = 0,
                                         int n_begin = 0,
                                         float (*leading)[2][4] = nullptr) {
#if DP_GPU_MMA_M16N8K16 || DP_GPU_MMA_M8N8K4
  constexpr int M = BM / 16;
  using Tile = float[M][2][4];
  const int lane = threadIdx.x & 31, wid = threadIdx.x / 32 + n_begin / 16;
  const int k_end = k_count ? k_begin + k_count : kdim;
  bool active = wid * 16 < outdim;
  const __half *al = ah + storage_rows * HStride,
               *at = al + storage_rows * HStride;
  const __half *wl = wh + kdim * outdim, *wt = wl + kdim * outdim;
  // A rectangular layer may stream K in several panels. Keep its leading
  // dot product separate until the low corrections have all been formed.
  float hi[M][8] = {};
  if (leading && k_begin) {
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        hi[m][j] = leading[m][j / 4][j % 4];
      }
  }
#if DP_GPU_MMA_M16N8K16
  Tile lo = {}, ll = {};
  const int ctiles = outdim / 16;
  // Expose the independent weight loads when the full K extent is known.
  // The third plane needs room for another accumulator fragment.
  // Full unrolling exceeds the register budget on GA10x and Ada.
  constexpr int KUnroll =
      dp_gpu::kExpandFittingK && StaticWidth && !Six ? StaticWidth / 16 : 2;
#pragma unroll KUnroll
  for (int k = k_begin; k < k_end; k += 16) {
    int ak = k - k_begin;
    if (active) {
      int ar = lane & 15, ac = (lane >> 4) * 8;
      const int tile = (k / 16) * ctiles + wid;
      uint32_t b_hi[4], b_lo[4], b_tail[4];
      auto load_weight = [&](uint32_t* frag, const __half* w) {
        const uint4 q =
            *reinterpret_cast<const uint4*>(w + tile * 256 + lane * 8);
        frag[0] = q.x;
        frag[1] = q.y;
        frag[2] = q.z;
        frag[3] = q.w;
      };
      load_weight(b_hi, wh);
      load_weight(b_lo, wl);
      if constexpr (Six) {
        load_weight(b_tail, wt);
      }
#pragma unroll
      for (int m = 0; m < M; ++m) {
        uint32_t a_hi[4], a_lo[4], a_tail[4];
        dp_gpu::ldmatrix_x4(a_hi[0], a_hi[1], a_hi[2], a_hi[3],
                            ah + (m * 16 + ar) * HStride + ak + ac, HStride);
        dp_gpu::ldmatrix_x4(a_lo[0], a_lo[1], a_lo[2], a_lo[3],
                            al + (m * 16 + ar) * HStride + ak + ac, HStride);
        if constexpr (Six) {
          dp_gpu::ldmatrix_x4(a_tail[0], a_tail[1], a_tail[2], a_tail[3],
                              at + (m * 16 + ar) * HStride + ak + ac, HStride);
        }
#pragma unroll
        for (int n = 0; n < 2; ++n) {
          auto mma = [&](float* d, const uint32_t* a, const uint32_t* b) {
            dp_gpu::mma_m16n8k16_f16_f32(d[0], d[1], d[2], d[3], a[0], a[1],
                                         a[2], a[3], b[n * 2], b[n * 2 + 1]);
          };
          // Long dot products accumulate a one-sided rounding bias if an
          // entire leading plane is chained through the MMA accumulator.
          if constexpr (SeparateHigh) {
            float hh[4] = {};
            mma(hh, a_hi, b_hi);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              hi[m][4 * n + q] += hh[q];
            }
          } else {
            mma(hi[m] + 4 * n, a_hi, b_hi);
          }
          mma(lo[m][n], a_hi, b_lo);
          mma(lo[m][n], a_lo, b_hi);
          if constexpr (Six) {
            mma(ll[m][n], a_lo, b_lo);
            mma(ll[m][n], a_hi, b_tail);
            mma(ll[m][n], a_tail, b_hi);
          }
        }
      }
    }
  }
#elif DP_GPU_MMA_M8N8K4
  float lo[M][8] = {}, ll[M][8] = {};
  auto mma = [&](float d[8], uint2 a, uint2 b) {
    dp_gpu::mma_m8n8k4_f16_f32(d, a, b);
  };
  int ar = operand_row((lane & 3) + 4 * (lane >> 4) + 8 * ((lane >> 2) & 1));
  int bc = 8 * ((lane >> 3) & 1) + (lane & 3) + 4 * (lane >> 4);
  // Each aligned panel consumes one complete packed K tile at a time.
  // Its two K8 loads share the tile address without holding a second tile.
  constexpr bool Grouped = BM == 16 && PairK;
  // The dense launcher sets the block width to exactly one warp per
  // column tile. Only a rectangular transpose can leave warps inactive.
  if constexpr (Grouped && StaticWidth) {
    if (n_begin == 0 && outdim == StaticWidth) {
      active = true;
    }
  }
  constexpr int Step = PairK ? 8 : 4;
  constexpr int Chunk = Grouped ? 16 : Step;
  constexpr int KUnroll = PairK || BM == 32 || Six ? 1 : 2;
#pragma unroll KUnroll
  for (int block = k_begin; block < k_end && active; block += Chunk) {
    const int first = block * outdim + wid * 256 + bc * 16;
#pragma unroll
    for (int part = 0; part < Chunk; part += Step) {
      const int k = block + part;
      const int ak = k - k_begin;
      const int base =
          Grouped ? first + part
                  : (k / 16 * (outdim / 16) + wid) * 256 + bc * 16 + k % 16;
      if constexpr (PairK) {
        static_assert(!Six);
        const auto bh4 = __ldg(reinterpret_cast<const uint4*>(wh + base));
        const auto bl4 = __ldg(reinterpret_cast<const uint4*>(wl + base));
#pragma unroll
        for (int m = 0; m < M; ++m) {
          const int offset = (m * 16 + ar) * HStride + ak;
          const auto ah4 = *reinterpret_cast<const uint4*>(ah + offset);
          const auto al4 = *reinterpret_cast<const uint4*>(al + offset);
          mma(lo[m], make_uint2(ah4.x, ah4.y), make_uint2(bl4.x, bl4.y));
          mma(hi[m], make_uint2(ah4.x, ah4.y), make_uint2(bh4.x, bh4.y));
          mma(lo[m], make_uint2(al4.x, al4.y), make_uint2(bh4.x, bh4.y));
          mma(lo[m], make_uint2(ah4.z, ah4.w), make_uint2(bl4.z, bl4.w));
          mma(hi[m], make_uint2(ah4.z, ah4.w), make_uint2(bh4.z, bh4.w));
          mma(lo[m], make_uint2(al4.z, al4.w), make_uint2(bh4.z, bh4.w));
        }
        continue;
      }
      uint2 b_hi = __ldg(reinterpret_cast<const uint2*>(wh + base));
      uint2 b_lo = __ldg(reinterpret_cast<const uint2*>(wl + base));
#pragma unroll
      for (int m = 0; m < M; ++m) {
        uint2 a_hi =
            *reinterpret_cast<const uint2*>(ah + (m * 16 + ar) * HStride + ak);
        uint2 a_lo =
            *reinterpret_cast<const uint2*>(al + (m * 16 + ar) * HStride + ak);
        mma(lo[m], a_hi, b_lo);
        if constexpr (SeparateHigh) {
          float hh[8] = {};
          mma(hh, a_hi, b_hi);
#pragma unroll
          for (int q = 0; q < 8; ++q) {
            hi[m][q] += hh[q];
          }
        } else {
          mma(hi[m], a_hi, b_hi);
        }
        if constexpr (Six) {
          mma(ll[m], a_lo, b_lo);
          uint2 a_tail = *reinterpret_cast<const uint2*>(
              at + (m * 16 + ar) * HStride + ak);
          uint2 b_tail = __ldg(reinterpret_cast<const uint2*>(wt + base));
          mma(ll[m], a_hi, b_tail);
          mma(ll[m], a_tail, b_hi);
        }
        mma(lo[m], a_lo, b_hi);
      }
    }
  }
#endif
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int n = 0; n < 2; ++n)
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float high = hi[m][4 * n + q];
        if (leading) {
          leading[m][n][q] = high;
        }
#if DP_GPU_MMA_M16N8K16
        const float low = lo[m][n][q], second = ll[m][n][q];
#else
        const float low = lo[m][4 * n + q], second = ll[m][4 * n + q];
#endif
        acc[m][n][q] = merge<Six>(leading ? 0.f : high, low, second);
      }
#endif
}

}  // namespace fitting_mma
