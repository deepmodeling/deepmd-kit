// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cstdint>

#include "device/nv/dispatch/pipeline.cuh"
#include "simt_gemm.cuh"

namespace deepmd_gemm {

template <class Tile>
struct AsyncGemmStorage {
  static constexpr int quads = (Tile::rows + Tile::cols) * Tile::depth / 4;
  float4 slots[Tile::stages][quads];
};

// Each eight-lane copy fills two rows in distinct banks. The four
// lane rows of a warp are four rows apart. The permutation spreads
// their reduction quads over four bank groups without a transpose.
__device__ __forceinline__ int reduction_quad(int row, int q) {
  return row * 4 + (q ^ ((row / 4) % 4));
}

template <class Tile, bool Reverse, int QuadUnroll = 4, bool Paired = false>
__device__ __forceinline__ void multiply_quads(const float4* a,
                                               const float4* b,
                                               LaneOrigin origin,
                                               Accumulators<Tile>& acc) {
  static_assert(Tile::row_group == 4 && Tile::row_stride % 16 == 0 &&
                Tile::col_stride % 16 == 0);
  // Serial reduction quads bound the live fragments when a transpose
  // or a fused output also needs registers for its row addresses.
#pragma unroll QuadUnroll
  for (int q = 0; q < 4; ++q) {
    // A lane's row and column quads share the permutation of their
    // origin, since each additional quad begins a multiple of 16 away.
    const int a0 = reduction_quad(origin.row, q);
    const int b0 = reduction_quad(origin.col, q);
    float av[Tile::tm][4];
#pragma unroll
    for (int i = 0; i < Tile::tm; ++i) {
      const int dr = accumulator_row<Tile>({0, 0}, i);
      const auto v = a[a0 + dr * 4];
      av[i][0] = v.x;
      av[i][1] = v.y;
      av[i][2] = v.z;
      av[i][3] = v.w;
    }
    // Wide thread tiles recycle a single weight quad. The input
    // fragment remains live across all output columns.
    constexpr int columns = Paired || Tile::tn > 8 ? 4 : Tile::tn;
#pragma unroll
    for (int start = 0; start < Tile::tn; start += columns) {
      float bv[4][columns];
#pragma unroll
      for (int h = 0; h < columns / 4; ++h) {
        const int g = start / 4 + h;
        const int c = accumulator_col<Tile>(origin, g);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if constexpr (Reverse) {
            const auto v = b[b0 + (g * Tile::col_stride + j) * 4];
            bv[0][4 * h + j] = v.x;
            bv[1][4 * h + j] = v.y;
            bv[2][4 * h + j] = v.z;
            bv[3][4 * h + j] = v.w;
          } else {
            const auto v = b[(4 * q + j) * (Tile::cols / 4) + c / 4];
            bv[j][4 * h] = v.x;
            bv[j][4 * h + 1] = v.y;
            bv[j][4 * h + 2] = v.z;
            bv[j][4 * h + 3] = v.w;
          }
        }
      }
#pragma unroll
      for (int k = 0; k < 4; ++k) {
#pragma unroll
        for (int i = 0; i < Tile::tm; ++i) {
#pragma unroll
          for (int col = 0; col < columns; ++col) {
            const bool descending = Paired ? (k & 1) : Tile::tn > 8 && (i & 1);
            const int j = descending ? columns - 1 - col : col;
            acc[i][start + j] = fmaf(av[i][k], bv[k][j], acc[i][start + j]);
          }
        }
      }
    }
  }
}

// A has shape (rows, inner) with a physical row stride of stride.
// B is a contiguous
// (inner, width) matrix or a stored (width, inner) transpose. The latter
// may specify a physical row stride in floats for a panel view. All row
// starts are 16-byte aligned and inner contains only complete slices.
// At least stages - 1 slices must be available. FullColumns requires
// complete output tiles. A residual uses the output stride and may
// alias the output.
template <class Tile,
          bool Reverse,
          bool Residual,
          bool FullColumns,
          bool Prefetch = true,
          int QuadUnroll = 4,
          bool Paired = false>
__device__ __forceinline__ void async_gemm_mainloop(
    AsyncGemmStorage<Tile>& storage,
    const float* x,
    const float* w,
    std::int64_t first,
    std::int64_t rows,
    std::int64_t stride,
    int col,
    int inner,
    int width,
    const float* residual,
    LaneOrigin origin,
    Accumulators<Tile>& acc,
    std::int64_t weight_stride = 0,
    std::int64_t output_stride = 0,
    std::int64_t second = 0) {
  constexpr int M = Tile::rows, N = Tile::cols, K = Tile::depth;
  constexpr int Q = K / 4, S = Tile::stages, Threads = Tile::threads;
  static_assert(Q == 4 && M * Q % Threads == 0 && N * Q % Threads == 0);
  static_assert(S >= 2 && S <= 3);
  constexpr int RowsPerStage = Tile::tm / (S - 1);
  static_assert(!Residual || (Tile::tm % (S - 1) == 0 &&
                              RowsPerStage * (Tile::tn / 4) * Threads <=
                                  AsyncGemmStorage<Tile>::quads));
  const int tid = threadIdx.x;
  const auto stage = [&](int slice) {
    auto* a = storage.slots[slice % S];
    auto* b = a + M * Q;
#pragma unroll
    for (int part = 0; part < M * Q / Threads; ++part) {
      const int t = tid + part * Threads;
      const int row = t / Q, quad = t % Q;
      const float* src;
      if constexpr (Paired) {
        // Each half reads the same batch of rows from a different plane.
        // A zero offset selects consecutive rows of one ordinary matrix.
        const int local = second ? row % (M / 2) : row;
        const int index = min(local, int(rows) - 1);
        src = x + (row >= M / 2 ? second : 0) + index * int(stride) +
              slice * K + 4 * quad;
      } else {
        const auto index = first + row < rows ? first + row : rows - 1;
        src = x + index * stride + slice * K + 4 * quad;
      }
      __pipeline_memcpy_async(a + reduction_quad(row, quad), src, 16);
      // Adjacent depth slices share a 128-byte input segment. The
      // leading quad issues a single request for the pair of slices.
      if constexpr (Prefetch && !Residual && !FullColumns) {
        constexpr int slices_per_segment = 128 / (K * sizeof(float));
        if (slice + kLookahead < inner / K && !(slice % slices_per_segment) &&
            !quad) {
          prefetch_l2(src + kLookahead * K);
        }
      }
    }
    // Local zero fills keep inactive lanes from issuing duplicate
    // reads of the same global address in a partial column tile.
#pragma unroll
    for (int part = 0; part < N * Q / Threads; ++part) {
      const int t = tid + part * Threads;
      if constexpr (Reverse) {
        const int row = t / Q, quad = t % Q;
        const std::int64_t c = col + row;
        auto* dst = b + reduction_quad(row, quad);
        if (FullColumns || c < width) {
          __pipeline_memcpy_async(
              dst,
              w + c * (weight_stride ? weight_stride : inner) + slice * K +
                  4 * quad,
              16);
        } else {
          *dst = zero4();
        }
      } else {
        const std::int64_t k = slice * K + t / (N / 4);
        const int c = col + 4 * (t % (N / 4));
        if (FullColumns || c < width) {
          const auto pos =
              Paired ? std::int64_t(unsigned(k) * unsigned(width) + unsigned(c))
                     : k * width + c;
          __pipeline_memcpy_async(b + t, w + pos, 16);
        } else {
          b[t] = zero4();
        }
      }
    }
  };

  // Only the owner reads each residual. Clamping a tail row or column
  // could race another lane's store when the output aliases the residual.
  const int slices = inner / K;
  const auto stage_residual = [&](int slice) {
    auto* slot = storage.slots[slice % S] + tid;
#pragma unroll
    for (int i = 0; i < RowsPerStage; ++i) {
      const int local = (slice - slices) * RowsPerStage + i;
      const auto row = first + accumulator_row<Tile>(origin, local);
#pragma unroll
      for (int g = 0; g < Tile::tn / 4; ++g) {
        const int c = col + accumulator_col<Tile>(origin, g);
        auto* dst = slot + (g * RowsPerStage + i) * Threads;
        if (row < rows && (FullColumns || c < width)) {
          __pipeline_memcpy_async(
              dst,
              residual + row * (output_stride ? output_stride : stride) + c,
              16);
        } else {
          *dst = zero4();
        }
      }
    }
  };

  zero_accumulators<Tile>(acc);
#pragma unroll
  for (int slice = 0; slice < S - 1; ++slice) {
    stage(slice);
    __pipeline_commit();
  }
  // Full residual tiles drain a fixed number of copies. Separating their
  // addresses from the product loop lets the compiler schedule all depth
  // quads together. Other tiles keep a single loop with a predicated feed.
  constexpr int drain = Residual && FullColumns && !Reverse ? S - 1 : 0;
  const auto consume = [&](int slice, bool feed) {
    __pipeline_wait_prior(S - 2);
    // The barrier publishes the current slice and retires the previous
    // one before the producer wraps around to its slot.
    __syncthreads();
    const int next = slice + S - 1;
    if (feed) {
      stage(next);
    } else if (Residual && residual) {
      stage_residual(next);
    }
    // Empty commits preserve the wait distance during drain.
    __pipeline_commit();
    const auto* a = storage.slots[slice % S];
    multiply_quads<Tile, Reverse, QuadUnroll, Paired>(a, a + M * Q, origin,
                                                      acc);
  };
  for (int slice = 0; slice < slices - drain; ++slice) {
    consume(slice, drain != 0 || slice + S - 1 < slices);
  }
#pragma unroll
  for (int part = 0; part < drain; ++part) {
    consume(slices - drain + part, false);
  }
  if (Residual && residual) {
    __pipeline_wait_prior(0);
#pragma unroll
    for (int i = 0; i < Tile::tm; ++i) {
      const auto* slot = storage.slots[(slices + i / RowsPerStage) % S] + tid;
#pragma unroll
      for (int g = 0; g < Tile::tn / 4; ++g) {
        const auto v = slot[(g * RowsPerStage + i % RowsPerStage) * Threads];
        acc[i][4 * g] += v.x;
        acc[i][4 * g + 1] += v.y;
        acc[i][4 * g + 2] += v.z;
        acc[i][4 * g + 3] += v.w;
      }
    }
  }
}

}  // namespace deepmd_gemm
