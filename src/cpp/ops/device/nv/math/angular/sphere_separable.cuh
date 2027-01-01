// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "device/nv/dispatch/pipeline.cuh"
#include "device/nv/workspace/workspace.h"

namespace deepmd {

// The operand sheet interleaves two harmonic expansions by channel.
// A directional sweep contracts both product-rule terms on the same grid.
// The transpose then pairs the primal with the loss adjoint and the
// tangent with the coordinate adjoint.
template <class T>
struct SeparableProduct {
  int width;
  const float *synthesis, *analysis;
  const T *pair, *grad;
  T* result;
  const T *tangent = nullptr, *coordinate_grad = nullptr;
};

// An azimuthal mode is indexed by degree parity and signed order.
// Within each parity, the maximum degree supplies all its orders.
template <int L>
struct SeparableGrid {
  static constexpr int rings = 3 * L / 4 + 1;
  static constexpr int dim = (L + 1) * (L + 1);
  static constexpr int modes = 4 * L;
  static constexpr int even = L - L % 2;
  static constexpr int odd = 2 * L - 1 - even;

  __device__ static int mode(int q) {
    const int l =
        (q >= 1) + (q >= 4) + (q >= 9) + (q >= 16) + (q >= 25) + (q >= 36);
    return (l % 2 ? 2 * even + 1 + odd : even) + q - l * (l + 1);
  }

  __device__ static int order(int r) {
    return r <= 2 * even ? r - even : r - 2 * even - 1 - odd;
  }

  // Sign bits for inversion, a half-turn and azimuthal reflection.
  // Multiplication combines these characters by exclusive-or.
  __device__ static int character(int r) {
    const int m = order(r);
    return 4 * (r > 2 * even) + 2 * (m & 1) + (m < 0);
  }
};

// Reflection characters form a three-bit group. Its Walsh-Hadamard
// transform diagonalizes XOR convolution and is its own inverse up to 8.
__device__ inline void hadamard8(float x[8]) {
#pragma unroll
  for (int stride = 1; stride < 8; stride *= 2) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (!(i & stride)) {
        const float a = x[i], b = x[i + stride];
        x[i] = a + b;
        x[i + stride] = a - b;
      }
    }
  }
}

// One warp per positive Gauss-Legendre node shares the same 32 channels.
// The polar contraction preserves signed order. The azimuthal transform
// separates the eight reflection characters, so only one quadrant is
// sampled. The transpose exchanges the two polar matrices.
template <int L, bool Reverse, class T, bool Dual>
__global__ void separable_product(SeparableProduct<T> a) {
  using Index = workspace::Index;
  constexpr int kWarp = 32;
  using Grid = SeparableGrid<L>;
  constexpr int D = Grid::dim, R = Grid::modes, N = Grid::rings;
  constexpr int Inputs = Reverse ? 3 : 2, Outputs = Reverse ? 2 : 1;
  const int ring = threadIdx.x / kWarp, lane = threadIdx.x % kWarp;
  const int tiles = a.width / kWarp;
  const Index base = Index(blockIdx.x / tiles) * D * a.width;
  const int first = (blockIdx.x % tiles) * kWarp;
  const int c = first + lane;
  // All lanes of a ring use each polar and azimuthal coefficient.
  // A single cooperative copy feeds both polar sweeps by broadcast.
  constexpr int polar_size = 2 * N * D, phi_size = N * (2 * L + 1);
  __shared__ float polar[polar_size], angles[phi_size];
  const float* adjoint = polar + N * D;
#pragma unroll
  for (int i = threadIdx.x; i < polar_size; i += kWarp * N) {
    __pipeline_memcpy_async(polar + i, a.synthesis + i, sizeof(float));
  }
  if (threadIdx.x < phi_size) {
    __pipeline_memcpy_async(angles + threadIdx.x, a.analysis + threadIdx.x,
                            sizeof(float));
  }
  // Each lane copies one aligned 16-byte segment of a channel column.
  // All rings share these columns. The barrier also protects an in-place
  // transpose, whose result replaces both input fields.
  union alignas(16) Shared {
    T input[Dual ? 2 : 1][Inputs][D][kWarp];
    float rows[Outputs][N][R][kWarp];
  };
  __shared__ Shared shared;
  // Disjoint tiles let both product-rule terms share one copy phase.
#pragma unroll
  for (int term = 0; term < (Dual ? 2 : 1); ++term) {
    const T* left = term ? a.tangent : a.pair;
    const T* right = Reverse ? left : (Dual && !term ? a.tangent : a.pair);
    const T* grad = term ? a.coordinate_grad : a.grad;
    constexpr int width = 16 / sizeof(T), segments = kWarp / width;
#pragma unroll
    for (int t = threadIdx.x; t < D * segments; t += kWarp * N) {
      const int q = t / segments, start = width * (t % segments);
      const Index pos = base + Index(q) * a.width;
      const Index pair = 2 * pos + first + start;
      __pipeline_memcpy_async(&shared.input[term][0][q][start], left + pair,
                              16);
      __pipeline_memcpy_async(&shared.input[term][1][q][start],
                              right + pair + a.width, 16);
      if constexpr (Reverse) {
        __pipeline_memcpy_async(&shared.input[term][2][q][start],
                                grad + pos + first + start, 16);
      }
    }
  }
  __pipeline_commit();
  __pipeline_wait_prior(0);
  __syncthreads();
  float sums[Outputs][R] = {};
#pragma unroll 1
  for (int term = 0; term < (Dual ? 2 : 1); ++term) {
    // The warp holds the modes of one product-rule term at a time.
    __syncwarp();
    float modes[Inputs][R] = {};
#pragma unroll
    for (int q = 0; q < D; ++q) {
      const int r = Grid::mode(q);
#pragma unroll
      for (int i = 0; i < Inputs; ++i) {
        modes[i][r] += float(shared.input[term][i][q][lane]) *
                       (i == 2 ? adjoint : polar)[ring * D + q];
      }
    }

#pragma unroll 1
    for (int j = 0; j < N; ++j) {
      const auto* phi = angles + j * (2 * L + 1) + L;
      float field[Inputs][8] = {};
#pragma unroll
      for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int i = 0; i < Inputs; ++i) {
          field[i][Grid::character(r)] += modes[i][r] * phi[Grid::order(r)];
        }
      }
      float product[Outputs][8] = {};
      if constexpr (sizeof(T) == 2) {
#pragma unroll
        for (int i = 0; i < Inputs; ++i) {
          hadamard8(field[i]);
        }
#pragma unroll
        for (int i = 0; i < Outputs; ++i) {
#pragma unroll
          for (int g = 0; g < 8; ++g) {
            product[i][g] = field[Outputs - 1 - i][g] * field[Inputs - 1][g];
          }
          hadamard8(product[i]);
        }
      } else {
#pragma unroll
        for (int g = 0; g < 8; ++g) {
#pragma unroll
          for (int h = 0; h < 8; ++h) {
            if constexpr (Reverse) {
              product[0][g] += field[1][h] * field[2][g ^ h];
              product[1][g] += field[0][h] * field[2][g ^ h];
            } else {
              product[0][g] += field[0][h] * field[1][g ^ h];
            }
          }
        }
      }
#pragma unroll
      for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int i = 0; i < Outputs; ++i) {
          sums[i][r] += product[i][Grid::character(r)] * phi[Grid::order(r)];
        }
      }
    }
  }
  // The final polar projection exchanges azimuthal modes across rings.
  __syncthreads();
#pragma unroll
  for (int i = 0; i < Outputs; ++i) {
#pragma unroll
    for (int r = 0; r < R; ++r) {
      shared.rows[i][ring][r][lane] = sums[i][r];
    }
  }
  __syncthreads();
  // A contiguous interval per warp keeps the mode of each coefficient
  // constant after unrolling, including a partial final interval.
  constexpr int span = (D + N - 1) / N;
#pragma unroll
  for (int q = 0; q < D; ++q) {
    if (q / span != ring) {
      continue;
    }
    const int r = Grid::mode(q);
    float values[Outputs] = {};
#pragma unroll
    for (int t = 0; t < N; ++t) {
      const float p = (Reverse ? polar : adjoint)[t * D + q];
#pragma unroll
      for (int i = 0; i < Outputs; ++i) {
        values[i] += p * shared.rows[i][t][r][lane];
      }
    }
#pragma unroll
    for (int i = 0; i < Outputs; ++i) {
      Index j = Outputs * (base + Index(q) * a.width) + c + i * a.width;
      // The inverse transform scale commutes with the polar projection.
      constexpr float scale = sizeof(T) == 2 ? 0.125f : 1.f;
      a.result[j] = T(values[i] * scale);
    }
  }
}

template <int L, class T, bool Dual = false>
inline void launch_separable(workspace::Index nodes,
                             SeparableProduct<T> a,
                             cudaStream_t stream) {
  constexpr int threads = SeparableGrid<L>::rings * 32;
  const workspace::Index blocks = nodes * (a.width / 32);
  if (a.grad) {
    separable_product<L, true, T, Dual><<<blocks, threads, 0, stream>>>(a);
  } else {
    separable_product<L, false, T, Dual><<<blocks, threads, 0, stream>>>(a);
  }
}

}  // namespace deepmd
