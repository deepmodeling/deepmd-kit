// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>

#include "device/nv/math/angular/sphere_separable.cuh"
#include "device/nv/train/program.cuh"

namespace deepmd::training {

// A warp owns a strip of channels throughout the two spherical transforms.
// Lanes of a wide coefficient vector split the order axis to keep the
// two input fields and the transpose accumulators in registers.
template <int Dim>
struct SphereLayout {
  static constexpr int slices = Dim > 36 ? 4 : (Dim == 36 ? 2 : 1);
  // Both projectors share a 24 KiB tile, leaving shared memory for
  // concurrent channel strips on the same multiprocessor.
  static constexpr int tile = (24 << 10) / (2 * Dim * sizeof(float));
};

template <int Dim, bool Reverse, Precision P>
__global__ void sphere_kernel(Field pair,
                              Field product,
                              const float* synthesis,
                              const float* analysis,
                              int points,
                              bool dual) {
  const Index size = pair.rows * product.width;
  const int h = product.width;
  constexpr int slices = SphereLayout<Dim>::slices;
  constexpr int channels = 32 / slices;
  constexpr int width = (Dim + slices - 1) / slices;
  constexpr int tile = SphereLayout<Dim>::tile;
  const int begin = (threadIdx.x % 32 / channels) * width;
  const Index index =
      (Index(blockIdx.x) * blockDim.x + threadIdx.x) / 32 * channels +
      threadIdx.x % channels;
  const Index start = index / h * Dim * h;
  const Index base = 2 * start + index % h;
  const Index channel = start + index % h;
  Field storage{};
  storage.precision = P;
  extern __shared__ float table[];
  float u[width]{}, v[width]{};
  for (int first = 0; first < points; first += tile) {
    int rows = min(tile, points - first);
    float* inverse = table + rows * Dim;
    __syncthreads();
    for (int i = threadIdx.x; i < rows * Dim; i += blockDim.x) {
      table[i] = synthesis[Index(first) * Dim + i];
      inverse[i] = analysis[Index(i % Dim) * points + first + i / Dim];
    }
    __syncthreads();
#pragma unroll 1
    for (int term = 0; term < (dual ? 2 : 1); ++term) {
      const float* left_source = term ? pair.d : pair.v;
      const float* right_source =
          Reverse ? left_source : (dual && !term ? pair.d : pair.v);
      const float* grad_source = dual && !term ? product.h : product.g;
      float a[width]{}, b[width]{}, g[width]{};
#pragma unroll
      for (int k = 0; k < width; ++k) {
        const int d = begin + k;
        if (index < size && d < Dim) {
          Index j = base + 2 * Index(d) * h;
          a[k] = storage.load(left_source, j);
          b[k] = storage.load(right_source, j + h);
          if constexpr (Reverse) {
            g[k] = storage.load(grad_source, channel + Index(d) * h);
          }
        }
      }
#pragma unroll 1
      for (int q = 0; q < rows; ++q) {
        float left = 0.f, right = 0.f, grad = 0.f;
#pragma unroll
        for (int k = 0; k < width; ++k) {
          const int d = begin + k;
          if (d < Dim) {
            const float w = table[q * Dim + d];
            left = fmaf(w, a[k], left);
            right = fmaf(w, b[k], right);
            if constexpr (Reverse) {
              grad = fmaf(inverse[q * Dim + d], g[k], grad);
            }
          }
        }
#pragma unroll
        for (int step = channels; step < 32; step *= 2) {
          left += __shfl_xor_sync(0xffffffff, left, step);
          right += __shfl_xor_sync(0xffffffff, right, step);
          if constexpr (Reverse) {
            grad += __shfl_xor_sync(0xffffffff, grad, step);
          }
        }
        const float x = (Reverse ? grad : left) * right;
        const float y = grad * left;
#pragma unroll
        for (int k = 0; k < width; ++k) {
          const int d = begin + k;
          if (d < Dim) {
            const float w = (Reverse ? table : inverse)[q * Dim + d];
            u[k] = fmaf(w, x, u[k]);
            if constexpr (Reverse) {
              v[k] = fmaf(w, y, v[k]);
            }
          }
        }
      }
    }
  }
  float* output =
      Reverse ? (dual ? pair.h : pair.g) : (dual ? product.d : product.v);
  if (index >= size) {
    return;
  }
#pragma unroll
  for (int k = 0; k < width; ++k) {
    const int d = begin + k;
    if (d < Dim) {
      Index j = Reverse ? base + 2 * Index(d) * h : channel + Index(d) * h;
      storage.store(output, j, u[k]);
      if constexpr (Reverse) {
        storage.store(output, j + h, v[k]);
      }
    }
  }
}

// The pair has shape (N, (L + 1)^2, 2, C), the product (N, (L + 1)^2, C).
// Dense projectors have shapes (points, (L + 1)^2) and ((L + 1)^2, points).
// For L >= 2, points = 0 selects the separable polar and azimuthal tables.
// This layout requires C to be a multiple of 32. Dense projectors use a
// positive point count.
template <int L, Precision P>
void launch_sphere_product(Run run,
                           Field x,
                           Field y,
                           const float* synthesis,
                           const float* analysis,
                           int points) {
  constexpr int dim = (L + 1) * (L + 1);
  require(x.precision == P && y.precision == P &&
              (!run.reverse() ||
               (x.grad_precision() == P && y.grad_precision() == P)),
          "Inconsistent spherical product precision");
  require(y.width > 0 && x.width == Index(2 * dim) * y.width &&
              y.rows == x.rows * dim,
          "Expected spherical fields of shape (N, 2DC) and (ND, C)");
  require(points > 0 || (L >= 2 && points == 0),
          "Dense spherical products require a positive point count");
  if (!x.rows) {
    return;
  }
  // The two product-rule terms accumulate into one FP32 coefficient
  // sheet and round only at the store, including the compact AMP path.
  if constexpr (L >= 2) {
    if (!points) {
      require(y.width % 32 == 0,
              "Separable spherical products require full 32-channel groups");
      using T = StorageType<P>;
      auto cast = [](float* ptr) { return reinterpret_cast<T*>(ptr); };
      float* grad = run.reverse() ? (run.dual() ? y.h : y.g) : nullptr;
      float* out =
          run.reverse() ? (run.dual() ? x.h : x.g) : (run.dual() ? y.d : y.v);
      deepmd::SeparableProduct<T> a{y.width,   synthesis,  analysis,
                                    cast(x.v), cast(grad), cast(out),
                                    cast(x.d), cast(y.g)};
      if (run.dual()) {
        deepmd::launch_separable<L, T, true>(x.rows, a, run.stream);
      } else {
        deepmd::launch_separable<L, T>(x.rows, a, run.stream);
      }
      return;
    }
  }
  constexpr int slices = SphereLayout<dim>::slices;
  constexpr int tile = SphereLayout<dim>::tile;
  const Index size = x.rows * y.width;
  const size_t bytes = 2 * dim * std::min(tile, points) * sizeof(float);
  constexpr int threads = 128;
  const Index grid = (size * slices + threads - 1) / threads;
  if (run.reverse()) {
    sphere_kernel<dim, true, P><<<grid, threads, bytes, run.stream>>>(
        x, y, synthesis, analysis, points, run.dual());
  } else {
    sphere_kernel<dim, false, P><<<grid, threads, bytes, run.stream>>>(
        x, y, synthesis, analysis, points, run.dual());
  }
}

}  // namespace deepmd::training
