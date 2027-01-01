// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>

#include "device/nv/dispatch/pipeline.cuh"
#include "device/nv/workspace/workspace.h"

namespace deepmd::grid {

using workspace::Index;

constexpr int kWarp = 32;

/// Lane split of one warp: ``CPW`` channels by ``GROUP`` coefficient slices.
///
/// ``GROUP`` is the smallest power of two that brings the register arrays of
/// the kernel inside ``kRegisterBudget``; ``arrays`` is how many ``P``-sized
/// arrays the kernel holds (three in the forward, five in the backward).
/// ``GROUP == 1`` leaves the warp unsplit and needs no reduction.
constexpr int kRegisterBudget = 150;

/// Coefficients a lane holds, padded to the 16-byte vector width.
constexpr int slice_len(int p, int group) {
  return ((p + group - 1) / group + 3) & ~3;
}

constexpr int group_for(int p, int arrays) {
  int group = 1;
  while (group < 32 && slice_len(p, group) * arrays > kRegisterBudget) {
    group *= 2;
  }
  return group;
}

/// Grid rows staged per pass, capped by a fixed shared-memory budget.
constexpr int kSharedBudget = 24 * 1024;

constexpr int block_rows(int span) {
  const int row = span * 2 * static_cast<int>(sizeof(float));
  int rows = 64;
  while (rows > 1 && rows * row > kSharedBudget) {
    rows >>= 1;
  }
  return rows;
}

/// Sum a value across the coefficient slices of one channel.
///
/// The lanes of one channel sit ``CPW`` apart, so the butterfly starts there.
/// Every lane leaves with the total, which is what the pointwise product and
/// the back projection both need.
template <int GROUP, int CPW>
__device__ __forceinline__ float slice_sum(float v) {
#pragma unroll
  for (int step = CPW; step < GROUP * CPW; step <<= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, step);
  }
  return v;
}

enum class Layout { Separate, Interleaved };

// The two projectors have shape (points, P). The order permutation groups
// even coefficients before odd ones. Separate operands have shape (N, P, C).
// Interleaved operands share one (N, P, 2, C) buffer at left and omit
// right and result_right. The transpose writes both cotangents in the
// operand layout and may overwrite the inputs.
struct ParityProduct {
  Index nodes, width, points;
  const float *synthesis, *analysis;
  const Index* order;
  const float *left, *right, *grad;
  float *result, *result_right;
};

/// Each parity stripe is interleaved across the lanes of one channel.
/// A lane holds the two input vectors, their output or two cotangents, and
/// the incoming cotangent in reverse. Plane pairs share the same lane split.
template <int P, int Even, Layout Storage, bool Reverse>
struct ParityPlan {
  static constexpr bool packed = Storage == Layout::Interleaved;
  static constexpr int arrays = Reverse ? 5 : 3;
  // A packed row shares both branch addresses. The extra register room
  // keeps one full channel per lane through degree six in the forward
  // projection and degree five in the transpose.
  static constexpr int slices =
      packed && P * arrays <= 180 ? 1 : group_for(P, arrays);
  static constexpr int channels = kWarp / slices;
  // Wide packed fields share the projector over eight warps. Only the
  // widest forward projection holds four independent grid points to
  // overlap its long FMA chains. The transpose has two accumulator
  // vectors and favors a smaller live set.
  static constexpr int threads = packed && P * arrays >= 128 ? 256 : 128;
  static constexpr int tile = packed && !Reverse && P > 36 ? 4 : 1;
  static constexpr int se = slice_len(Even, slices);
  static constexpr int so = slice_len(P - Even, slices);
  static constexpr int even_span = slices * se;
  static constexpr int span = even_span + slices * so;
  static constexpr int bytes = 2 * span * sizeof(float);
  // The two tables occupy at most 32 KiB. Shared storage is requested
  // only for the active rows. Longer custom grids reuse the same slab.
  static constexpr int rows =
      packed ? 32 * 1024 / bytes / tile * tile : block_rows(span);

  __host__ __device__ static constexpr int padded(int n) {
    return (n + tile - 1) / tile * tile;
  }
};

/// Contract a coefficient slice with vector loads and a scalar tail.
/// Interleaved fields use a single FMA chain. Separate fields group each
/// four-term dot product before adding it to the running sum.
template <int COUNT, bool Sequential = false>
__device__ __forceinline__ float slice_dot(const float* row,
                                           const float (&value)[COUNT]) {
  float acc = 0.f;
#pragma unroll
  for (int q = 0; q < COUNT / 4; ++q) {
    const float4 t = reinterpret_cast<const float4*>(row)[q];
    if constexpr (Sequential) {
      acc = fmaf(t.x, value[q * 4], acc);
      acc = fmaf(t.y, value[q * 4 + 1], acc);
      acc = fmaf(t.z, value[q * 4 + 2], acc);
      acc = fmaf(t.w, value[q * 4 + 3], acc);
    } else {
      acc += t.x * value[q * 4] + t.y * value[q * 4 + 1] +
             t.z * value[q * 4 + 2] + t.w * value[q * 4 + 3];
    }
  }
#pragma unroll
  for (int k = COUNT / 4 * 4; k < COUNT; ++k) {
    acc += row[k] * value[k];
  }
  return acc;
}

/// Accumulate one field into its matching coefficient slice.
template <int COUNT>
__device__ __forceinline__ void slice_axpy(const float* row,
                                           float field,
                                           float (&value)[COUNT]) {
#pragma unroll
  for (int q = 0; q < COUNT / 4; ++q) {
    const float4 t = reinterpret_cast<const float4*>(row)[q];
    value[q * 4] += t.x * field;
    value[q * 4 + 1] += t.y * field;
    value[q * 4 + 2] += t.z * field;
    value[q * 4 + 3] += t.w * field;
  }
#pragma unroll
  for (int k = COUNT / 4 * 4; k < COUNT; ++k) {
    value[k] += row[k] * field;
  }
}

struct GridFields {
  float left, right, grad;
};

/// Each point has an even and an odd component. The transpose uses the
/// analysis projection of the incoming cotangent in place of one factor.
template <bool Reverse>
__device__ __forceinline__ GridFields parity_product(GridFields a,
                                                     GridFields b,
                                                     bool odd) {
  // Keep the even and odd contraction orders fixed across kernel layouts.
  // In each sum the second product rounds before the fused addition.
  if constexpr (Reverse) {
    if (odd) {
      return {fmaf(a.grad, b.right, b.grad * a.right),
              fmaf(a.grad, b.left, b.grad * a.left), 0.f};
    }
    return {fmaf(a.grad, a.right, b.grad * b.right),
            fmaf(a.grad, a.left, b.grad * b.left), 0.f};
  }
  return {odd ? fmaf(b.left, a.right, a.left * b.right)
              : fmaf(a.left, a.right, b.left * b.right),
          0.f, 0.f};
}

template <int Slots, class Plan, bool Reverse>
struct ParityPlane {
  static constexpr int count = (Slots + Plan::slices - 1) / Plan::slices;

  float a[count], b[count], grad[count];
  float u[count] = {}, v[count] = {};

  __device__ __forceinline__ void load(const float* left,
                                       const float* right,
                                       const float* product,
                                       const Index* order,
                                       Index step,
                                       Index width,
                                       int slice) {
#pragma unroll
    for (int k = 0; k < count; ++k) {
      const int i = slice + k * Plan::slices;
      const int p = i < Slots ? static_cast<int>(order[i]) : 0;
      // A missing slot multiplies a zero-filled projector column.
      a[k] = left[p * step];
      b[k] = right[p * step];
      if constexpr (Reverse) {
        grad[k] = product[p * width];
      }
    }
  }

  __device__ __forceinline__ GridFields synthesize(const float* t,
                                                   const float* f) const {
    GridFields z{};
    z.left = slice_dot<count, Plan::packed>(t, a);
    z.right = slice_dot<count, Plan::packed>(t, b);
    if constexpr (Reverse) {
      z.grad = slice_dot<count, Plan::packed>(f, grad);
    }
    z.left = slice_sum<Plan::slices, Plan::channels>(z.left);
    z.right = slice_sum<Plan::slices, Plan::channels>(z.right);
    if constexpr (Reverse) {
      z.grad = slice_sum<Plan::slices, Plan::channels>(z.grad);
    }
    return z;
  }

  __device__ __forceinline__ void analyze(const float* row, GridFields z) {
    slice_axpy(row, z.left, u);
    if constexpr (Reverse) {
      slice_axpy(row, z.right, v);
    }
  }

  __device__ __forceinline__ void store(float* first,
                                        float* second,
                                        const Index* order,
                                        Index step,
                                        int slice) const {
#pragma unroll
    for (int k = 0; k < count; ++k) {
      const int i = slice + k * Plan::slices;
      if (i >= Slots) {
        continue;
      }
      const Index offset = static_cast<int>(order[i]) * step;
      first[offset] = u[k];
      if constexpr (Reverse) {
        second[offset] = v[k];
      }
    }
  }
};

/// A warp stages a projector row in channel-independent parity order. The
/// permutation and slice address are invariant across all rows of the warp.
template <int P, int Even, class Plan>
__device__ __forceinline__ void stage_parity_block(
    const float* t, const float* f, const Index* order, float* sm, int rows) {
  const int padded = Plan::padded(rows);
  const int lane = threadIdx.x % kWarp;
  const int warp = threadIdx.x / kWarp;
#pragma unroll
  for (int start = 0; start < Plan::span; start += kWarp) {
    const int col = start + lane;
    if (col >= Plan::span) {
      continue;
    }
    const bool odd = col >= Plan::even_span;
    const int j = odd ? col - Plan::even_span : col;
    const int stride = odd ? Plan::so : Plan::se;
    const int i = j / stride + j % stride * Plan::slices;
    const bool valid = i < (odd ? P - Even : Even);
    const int slot = valid ? order[(odd ? Even : 0) + i] : 0;
    for (int r = warp; r < padded; r += Plan::threads / kWarp) {
      const bool active = valid && (Plan::tile == 1 || r < rows);
      const int src = Plan::tile > 1 && r >= rows ? 0 : r * P + slot;
      float* dst = sm + 2 * r * Plan::span + col;
      __pipeline_memcpy_async(dst, t + src, 4, active ? 0 : 4);
      __pipeline_memcpy_async(dst + Plan::span, f + src, 4, active ? 0 : 4);
    }
  }
  __pipeline_commit();
}

template <int P, int Even, class Plan, bool Reverse>
__global__ __launch_bounds__(Plan::threads) void grid_pair_parity_kernel(
    ParityProduct a) {
  const Index nodes = a.nodes, width = a.width, points = a.points;
  const Index* order = a.order;
  extern __shared__ __align__(16) float shared[];
  const int slice = threadIdx.x % kWarp / Plan::channels;
  const Index lane = Index(blockIdx.x) * (Plan::threads / Plan::slices) +
                     (threadIdx.x / kWarp) * Plan::channels +
                     threadIdx.x % Plan::channels;
  // Inactive lanes replicate a channel of their own CTA. All coefficient
  // reads precede the first shared-memory barrier, so the transpose may
  // replace its operands without a cross-CTA dependency.
  const bool live = lane < nodes * width;
  const Index key =
      live ? lane : Index(blockIdx.x) * (Plan::threads / Plan::slices);
  const Index node = key / width;
  const Index channel = key % width;
  const Index step = Plan::packed ? 2 * width : width;
  const Index base = node * P * step + channel;
  const Index pos = node * P * width + channel;
  const float* product = Reverse ? a.grad + pos : nullptr;
  const float* left = a.left + base;
  const float* right = Plan::packed ? left + width : a.right + base;
  ParityPlane<Even, Plan, Reverse> even;
  ParityPlane<P - Even, Plan, Reverse> odd;
  // The first projector panel is independent of the coefficient
  // gather. Issue its copies before the indexed register loads.
  const auto stage = [&](Index first) {
    const int rows = min(Index(Plan::rows), points - first);
    stage_parity_block<P, Even, Plan>(
        a.synthesis + first * P, a.analysis + first * P, order, shared, rows);
    return rows;
  };
  int rows = points ? stage(0) : 0;
  even.load(left, right, product, order, step, width, slice);
  odd.load(left, right, product, order + Even, step, width, slice);

  for (Index first = 0; first < points; first += Plan::rows) {
    if (first) {
      __syncthreads();
      rows = stage(first);
    }
    __pipeline_wait_prior(0);
    __syncthreads();
    const int e = slice * Plan::se;
    const int o = Plan::even_span + slice * Plan::so;
    // Independent points overlap the longest synthesis chains. Zero-filled
    // tails contribute zero to both projections in a partial tile.
#pragma unroll 1
    for (int r = 0; r < rows; r += Plan::tile) {
      GridFields x[Plan::tile], y[Plan::tile];
#pragma unroll
      for (int i = 0; i < Plan::tile; ++i) {
        const float* t = shared + 2 * (r + i) * Plan::span;
        const float* f = t + Plan::span;
        x[i] = even.synthesize(t + e, f + e);
        y[i] = odd.synthesize(t + o, f + o);
      }
#pragma unroll
      for (int i = 0; i < Plan::tile; ++i) {
        const float* t = shared + 2 * (r + i) * Plan::span;
        const float* adjoint = Reverse ? t : t + Plan::span;
        even.analyze(adjoint + e, parity_product<Reverse>(x[i], y[i], false));
        odd.analyze(adjoint + o, parity_product<Reverse>(x[i], y[i], true));
      }
    }
  }
  if (!live) {
    return;
  }
  float* first = a.result + (Reverse ? base : pos);
  float* second = nullptr;
  if constexpr (Reverse) {
    second = Plan::packed ? first + width : a.result_right + base;
  }
  even.store(first, second, order, Reverse ? step : width, slice);
  odd.store(first, second, order + Even, Reverse ? step : width, slice);
}

template <int P, int Even, Layout Storage, bool Reverse>
void launch_parity(ParityProduct a, cudaStream_t stream) {
  using Plan = ParityPlan<P, Even, Storage, Reverse>;
  constexpr int channels = Plan::threads / Plan::slices;
  const Index blocks = (a.nodes * a.width + channels - 1) / channels;
  const int rows = std::min<Index>(a.points, Plan::rows);
  grid_pair_parity_kernel<P, Even, Plan, Reverse>
      <<<blocks, Plan::threads, Plan::bytes * Plan::padded(rows), stream>>>(a);
}

}  // namespace deepmd::grid
