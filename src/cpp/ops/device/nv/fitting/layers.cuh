// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <torch/library.h>
#include <torch/types.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "device/nv/dispatch/device_profile.h"
#include "device/nv/math/linear/simt_gemm.cuh"
#include "device/nv/math/linear/transpose_planes.cuh"
#include "device/nv/registration/operators.h"
#include "fitting_runs.h"

namespace {

using namespace deepmd_gemm;
using deepmd::FittingBias;
using deepmd::FittingChunkPlan;
using deepmd::FittingNetwork;
using deepmd::FittingParameters;
using deepmd::FittingRuns;
using deepmd::kFittingPerLayer;
using deepmd::kFittingRules;

#define FITTING_CHECK_LAUNCH(what)                                        \
  do {                                                                    \
    cudaError_t err = cudaGetLastError();                                 \
    TORCH_CHECK(err == cudaSuccess, what, ": ", cudaGetErrorString(err)); \
  } while (0)

// The negative tail retains its relative precision without an overflowing
// exponential or cancellation against a saturated hyperbolic tangent.
__device__ __forceinline__ float fitting_sigmoid(float z) {
  const float t = expf(-fabsf(z));
  // For finite z the divisor lies in [1, 2].
  return __fdividef(z < 0.f ? t : 1.f, 1.f + t);
}

// Value and derivative are separate because the forward needs only the former
// and the backward only the latter.
template <int ACT>
__device__ __forceinline__ float act_value(float z) {
  if constexpr (ACT == kFittingTanh) {
    return tanhf(z);
  }
  return z * fitting_sigmoid(z);
}

template <int ACT>
__device__ __forceinline__ float act_derivative(float z) {
  if constexpr (ACT == kFittingTanh) {
    const float a = tanhf(z);
    return 1.f - a * a;
  }
  const float s = fitting_sigmoid(z);
  return s * (1.f + z * (1.f - s));
}

long ceil_div(long a, long b) { return (a + b - 1) / b; }

// ---------------------------------------------------------------------------
// Vector helpers. Every hidden width is a positive multiple of four and every
// weight, bias and head weight is 16-byte aligned, so each hidden row can
// be addressed in aligned float4 quads.
// ---------------------------------------------------------------------------

__device__ __forceinline__ float4 add4(float4 a, float4 b) {
  return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

/// a + b per element as explicitly rounded additions. The forward identity
/// residual follows the activation product, which a compiler may contract
/// with the addition into one FMA in one kernel and not in another; both
/// forward epilogues add it with this function, so the fused network and the
/// per-layer kernels round the same operations whatever the code generation.
/// The backward residual adds two values that no product produces, so a plain
/// addition rounds it identically in every kernel.
__device__ __forceinline__ float4 add4_rn(float4 a, float4 b) {
  return make_float4(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y),
                     __fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w));
}

/// s * a + b per element, each with a single rounding.
__device__ __forceinline__ float4 fma4(float s, float4 a, float4 b) {
  return make_float4(fmaf(s, a.x, b.x), fmaf(s, a.y, b.y), fmaf(s, a.z, b.z),
                     fmaf(s, a.w, b.w));
}

__device__ __forceinline__ float4 scale4(float s, float4 v) {
  return make_float4(s * v.x, s * v.y, s * v.z, s * v.w);
}

template <int ACT>
__device__ __forceinline__ float4 act_value4(float4 z) {
  return make_float4(act_value<ACT>(z.x), act_value<ACT>(z.y),
                     act_value<ACT>(z.z), act_value<ACT>(z.w));
}

template <int ACT>
__device__ __forceinline__ float4 activation_pullback(float4 dh,
                                                      float4 pre,
                                                      float4 bias) {
  const float4 z = add4(pre, bias);
  return make_float4(
      dh.x * act_derivative<ACT>(z.x), dh.y * act_derivative<ACT>(z.y),
      dh.z * act_derivative<ACT>(z.z), dh.w * act_derivative<ACT>(z.w));
}

__host__ __device__ __forceinline__ bool aligned_rows(const float* ptr,
                                                      int stride) {
  return stride % 4 == 0 && reinterpret_cast<std::uintptr_t>(ptr) % 16 == 0;
}

/// Store the last partial quad with zero padding only for aligned rows.
__device__ __forceinline__ void store_cotangent(float* out,
                                                float4 value,
                                                int remaining,
                                                bool vector) {
  if (vector) {
    if (remaining < 4) {
      if (remaining <= 1) {
        value.y = 0.f;
      }
      if (remaining <= 2) {
        value.z = 0.f;
      }
      value.w = 0.f;
    }
    store4(out, value);
  } else {
    const float c[4] = {value.x, value.y, value.z, value.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (j < remaining) {
        out[j] = c[j];
      }
    }
  }
}

/// Large tile, 8 x 8 accumulators per lane, for grids of several waves.
using LargeTile = GemmTile<64, 128, 8, 8, 8, 2, 2, 3>;
/// Small tile with a four times finer grid for runs that would leave the
/// device partly idle under the large one. Its 27 KB of shared memory keep
/// three CTAs resident per SM on sm_120.
using SmallTile = GemmTile<32, 64, 4, 4, 32, 2, 2, 3>;

/// Where a backward layer takes its A operand dpre = dh * act'(pre + b) from.
enum class Cotangent {
  kHead,    //!< Seed layer: dh = d_e[n] * w_head, dpre formed while staging.
  kChain,   //!< dh read from the layer above, dpre formed while staging.
  kFormed,  //!< dpre emitted by the epilogue of the layer above.
};

/// Backward A operand formed while staging, so the derivative never
/// round-trips through memory. The seed layer forms dh = d_e[n] * w_head on the
/// fly as well, so no head cotangent tensor exists.
template <class Tile, int ACT, bool kSeed>
struct CotangentStager {
  using Map = TransposedSlice<Tile, Tile::rows>;
  const float* pre_src[Map::count];
  const float* dh_src[Map::count];
  float de[Map::count];
  float4 pre[Map::count];
  float4 g[Map::count];
  float4 bias[Map::count];
  const float* b;
  const float* w_head;
  int extent;

  __device__ CotangentStager(const float* pre_,
                             const float* dh,
                             const double* d_e,
                             const float* w_head_,
                             const float* b_,
                             long row0,
                             long nodes,
                             int extent_)
      : b(b_), w_head(w_head_), extent(extent_) {
#pragma unroll
    for (int s = 0; s < Map::count; ++s) {
      const long row = min(row0 + Map::line(s), nodes - 1);
      const long offset = row * extent + 4 * Map::quad(s);
      pre_src[s] = pre_ + offset;
      if constexpr (kSeed) {
        de[s] = (float)d_e[row];
      } else {
        dh_src[s] = dh + offset;
      }
    }
  }

  __device__ __forceinline__ void fetch(int k0) {
#pragma unroll
    for (int s = 0; s < Map::count; ++s) {
      const int k = k0 + 4 * Map::quad(s);
      const bool valid = k < extent;
      pre[s] = valid ? load4_ro(pre_src[s] + k0) : zero4();
      if constexpr (kSeed) {
        g[s] = valid ? load4_ro(w_head + k) : zero4();
      } else {
        g[s] = valid ? load4_ro(dh_src[s] + k0) : zero4();
      }
      bias[s] = valid && b ? load4_ro(b + k) : zero4();
      if (k + kLookahead * Tile::depth < extent) {
        prefetch_l2(pre_src[s] + k0 + kLookahead * Tile::depth);
        if constexpr (!kSeed) {
          prefetch_l2(dh_src[s] + k0 + kLookahead * Tile::depth);
        }
      }
    }
  }

  __device__ __forceinline__ void commit(float (*a)[Tile::rows + kSkew]) {
    float4 d[Map::count];
#pragma unroll
    for (int s = 0; s < Map::count; ++s) {
      const float4 dh = kSeed ? scale4(de[s], g[s]) : g[s];
      d[s] = activation_pullback<ACT>(dh, pre[s], bias[s]);
    }
    store_transposed<Tile, Tile::rows>(a, d);
  }
};

// ---------------------------------------------------------------------------
// Forward layer: pre = x @ W, y = act(pre + b) (+ x).
//
// The last layer stores no activation. Its head dot products are reduced in
// 32-channel groups: each lane takes the dot of its own four channels, and
// the eight lanes of a group combine by a butterfly, which yields the same
// value on every lane and in every tile shape. The groups are then summed in
// ascending order, inside the CTA when it spans the whole width and otherwise
// by head_finalize_kernel from the per-group partials.
// ---------------------------------------------------------------------------

constexpr int kHeadGroup = 32;

__device__ __forceinline__ float head_dot(float4 v, float4 w) {
  float q = v.x * w.x;
  q = fmaf(v.y, w.y, q);
  q = fmaf(v.z, w.z, q);
  return fmaf(v.w, w.w, q);
}

template <class Tile>
__device__ __forceinline__ float head_group_sum(float q) {
  q += __shfl_xor_sync(0xffffffffu, q, lane_col_stride<Tile>(1));
  q += __shfl_xor_sync(0xffffffffu, q, lane_col_stride<Tile>(2));
  q += __shfl_xor_sync(0xffffffffu, q, lane_col_stride<Tile>(4));
  return q;
}

struct LayerForward {
  const float* x;       //!< (nodes, din) layer input.
  const float* w;       //!< (din, dout) weight.
  const float* b;       //!< (dout,) bias or nullptr.
  float* pre;           //!< (nodes, dout) pre-activation or nullptr.
  float* y;             //!< (nodes, dout) activation, null for the last.
  const float* w_head;  //!< (dout,) head weight.
  const float* b_head;  //!< (1,) head bias or nullptr.
  FittingBias bias_atom_e;
  const long* atype;    //!< (nodes,) atom types.
  float* head_partial;  //!< (groups, nodes) partial dots of the head.
  double* e;            //!< (nodes,) atomic energy.
  long nodes;
  int din;
  int x_stride;
  int dout;
  int residual;
};

__device__ __forceinline__ double element_bias(FittingBias bias, long type) {
  CUDA_KERNEL_ASSERT(type >= 0 && type < bias.ntypes);
  return bias.values[type];
}

/// Sum the group partials and head bias in float32, then add the
/// per-type bias in float64.
__device__ __forceinline__ double head_energy(const float* partial,
                                              long stride,
                                              int groups,
                                              const float* b_head,
                                              double bias) {
  float acc = 0.f;
  for (int c = 0; c < groups; ++c) {
    acc += partial[c * stride];
  }
  return (double)(acc + (b_head ? b_head[0] : 0.f)) + bias;
}

template <class Tile, int ACT, bool kVector>
__global__ void __launch_bounds__(
    Tile::threads, !kVector && Tile::min_blocks > 2 ? 2 : Tile::min_blocks)
    layer_forward_kernel(const LayerForward p) {
  __shared__ __align__(16) GemmStorage<Tile> smem;
  const LaneOrigin o = lane_origin<Tile>();
  const TileIndex tile = tile_index<Tile>(p.dout);
  Accumulators<Tile> acc;
  {
    InputStager<Tile, kVector> sa(p.x, tile.row0, p.nodes, p.din, p.x_stride);
    WeightStager<Tile> sb(p.w, tile.col0, p.din, p.dout);
    gemm_mainloop<Tile>(smem, sa, sb, p.din, o, acc);
  }

  // === Step 1. Pre-activation, activation and the lane head dots ===
  const bool last = p.y == nullptr;
  float head[Tile::tm][Tile::tn / 4];
#pragma unroll
  for (int i = 0; i < Tile::tm; ++i) {
    const long m = tile.row0 + accumulator_row<Tile>(o, i);
#pragma unroll
    for (int g = 0; g < Tile::tn / 4; ++g) {
      const int n = tile.col0 + accumulator_col<Tile>(o, g);
      head[i][g] = 0.f;
      if (m >= p.nodes || n >= p.dout) {
        continue;
      }
      const long t = m * p.dout + n;
      const float4 z = accumulator_quad<Tile>(acc, i, g);
      if (p.pre) {
        store4(p.pre + t, z);
      }
      float4 v = act_value4<ACT>(add4(z, p.b ? load4_ro(p.b + n) : zero4()));
      if (p.residual) {
        // A square layer reads its input row as aligned quads unless the
        // input itself is misaligned.
        const long xt = m * p.x_stride + n;
        const float4 r =
            kVector ? load4_ro(p.x + xt)
                    : make_float4(__ldg(p.x + xt), __ldg(p.x + xt + 1),
                                  __ldg(p.x + xt + 2), __ldg(p.x + xt + 3));
        v = add4_rn(v, r);
      }
      if (!last) {
        store4(p.y + t, v);
      } else {
        head[i][g] = head_dot(v, load4_ro(p.w_head + n));
      }
    }
  }
  if (!last) {
    return;
  }

  // === Step 2. 32-channel group partials ===
  const int groups = (p.dout + kHeadGroup - 1) / kHeadGroup;
  const bool whole = p.dout <= Tile::cols;
  constexpr int kTileGroups = Tile::cols / kHeadGroup;
  float* partial = &smem.a[0][0][0];  // (kTileGroups, rows), whole tiles
#pragma unroll
  for (int i = 0; i < Tile::tm; ++i) {
    const int r = accumulator_row<Tile>(o, i);
#pragma unroll
    for (int g = 0; g < Tile::tn / 4; ++g) {
      const float q = head_group_sum<Tile>(head[i][g]);
      const int group = (tile.col0 + accumulator_col<Tile>(o, g)) / kHeadGroup;
      if (lane_col<Tile>(threadIdx.x % 32) != 0 || group >= groups) {
        continue;
      }
      if (whole) {
        partial[group * Tile::rows + r] = q;
      } else if (tile.row0 + r < p.nodes) {
        p.head_partial[group * p.nodes + tile.row0 + r] = q;
      }
    }
  }
  if (!whole) {
    return;
  }

  // === Step 3. Energy of a CTA spanning the whole width ===
  static_assert(
      kTileGroups * Tile::rows <= sizeof(GemmStorage<Tile>::a) / sizeof(float),
      "the group partials fit the A buffers");
  __syncthreads();
  for (int r = threadIdx.x; r < Tile::rows; r += Tile::threads) {
    const long m = tile.row0 + r;
    if (m < p.nodes) {
      p.e[m] = head_energy(partial + r, Tile::rows, groups, p.b_head,
                           element_bias(p.bias_atom_e, p.atype[m]));
    }
  }
}

/// Energy of a head whose groups span several column tiles.
__global__ void head_finalize_kernel(long nodes,
                                     int groups,
                                     const float* __restrict__ partial,
                                     const float* __restrict__ b_head,
                                     FittingBias bias_atom_e,
                                     const long* __restrict__ atype,
                                     double* __restrict__ e) {
  const long n = blockIdx.x * (long)blockDim.x + threadIdx.x;
  if (n >= nodes) {
    return;
  }
  e[n] = head_energy(partial + n, nodes, groups, b_head,
                     element_bias(bias_atom_e, atype[n]));
}

// ---------------------------------------------------------------------------
// Backward layer: dh_in = dpre @ W^T (+ dh) with dpre = dh * act'(pre + b),
// where dpre is formed while staging or read as emitted by the layer above.
// The layer stores dh_in or, when it emits for the layer below, that layer's
// dpre dh_in * act'(below_pre + below_b).
// ---------------------------------------------------------------------------

struct LayerBackward {
  const float* dh;         //!< (nodes, dout) output cotangent (kChain) or the
                           //!< layer's dpre (kFormed); unused by the seed.
  const double* d_e;       //!< (nodes,) energy cotangent.
  const float* w_head;     //!< (dout,) head weight.
  const float* pre;        //!< (nodes, dout) saved pre-activation.
  const float* b;          //!< (dout,) bias or nullptr.
  const float* w;          //!< (din, dout) weight.
  float* out;              //!< (nodes, din) cotangent of the layer input, or
                           //!< the dpre of the layer below if below_pre is set.
  const float* below_pre;  //!< (nodes, din) pre-activation of the layer below
                           //!< to emit dpre for, or nullptr.
  const float* below_b;    //!< (din,) bias of the layer below or nullptr.
  long nodes;
  int din;
  int out_stride;
  int dout;
  int residual;
};

template <class Tile, int ACT, Cotangent kSource>
__global__ void __launch_bounds__(Tile::threads, Tile::min_blocks)
    layer_backward_kernel(const LayerBackward p) {
  constexpr bool kSeed = kSource == Cotangent::kHead;
  __shared__ __align__(16) GemmStorage<Tile> smem;
  const LaneOrigin o = lane_origin<Tile>();
  const TileIndex tile = tile_index<Tile>(p.din);
  Accumulators<Tile> acc;
  {
    using StagerA = std::conditional_t<kSource == Cotangent::kFormed,
                                       InputStager<Tile, true>,
                                       CotangentStager<Tile, ACT, kSeed>>;
    StagerA sa = [&] {
      if constexpr (kSource == Cotangent::kFormed) {
        return StagerA(p.dh, tile.row0, p.nodes, p.dout);
      } else {
        return StagerA(p.pre, p.dh, p.d_e, p.w_head, p.b, tile.row0, p.nodes,
                       p.dout);
      }
    }();
    WeightTransposeStager<Tile> sb(p.w, tile.col0, p.dout, p.din);
    gemm_mainloop<Tile>(smem, sa, sb, p.dout, o, acc);
  }

  // Rows of a width that is not a multiple of four, such as the d_x of an
  // unpadded descriptor, and a misaligned d_x are stored per element; hidden
  // rows are whole aligned quads. A dpre emitted for the layer below is
  // dh_in * act'(below_pre + below_b), rounded exactly as the stager of that
  // layer would form it from a stored dh_in.
  const bool vector = aligned_rows(p.out, p.out_stride);
#pragma unroll
  for (int i = 0; i < Tile::tm; ++i) {
    const long m = tile.row0 + accumulator_row<Tile>(o, i);
    if (m >= p.nodes) {
      continue;
    }
    const float de = kSeed && p.residual ? (float)p.d_e[m] : 0.f;
#pragma unroll
    for (int g = 0; g < Tile::tn / 4; ++g) {
      const int n = tile.col0 + accumulator_col<Tile>(o, g);
      if (n >= p.din) {
        continue;
      }
      const long t = m * p.din + n;
      const long out_t = m * p.out_stride + n;
      float4 v = accumulator_quad<Tile>(acc, i, g);
      // Emission targets only layers without identity residual, so a layer
      // that reads an emitted dpre has no residual to add.
      if constexpr (kSource != Cotangent::kFormed) {
        if (p.residual) {
          v = kSeed ? fma4(de, load4_ro(p.w_head + n), v)
                    : add4(v, load4_ro(p.dh + t));
        }
      }
      if (p.below_pre) {
        const float4 bias = p.below_b ? load4_ro(p.below_b + n) : zero4();
        v = activation_pullback<ACT>(v, load4_ro(p.below_pre + t), bias);
      }
      store_cotangent(p.out + out_t, v, p.din - n, vector);
    }
  }
}

}  // namespace
