// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Fused energy fitting network for graph-lower inference. The operator is
// descriptor-agnostic: any graph-lowered energy model whose fitting is a
// plain MLP over the flat node axis dispatches here.
//   h_0 = act(x @ W_0 + b_0)                      (+ identity residual when
//   h_l = act(h_{l-1} @ W_l + b_l)                  the layer is square)
//   e   = h_{L-1} @ w_head + b_head + bias_atom_e[atype]   (fp64 output)
// Each layer is one FP32 SIMT GEMM kernel with the elementwise work fused into
// it: the epilogue stores the pre-activation, adds the bias, applies the
// activation and the identity residual, and stores the activation; the last
// layer reduces its activation against the head weight instead, so no hidden
// tensor is read back for the energy.
// The backward (upstream d_e, a unit vector for the energy reduction) chains
//   dh_{L-1} = d_e * w_head^T
//   dpre_l   = dh_l * act'(pre_l + b_l)
//   dh_{l-1} = dpre_l @ W_l^T  (+ dh_l identity residual)
//   d_x      = dpre_0 @ W_0^T
// with dpre formed while the GEMM stages its A operand -- the seed layer forms
// dh_{L-1} there as well, so it never exists as a tensor -- and the identity
// residual added in the GEMM epilogue. A layer without identity residual
// consumes only dpre, so when its GEMM spans several column tiles, each of
// which would form the same dpre again, the epilogue of the layer above emits
// that dpre directly and it is formed once.
//
// The GEMMs accumulate in fp32 on the SIMT cores with one fused multiply-add
// per term, without TF32 or split-K reordering, so the fp32 potential-energy
// surface is deterministic for MD. Every reduction runs in a fixed order
// without atomics. Each GEMM visits the contraction in ascending order.
// SwiGLU carries the FP32 sum residual between eight-term fragments.
// The energy head uses a fixed tree within each warp and sums the warp
// contributions in ascending order. Neither reduction
// depends on the tile shape. The tile routing also decides whether a dpre is
// emitted or formed while staging, and both evaluate the same expression on
// the same operands in the same order, so the results are bitwise independent
// of the tile routing and of how a caller splits the node axis into runs.
//
// The saved state is the pre-activation of every layer, which each GEMM writes
// directly. The backward re-derives the activation derivative from it, so
// besides it the forward stores only the activation, one full-tensor store per
// layer less than a formulation that also materializes the derivative.
//
// Inference, which knows the energy cotangent before the forward runs, can
// take a fused network instead: one kernel carries a panel of nodes through
// every layer, the head and the backward with the activations in shared
// memory, and reproduces the energy and the input cotangent of the per-layer
// path bit for bit. It serves the networks of one hidden width it is compiled
// for, on runs whose panels split over clusters of CTAs that the device keeps
// resident at once or, as single CTAs, cover enough of the device, except
// where the per-layer kernels are compute-bound on the device;
// dispatch_fused_shape lists the shapes of each width. A fitting-route table
// measured at freeze time on the deployment device names another route for
// the run sizes at which the measurement departs from these rules
// (fitting_route).
//
// All tensors here are node-scale (atoms, not edges); the fusion removes the
// full-tensor elementwise passes rather than FLOPs. The head bias arrives as a
// device tensor so that symbolic tracing never reads a value host-side.

#include <ATen/cuda/CUDABlas.h>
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

#include "device/cuda_device_profile.h"
#include "device/simt_gemm.cuh"
#include "device/transpose_planes.cuh"
#include "fitting_products.cuh"
#include "fitting_runs.h"
#include "split_fitting.cuh"

namespace {

using namespace deepmd_gemm;

#define FITTING_CHECK_LAUNCH(what)                                        \
  do {                                                                    \
    cudaError_t err = cudaGetLastError();                                 \
    TORCH_CHECK(err == cudaSuccess, what, ": ", cudaGetErrorString(err)); \
  } while (0)

using fitting_mma::atomic_bias;

long ceil_div(long a, long b) { return (a + b - 1) / b; }

// ---------------------------------------------------------------------------
// Vector helpers. Every hidden width is a positive multiple of four and every
// weight, bias and head weight 16-byte aligned (check_weights,
// check_parameters), so every hidden row, bias and head weight is addressed in
// aligned float4 quads.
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

__device__ __forceinline__ float4 timestep(float4 v, const float* dt, int c) {
  if (!dt) {
    return v;
  }
  const float4 t = load4_ro(dt + c);
  return make_float4(v.x * t.x, v.y * t.y, v.z * t.z, v.w * t.w);
}

template <int ACT>
__device__ __forceinline__ float4 act_value4(float4 z) {
  using fitting_mma::activation;
  return make_float4(activation(ACT, z.x).x, activation(ACT, z.y).x,
                     activation(ACT, z.z).x, activation(ACT, z.w).x);
}

template <int ACT>
__device__ __forceinline__ float4 act_derivative4(float4 z) {
  using fitting_mma::activation;
  return make_float4(activation(ACT, z.x).y, activation(ACT, z.y).y,
                     activation(ACT, z.z).y, activation(ACT, z.w).y);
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
  const float* dt;
  const float* w_head;
  int extent;

  __device__ CotangentStager(const float* pre_,
                             const float* dh,
                             const double* d_e,
                             const float* w_head_,
                             const float* b_,
                             const float* dt_,
                             long row0,
                             long nodes,
                             int extent_)
      : b(b_), dt(dt_), w_head(w_head_), extent(extent_) {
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
      if (valid) {
        g[s] = timestep(g[s], dt, k);
      }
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
      const float4 slope = act_derivative4<ACT>(add4(pre[s], bias[s]));
      d[s] = make_float4(dh.x * slope.x, dh.y * slope.y, dh.z * slope.z,
                         dh.w * slope.w);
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

struct LayerForward {
  const float* x;             //!< (nodes, din) layer input.
  const float* w;             //!< (din, dout) weight.
  const float* b;             //!< (dout,) bias or nullptr.
  const float* dt;            //!< (dout,) timestep or nullptr.
  float* pre;                 //!< (nodes, dout) pre-activation or nullptr.
  float* y;                   //!< (nodes, dout) activation, null for the last.
  const float* w_head;        //!< (dout,) head weight.
  const float* b_head;        //!< (1,) head bias or nullptr.
  const double* bias_atom_e;  //!< (ntypes,) per-type energy bias.
  const long* atype;          //!< (nodes,) atom types.
  float* head_partial;        //!< (groups, nodes) partial dots of the head.
  double* e;                  //!< (nodes,) atomic energy.
  long nodes;
  long ntypes;
  int din;
  int x_stride;
  int dout;
  int residual;
};

/// e = (sum of the group partials in ascending order + b_head) +
/// bias_atom_e[atype], in fp64 after the fp32 head.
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
      v = timestep(v, p.dt, n);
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
        const float4 wh = load4_ro(p.w_head + n);
        float q = v.x * wh.x;
        q = fmaf(v.y, wh.y, q);
        q = fmaf(v.z, wh.z, q);
        head[i][g] = fmaf(v.w, wh.w, q);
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
      float q = head[i][g];
      q += __shfl_xor_sync(0xffffffffu, q, lane_col_stride<Tile>(1));
      q += __shfl_xor_sync(0xffffffffu, q, lane_col_stride<Tile>(2));
      q += __shfl_xor_sync(0xffffffffu, q, lane_col_stride<Tile>(4));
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
                           atomic_bias(p.bias_atom_e, p.ntypes, p.atype[m]));
    }
  }
}

/// Energy of a head whose groups span several column tiles.
__global__ void head_finalize_kernel(long nodes,
                                     int groups,
                                     const float* __restrict__ partial,
                                     const float* __restrict__ b_head,
                                     const double* __restrict__ bias_atom_e,
                                     long ntypes,
                                     const long* __restrict__ atype,
                                     double* __restrict__ e) {
  const long n = blockIdx.x * (long)blockDim.x + threadIdx.x;
  if (n >= nodes) {
    return;
  }
  e[n] = head_energy(partial + n, nodes, groups, b_head,
                     atomic_bias(bias_atom_e, ntypes, atype[n]));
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
  const float* dt;         //!< (dout,) timestep or nullptr.
  const float* w;          //!< (din, dout) weight.
  float* out;              //!< (nodes, din) cotangent of the layer input, or
                           //!< the dpre of the layer below if below_pre is set.
  const float* below_pre;  //!< (nodes, din) pre-activation of the layer below
                           //!< to emit dpre for, or nullptr.
  const float* below_b;    //!< (din,) bias of the layer below or nullptr.
  const float* below_dt;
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
        return StagerA(p.pre, p.dh, p.d_e, p.w_head, p.b, p.dt, tile.row0,
                       p.nodes, p.dout);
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
  const bool vector = p.out_stride % 4 == 0 &&
                      reinterpret_cast<std::uintptr_t>(p.out) % 16 == 0;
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
        const float4 slope =
            act_derivative4<ACT>(add4(load4_ro(p.below_pre + t), bias));
        v = timestep(v, p.below_dt, n);
        v = make_float4(v.x * slope.x, v.y * slope.y, v.z * slope.z,
                        v.w * slope.w);
      }
      if (vector) {
        if (n + 4 > p.din) {
          if (n + 1 >= p.din) {
            v.y = 0.f;
          }
          if (n + 2 >= p.din) {
            v.z = 0.f;
          }
          if (n + 3 >= p.din) {
            v.w = 0.f;
          }
        }
        store4(p.out + out_t, v);
      } else {
        const float c[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (n + j < p.din) {
            p.out[out_t + j] = c[j];
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Fused network. One CTA carries a panel of ``rows`` nodes through the whole
// network and back in a single launch: every hidden layer, the energy head,
// and the cotangent of the input. The panel's activations stay in shared
// memory, feature-major so that they are the A operand of the next GEMM as
// stored, and each layer replaces its input in place once every lane has read
// it. The weights of every GEMM, forward and backward in the order they are
// multiplied, form one stream of depth slices that flows through a ring filled
// by asynchronous copies ahead of the slice being multiplied, across the layer
// boundaries, so no GEMM waits for its first slices; the backward reads the
// transposed weights, so both directions copy rows as stored. A shape that
// serves many panels per multiprocessor keeps a short ring and lets the other
// panels hide the latency of the stream; a shape for a run of fewer panels
// than multiprocessors keeps a deep one, which then hides it alone. The
// backward reads the pre-activations of every layer but the last,
// which the forward stores; the last layer's derivative and the head
// cotangent are formed from its accumulators. The output cotangent of a
// layer, which the identity residual of the layer below adds, replaces the
// pre-activation sheet the backward has just consumed.
//
// A run of no more panels than multiprocessors splits each panel over a
// cluster of CTAs when the device keeps a cluster per panel resident at once:
// CTA ``rank`` computes the columns
// [rank * cols, (rank + 1) * cols) of every GEMM and streams only those
// columns of each weight, while it keeps the whole activation panel, which
// the next GEMM contracts over. After each epilogue the CTAs assemble the
// next A operand from their column slices through an exchange sheet in global
// memory: each CTA stores its slice there and, behind a cluster barrier, the
// next GEMM loads the slices of the others into its shared rows, each while
// the column slice before it is multiplied. The slices travel through L2,
// the fastest path between the CTAs of a cluster on sm_120, which delivers 16
// to 21 B/clk to each multiprocessor. Every column a CTA owns -- its saved
// pre-activations and its output cotangents -- stays with that CTA through
// the whole pass, so between GEMMs only the A operands move; the head
// partials of its groups move once, into the first CTA, which forms the
// energy.
//
// Every GEMM sums its contraction in ascending order with one fused
// multiply-add per term, the head reduces by the 32-channel butterfly and the
// ascending group sum of the per-layer kernels, and every elementwise step
// evaluates the same expression on the same operands, so the energy and the
// input cotangent are bitwise those of the per-layer path for every cluster
// size.
// ---------------------------------------------------------------------------

using deepmd::FusedNetwork;
using deepmd::kFusedLayers;

template <int kWidth,
          int kCluster,
          int kThreadRows,
          int kThreadCols,
          int kWarpRows,
          int kWarpCols,
          int kMinBlocks,
          int kStages,
          int kDepth = 8,
          int kServeQuarters = 2>
struct FusedShape {
  static constexpr int width = kWidth;
  /// CTAs that split the columns of each panel between them.
  static constexpr int cluster = kCluster;
  /// Quarters of the multiprocessors that the 32-node panels of a run must
  /// cover before a single CTA per panel serves it; a smaller run leaves the
  /// device idle enough that the per-layer kernels, which spread every layer
  /// over it, finish first.
  static constexpr int serve_quarters = kServeQuarters;
  static constexpr int min_blocks = kMinBlocks;
  /// Weight slices in the ring: the one being multiplied and those ahead.
  static constexpr int stages = kStages;
  static constexpr int rows = 4 * kThreadRows * kWarpRows;
  /// Columns of every GEMM that one CTA computes.
  static constexpr int cols = 8 * kThreadCols * kWarpCols;
  static constexpr int tm = kThreadRows;
  static constexpr int tn = kThreadCols;
  /// Contraction rows of a weight slice.
  static constexpr int depth = kDepth;
  static constexpr int warp_cols = kWarpCols;
  static constexpr int threads = 32 * kWarpRows * kWarpCols;
  /// Consecutive rows of a lane: a quad, or a pair for a lane of two rows,
  /// which gives a narrow CTA twice the lanes for the same columns.
  static constexpr int row_group = kThreadRows < 4 ? kThreadRows : 4;
  static constexpr bool paired_columns = true;
  static constexpr int row_stride = rows / (kThreadRows / row_group);
  static constexpr int col_stride = cols / (kThreadCols / 4);
  static constexpr int act_stride = rows + kSkew;
  static constexpr int weight_stride = cols + kSkew;
  static constexpr int act_floats = width * act_stride;
  static constexpr int weight_floats = kStages * depth * weight_stride;
  static constexpr int input_floats = 2 * depth * act_stride;
  static constexpr size_t bytes =
      sizeof(float) * (act_floats + weight_floats + input_floats);
  static_assert(cols * kCluster == width,
                "the CTAs of a cluster split the hidden width");
  static_assert(cols % kHeadGroup == 0,
                "every CTA of a cluster owns whole head groups");
  static_assert((kThreadRows == 2 || kThreadRows % 4 == 0) &&
                    kThreadCols % 4 == 0,
                "a lane owns whole row groups and column quads");
  static_assert(rows % 32 == 0 && width % 32 == 0,
                "the panel and the head groups are whole 32-blocks");
  static_assert(kStages >= 2, "the ring holds at least one slice ahead");
  static_assert(kDepth % 8 == 0 && width % kDepth == 0,
                "the hidden contraction is whole slices");
  static_assert((width / 32) * rows <= input_floats,
                "the head partials fit the input staging");
  // Every shape fits the 99 KB of shared memory that compute capability 8.6,
  // 8.9 and 12.x let one CTA opt in to, and so every device of compute
  // capability 8.0 or later. A device that grants less, 96 KB on 7.0 and 64 KB
  // on 7.5, takes only the shapes it admits (launch_first_fit).
  static_assert(bytes <= 101376,
                "a shape fits the opt-in shared memory of 8.6, 8.9 and 12.x");
  /// The template parameters packed into one positive integer, which names
  /// the shape in a fitting-route table (fitting_route).
  static constexpr int64_t key =
      static_cast<int64_t>(kWidth) | static_cast<int64_t>(kCluster) << 9 |
      static_cast<int64_t>(kThreadRows) << 15 |
      static_cast<int64_t>(kThreadCols) << 21 |
      static_cast<int64_t>(kWarpRows) << 27 |
      static_cast<int64_t>(kWarpCols) << 33 |
      static_cast<int64_t>(kMinBlocks) << 39 |
      static_cast<int64_t>(kStages) << 45 | static_cast<int64_t>(kDepth) << 51 |
      static_cast<int64_t>(kServeQuarters) << 58;
  static_assert(kWidth < 512 && kCluster < 64 && kThreadRows < 64 &&
                    kThreadCols < 64 && kWarpRows < 64 && kWarpCols < 64 &&
                    kMinBlocks < 64 && kStages < 64 && kDepth < 128 &&
                    kServeQuarters < 16,
                "every template parameter fits its field of the key");
};

// ---------------------------------------------------------------------------
// Two-layer SwiGLU. The two halves of each affine row hold the value and
// gate. Both execution schedules use the same product order in the input
// pullback, including the seed multiplication before the sigmoid factor.
// ---------------------------------------------------------------------------

using deepmd::SwiGLUPair;

// Both row routes use 64 columns to leave register space for the
// running sum and the partial dot. The shorter tile stages two
// depth fragments at once to fill the same number of transfer lanes.
using SwiGLUShort = GemmTile<32, 64, 4, 4, 16, 2, 2, 3>;
using SwiGLUTall = GemmTile<64, 64, 8, 4, 8, 2, 2, 3>;
constexpr int kSwiGLUThreads = 256;
constexpr int kSwiGLUFragment = 8;

// The head reduction reuses h while the last gate adjoints remain in dz.
__host__ __device__ constexpr int gate_activation_words(int rows, int width) {
  constexpr int partial = kSwiGLUThreads / 32 * sizeof(double) / sizeof(float);
  return rows * width < partial ? partial : rows * width;
}

using fitting_mma::row_energy;

// Each CTA owns a complete panel through all gated layers and their VJP.
// Column j and j+H form a value/gate pair. All rows of the panel use the
// same weight load. The shared activation panel becomes the input cotangent
// of the upper layer after the head consumes its last feature.
template <int Rows>
__global__ void swiglu_network(FusedNetwork p, int width) {
  extern __shared__ float memory[];
  float* h = memory;
  float* dz = h + gate_activation_words(Rows, width);
  const int lane = threadIdx.x;
  const long base = static_cast<long>(blockIdx.x) * Rows;
  const int count = min(static_cast<long>(Rows), p.nodes - base);
  const int pair = 2 * width;
  double energy[Rows] = {};
  if (p.x) {
    for (int layer = 0; layer < p.n_layer; ++layer) {
      const bool last = layer + 1 == p.n_layer;
      // The last projection reads h and can publish its adjoint into dz.
      const bool alternate = (p.n_layer - layer) % 2 == 0;
      const auto* previous = alternate ? dz : h;
      auto* next = alternate ? h : dz;
      const int depth = layer ? width : p.din;
      for (int j = lane; j < width; j += blockDim.x) {
        float value[Rows], gate[Rows];
        float dv[Rows] = {}, dg[Rows] = {};
#pragma unroll
        for (int i = 0; i < Rows; ++i) {
          value[i] = p.b[layer] ? p.b[layer][j] : 0.f;
          gate[i] = p.b[layer] ? p.b[layer][j + width] : 0.f;
        }
        for (int first = 0; first < depth; first += kSwiGLUFragment) {
#pragma unroll
          for (int t = 0; t < kSwiGLUFragment; ++t) {
            const int k = first + t;
            if (k >= depth) {
              break;
            }
            const auto* row = p.w[layer] + static_cast<long>(k) * pair;
            const float v = row[j], g = row[j + width];
#pragma unroll
            for (int i = 0; i < Rows; ++i) {
              if (i >= count) {
                continue;
              }
              const float x = layer ? previous[i * width + k]
                                    : p.x[(base + i) * p.din_stride + k];
              dv[i] = fmaf(x, v, dv[i]);
              dg[i] = fmaf(x, g, dg[i]);
            }
          }
#pragma unroll
          for (int i = 0; i < Rows; ++i) {
            merge_fragment(value[i], dv[i]);
            merge_fragment(gate[i], dg[i]);
          }
        }
#pragma unroll
        for (int i = 0; i < Rows; ++i) {
          if (i >= count) {
            continue;
          }
          const float v = value[i], g = gate[i];
          const SwiGLUPair z(v, g);
          if (p.saved && (!last || !p.d_x)) {
            float* pre = p.saved + (layer * p.nodes + base + i) * pair + j;
            pre[0] = v;
            pre[width] = g;
          }
          if (last) {
            energy[i] += double(z.activation()) * p.w_head[j];
            if (p.d_x) {
              const float seed = float(p.d_e[base + i]) * p.w_head[j];
              z.pullback(seed, dz[i * pair + j], dz[i * pair + width + j]);
            }
          } else {
            next[i * width + j] = z.activation();
          }
        }
      }
      __syncthreads();
    }
    auto* partial = reinterpret_cast<double*>(h);
#pragma unroll
    for (int i = 0; i < Rows; ++i) {
      if (i < count) {
        row_energy(p, base + i, energy[i], partial, kSwiGLUThreads / 32);
        __syncthreads();
      }
    }
    if (!p.d_x) {
      return;
    }
  }
  for (int layer = p.n_layer - 1; layer >= 0; --layer) {
    const bool last = layer + 1 == p.n_layer;
    if (!last || !p.x) {
      for (int t = lane; t < count * width; t += blockDim.x) {
        const int i = t / width, j = t % width;
        const float* pre = p.saved + (layer * p.nodes + base + i) * pair + j;
        const SwiGLUPair z(pre[0], pre[width]);
        const float seed = last ? float(p.d_e[base + i]) * p.w_head[j] : h[t];
        z.pullback(seed, dz[i * pair + j], dz[i * pair + width + j]);
      }
      __syncthreads();
    }
    const int depth = layer ? width : p.din;
    for (int j = lane; j < depth; j += blockDim.x) {
      float acc[Rows] = {}, part[Rows] = {};
      for (int first = 0; first < pair; first += kSwiGLUFragment) {
#pragma unroll
        for (int t = 0; t < kSwiGLUFragment; ++t) {
          const int k = first + t;
          if (k >= pair) {
            break;
          }
          const float w =
              p.wt[layer][static_cast<long>(k) * p.pitch[layer] + j];
#pragma unroll
          for (int i = 0; i < Rows; ++i) {
            if (i < count) {
              part[i] = fmaf(dz[i * pair + k], w, part[i]);
            }
          }
        }
#pragma unroll
        for (int i = 0; i < Rows; ++i) {
          merge_fragment(acc[i], part[i]);
        }
      }
#pragma unroll
      for (int i = 0; i < Rows; ++i) {
        if (i >= count) {
          continue;
        }
        if (layer) {
          h[i * width + j] = acc[i];
        } else {
          p.d_x[(base + i) * p.din_stride + j] = acc[i];
        }
      }
    }
    __syncthreads();
  }
}

// Each affine map occupies one (nodes, 2 * width) sheet. The second map
// computes its input activation while loading the two halves of the first
// sheet. This keeps the original value and gate for the pullback without
// reserving a third sheet or using the descriptor as temporary storage.
template <class Tile>
struct SwiGLUStager {
  InputStager<Tile, true> value;
  InputStager<Tile, true> gate;

  __device__ SwiGLUStager(const float* pre, long row, long nodes, int width)
      : value(pre, row, nodes, width, 2 * width),
        gate(pre + width, row, nodes, width, 2 * width) {}

  __device__ void fetch(int k) {
    value.fetch(k);
    gate.fetch(k);
  }

  __device__ void commit(float (*a)[Tile::rows + kSkew]) {
    constexpr int count = TransposedSlice<Tile, Tile::rows>::count;
    float4 h[count];
#pragma unroll
    for (int s = 0; s < count; ++s) {
      const float4 v = value.v[s], g = gate.v[s];
      h[s] = make_float4(
          SwiGLUPair(v.x, g.x).activation(), SwiGLUPair(v.y, g.y).activation(),
          SwiGLUPair(v.z, g.z).activation(), SwiGLUPair(v.w, g.w).activation());
    }
    store_transposed<Tile, Tile::rows>(a, h);
  }
};

// The scalar head consumes each upper value/gate pair once. Its cotangent
// replaces that pair before the transpose reads any of the upper sheet.
__global__ void swiglu_head(FusedNetwork p, int width) {
  __shared__ double partial[kSwiGLUThreads / 32];
  const long node = blockIdx.x;
  float* pre = p.saved + ((p.n_layer - 1) * p.nodes + node) * 2 * width;
  double energy = 0.;
  for (int j = threadIdx.x; j < width; j += kSwiGLUThreads) {
    const SwiGLUPair z(pre[j], pre[j + width]);
    const float w = p.w_head[j];
    energy += double(z.activation()) * w;
    if (p.d_x) {
      z.pullback(float(p.d_e[node]) * w, pre[j], pre[j + width]);
    }
  }
  row_energy(p, node, energy, partial, kSwiGLUThreads / 32);
}

// A CTA owns one output tile, including the matching gate columns in the
// pullback of the upper map. Only that CTA reads those lower pre-activations
// during the transpose, so their cotangents can replace them in place.
template <class Tile, bool Hidden, bool Backward>
__global__ void __launch_bounds__(Tile::threads, Tile::min_blocks)
    swiglu_projection(FusedNetwork p, int width, int layer) {
  __shared__ __align__(16) GemmStorage<Tile> smem;
  const int pair = 2 * width;
  const int input = Hidden ? width : p.din;
  const int outputs = Backward ? input : pair;
  const int depth = Backward ? pair : input;
  float* sheet = p.saved + layer * p.nodes * pair;
  const LaneOrigin o = lane_origin<Tile>();
  const TileIndex tile = tile_index<Tile>(outputs);
  Accumulators<Tile> acc{};
  if constexpr (!Backward) {
#pragma unroll
    for (int j = 0; j < Tile::tn; ++j) {
      const int col = tile.col0 + accumulator_col<Tile>(o, j / 4) + j % 4;
      const float bias = p.b[layer] && col < pair ? p.b[layer][col] : 0.f;
#pragma unroll
      for (int i = 0; i < Tile::tm; ++i) {
        acc[i][j] = bias;
      }
    }
  }
  {
    WeightStager<Tile> sb(Backward ? p.wt[layer] : p.w[layer], tile.col0, depth,
                          Backward ? p.pitch[layer] : pair);
    if constexpr (Hidden && !Backward) {
      SwiGLUStager<Tile> sa(sheet - p.nodes * pair, tile.row0, p.nodes, width);
      gemm_mainloop<Tile, false, kSwiGLUFragment>(smem, sa, sb, depth, o, acc);
    } else {
      InputStager<Tile, true> sa(Backward ? sheet : p.x, tile.row0, p.nodes,
                                 depth, Backward ? pair : p.din_stride);
      gemm_mainloop<Tile, false, kSwiGLUFragment>(smem, sa, sb, depth, o, acc);
    }
  }
#pragma unroll
  for (int i = 0; i < Tile::tm; ++i) {
    const long m = tile.row0 + accumulator_row<Tile>(o, i);
    if (m >= p.nodes) {
      continue;
    }
#pragma unroll
    for (int g = 0; g < Tile::tn / 4; ++g) {
      const int n = tile.col0 + accumulator_col<Tile>(o, g);
      if (n >= outputs) {
        continue;
      }
      const float4 q = accumulator_quad<Tile>(acc, i, g);
      if constexpr (!Backward) {
        store4(sheet + m * pair + n, q);
      } else if constexpr (Hidden) {
        float* pre = sheet - p.nodes * pair + m * pair + n;
        const float4 v = load4_rw(pre);
        const float4 z = load4_rw(pre + width);
        float4 dv, dg;
        SwiGLUPair(v.x, z.x).pullback(q.x, dv.x, dg.x);
        SwiGLUPair(v.y, z.y).pullback(q.y, dv.y, dg.y);
        SwiGLUPair(v.z, z.z).pullback(q.z, dv.z, dg.z);
        SwiGLUPair(v.w, z.w).pullback(q.w, dv.w, dg.w);
        store4(pre, dv);
        store4(pre + width, dg);
      } else {
        store4(p.d_x + m * p.din_stride + n, q);
      }
    }
  }
}

/// Copy 16 bytes into shared memory, zero-filled when the source is outside
/// the operand. In an image compiled for compute capability 8.0 or later the
/// copy is asynchronous and completes at the matching ``copy_async_wait``; an
/// image compiled for compute capability 7.x copies at once, which the
/// barriers of the ring order the same way.
__device__ __forceinline__ void copy_async16(void* dst,
                                             const void* src,
                                             bool valid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" ::"r"(address),
               "l"(src), "r"(valid ? 16 : 0));
#else
  *static_cast<float4*>(dst) =
      valid ? *static_cast<const float4*>(src) : zero4();
#endif
}

__device__ __forceinline__ void copy_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int kPending>
__device__ __forceinline__ void copy_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;\n" ::"n"(kPending));
#endif
}

/// A operand of the first layer: depth columns of the row-major (nodes,
/// stride) input for the panel's rows, stored feature-major. Rows past the
/// run are clamped to its last row and depths past ``extent`` are zero. The
/// input is read through L2, since the input cotangent the kernel writes may
/// take its place (see load4_rw).
template <class S, bool kVector>
struct FusedInputColumns;

/// Vectorized float4 __ldcg path for 16-byte aligned rows: lane pairs cover
/// the 32-byte segment of one row (matching TransposedSlice) so global reads
/// coalesce into single cache sectors and the four scalar stores per quad land
/// on 32 distinct shared-memory banks.
template <class S>
struct FusedInputColumns<S, true> {
  static constexpr int quads = S::rows * S::depth / 4;
  static constexpr int count = (quads + S::threads - 1) / S::threads;
  const float* x;
  long row0;
  long nodes;
  int extent;
  int stride;
  float4 v[count];

  __device__ static int row_of(int q) { return (q / 2) % S::rows; }
  __device__ static int quad_of(int q) {
    return q % 2 + 2 * (q / (2 * S::rows));
  }

  __device__ FusedInputColumns(
      const float* x_, long row0_, long nodes_, int extent_, int stride_)
      : x(x_), row0(row0_), nodes(nodes_), extent(extent_), stride(stride_) {}

  __device__ __forceinline__ void fetch(int k0) {
#pragma unroll
    for (int s = 0; s < count; ++s) {
      const int q = threadIdx.x + s * S::threads;
      if (q < quads) {
        const long row = min(row0 + row_of(q), nodes - 1);
        const int k = k0 + 4 * quad_of(q);
        v[s] = k < extent ? load4_rw(x + row * stride + k) : zero4();
      }
    }
  }

  __device__ __forceinline__ void commit(float (*a)[S::act_stride]) {
#pragma unroll
    for (int s = 0; s < count; ++s) {
      const int q = threadIdx.x + s * S::threads;
      if (q < quads) {
        const int k = 4 * quad_of(q);
        const int r = row_of(q);
        a[k][r] = v[s].x;
        a[k + 1][r] = v[s].y;
        a[k + 2][r] = v[s].z;
        a[k + 3][r] = v[s].w;
      }
    }
  }
};

/// Scalar fallback for unaligned input rows.
template <class S>
struct FusedInputColumns<S, false> {
  static constexpr int items = S::rows * S::depth;
  static constexpr int count = (items + S::threads - 1) / S::threads;
  const float* x;
  long row0;
  long nodes;
  int extent;
  int stride;
  float v[count];

  __device__ FusedInputColumns(
      const float* x_, long row0_, long nodes_, int extent_, int stride_)
      : x(x_), row0(row0_), nodes(nodes_), extent(extent_), stride(stride_) {}

  __device__ __forceinline__ void fetch(int k0) {
#pragma unroll
    for (int s = 0; s < count; ++s) {
      const int item = threadIdx.x + s * S::threads;
      const long row = min(row0 + item / S::depth, nodes - 1);
      const int k = k0 + item % S::depth;
      v[s] = item < items && k < extent ? __ldcg(x + row * stride + k) : 0.f;
    }
  }

  __device__ __forceinline__ void commit(float (*a)[S::act_stride]) {
#pragma unroll
    for (int s = 0; s < count; ++s) {
      const int item = threadIdx.x + s * S::threads;
      if (item < items) {
        a[item % S::depth][item / S::depth] = v[s];
      }
    }
  }
};

/// B operand of one GEMM of the fused network: rows [0, rows_valid) and the
/// columns from ``col0`` below ``cols_valid`` of a row-major weight at row
/// ``pitch``, in ``slices`` depth slices.
struct FusedOperand {
  const float* base;
  int pitch;
  int col0;
  int cols_valid;
  int rows_valid;
  int slices;
};

/// GEMMs of the fused network in the order the kernel multiplies them: the
/// forward layers from the first, then the backward from the last layer down,
/// where the first layer takes one pass per block of ``width`` input columns.
__device__ __forceinline__ int fused_gemm_count(const FusedNetwork& p,
                                                int width) {
  return 2 * p.n_layer - 1 + (p.din + width - 1) / width;
}

/// Operand of GEMM ``gemm`` in the order of ``fused_gemm_count``, restricted
/// to the columns from ``col0`` of every block of ``width`` output columns.
template <class S, bool Gradient>
__device__ __forceinline__ FusedOperand fused_operand(const FusedNetwork& p,
                                                      int gemm,
                                                      int col0) {
  const int last = p.n_layer - 1;
  if (!Gradient || gemm <= last) {
    const int din = gemm == 0 ? p.din : S::width;
    return {p.w[gemm], S::width, col0,
            S::width,  din,      (din + S::depth - 1) / S::depth};
  }
  const int back = gemm - last - 1;
  const int l = back < last ? last - back : 0;
  const int pass = back < last ? 0 : back - last;
  return {p.wt[l],    p.pitch[l], pass * S::width + col0,
          p.pitch[l], S::width,   S::width / S::depth};
}

/// The weight slices of every GEMM of the network as one stream through the
/// ring, each restricted to the columns of the CTA from ``col0``. Every lane
/// walks the same sequence: the issuing cursor runs ``stages - 1`` slices
/// ahead of the consuming one, and crosses into the next GEMM as soon as the
/// current one is fully issued, so the slices of a GEMM are in flight while
/// the epilogue of the previous one runs. A lane copies the same 16-byte
/// words of every slice, ``depth`` operand rows further down each time, so it
/// keeps a source offset per word and derives the offsets anew only when the
/// stream enters the next GEMM. Rows and columns outside the operand arrive
/// as zeros.
template <class S, bool Gradient>
class WeightStream {
 public:
  using Ring = float (*)[S::depth][S::weight_stride];

  __device__ WeightStream(const FusedNetwork& p, Ring ring, int col0)
      : p_(p),
        ring_(ring),
        total_(Gradient ? fused_gemm_count(p, S::width) : p.n_layer),
        col0_(col0) {
    aim();
#pragma unroll
    for (int s = 0; s < S::stages - 1; ++s) {
      issue(s);
    }
  }

  /// Wait for the next slice, issue the slice that the ring frees in its
  /// place, and return the ring row of the waited slice. The barrier also
  /// releases the slot of the previous slice, which every lane has
  /// multiplied by then.
 __device__ __forceinline__ const float (*next()) [S::weight_stride] {
   copy_async_wait<S::stages - 2>();
   __syncthreads();
   issue((consumed_ + S::stages - 1) % S::stages);
   return ring_[consumed_++ % S::stages];
 }

 private : static constexpr int kQuads = S::cols / 4;
  static constexpr int kItems = S::depth * kQuads;
  static_assert(kItems % S::threads == 0,
                "the lanes copy the 16-byte words of a slice in whole rounds");
  static constexpr int kWords = kItems / S::threads;

  /// Row and column of word ``w`` of a slice that the lane copies.
  __device__ static int line(int w) {
    return (threadIdx.x + w * S::threads) / kQuads;
  }
  __device__ static int column(int w) {
    return 4 * ((threadIdx.x + w * S::threads) % kQuads);
  }

  /// Point the offsets at the first slice of the GEMM under the cursor.
  __device__ __forceinline__ void aim() {
    operand_ = fused_operand<S, Gradient>(p_, gemm_, col0_);
    slice_ = 0;
#pragma unroll
    for (int w = 0; w < kWords; ++w) {
      offset_[w] = line(w) * operand_.pitch + operand_.col0 + column(w);
    }
  }

  /// Issue the slice under the issuing cursor into ``slot``, or nothing past
  /// the end of the stream, and close the copy group either way, so that the
  /// group count of every lane stays aligned with the slices.
  __device__ __forceinline__ void issue(int slot) {
    if (gemm_ < total_) {
      const int k0 = slice_ * S::depth;
#pragma unroll
      for (int w = 0; w < kWords; ++w) {
        const bool valid = operand_.col0 + column(w) < operand_.cols_valid &&
                           k0 + line(w) < operand_.rows_valid;
        copy_async16(&ring_[slot][line(w)][column(w)],
                     operand_.base + (valid ? offset_[w] : 0), valid);
        offset_[w] += S::depth * operand_.pitch;
      }
      if (++slice_ == operand_.slices && ++gemm_ < total_) {
        aim();
      }
    }
    copy_async_commit();
  }

  const FusedNetwork& p_;
  Ring ring_;
  int total_;
  int col0_;
  FusedOperand operand_;  // of the GEMM under the issuing cursor
  int gemm_ = 0;
  int slice_ = 0;
  int consumed_ = 0;
  int offset_[kWords];  // of each word of the lane in the next slice
};

/// C = A @ B over ``slices`` depth slices of an A operand resident in shared
/// memory, feature-major, and the next GEMM of the stream. The closing
/// barrier releases the A operand to the caller's epilogue.
template <class S, bool Gradient>
__device__ __forceinline__ void fused_resident_gemm(
    const float (*a)[S::act_stride],
    WeightStream<S, Gradient>& stream,
    int slices,
    const LaneOrigin& o,
    Accumulators<S>& acc) {
  zero_accumulators<S>(acc);
  for (int s = 0; s < slices; ++s) {
    multiply_slice<S>(a + s * S::depth, stream.next(), o, acc);
  }
  __syncthreads();
}

/// Store quad ``v`` of feature-major shared rows at (feature n, row r).
template <class S>
__device__ __forceinline__ void store_feature_quad(float (*act)[S::act_stride],
                                                   int n,
                                                   int r,
                                                   float4 v) {
  act[n][r] = v.x;
  act[n + 1][r] = v.y;
  act[n + 2][r] = v.z;
  act[n + 3][r] = v.w;
}

template <class S>
__device__ __forceinline__ float4
load_feature_quad(const float (*act)[S::act_stride], int n, int r) {
  return make_float4(act[n][r], act[n + 1][r], act[n + 2][r], act[n + 3][r]);
}

/// Arrive on the barrier of the cluster, with release semantics: the memory
/// operations of the thread before it are visible to every thread of the
/// cluster once that thread's matching ``cluster_wait`` returns. Code compiled
/// for a virtual architecture below compute_90 has no clusters, and the
/// dispatch selects a cluster shape only for a kernel image compiled for
/// compute_90 or later. The cluster primitives are the compute capability 9.0
/// intrinsics of the CUDA runtime (sm_90_rt.h).
__device__ __forceinline__ void cluster_arrive() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  __cluster_barrier_arrive();
#else
  __trap();
#endif
}

/// Wait, with acquire semantics, until every thread of the cluster has
/// arrived on the barrier phase of this thread's last ``cluster_arrive``.
__device__ __forceinline__ void cluster_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  __cluster_barrier_wait();
#else
  __trap();
#endif
}

/// ``p`` in the shared memory of CTA ``rank`` of the cluster.
__device__ __forceinline__ float* cluster_shared(float* p, int rank) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  return static_cast<float*>(__cluster_map_shared_rank(p, rank));
#else
  __trap();
  return p;
#endif
}

/// The column slices of the A operands that the CTAs of a cluster exchange
/// between GEMMs, through the panel's rows of the (nodes, width) exchange
/// sheet, and the head partials that the first CTA collects. A single CTA
/// holds every column itself, and every step is empty.
///
/// One sheet serves every exchange of the pass, so no CTA may store its slice
/// of an exchange while another still loads the previous one. The cluster
/// barrier therefore alternates two phases per exchange. A CTA arrives on the
/// first once it has stored its slice and waits on it before it loads the
/// slices of the others, which orders every store of the exchange before every
/// load. It arrives on the second once its last load has landed in its shared
/// rows and waits on it only before it stores its slice of the next exchange,
/// which orders every load before the next stores. The pass opens with an
/// arrival on the second phase and closes with a wait on it, so no CTA exits
/// while the first one may still read its shared memory.
template <class S>
class PanelExchange {
  /// Feature quads of a slice per lane.
  static constexpr int kQuads = S::cols * S::rows / 4 / S::threads;
  static_assert(kQuads * 4 * S::threads == S::cols * S::rows &&
                    S::rows % 16 == 0 && S::cols % 8 == 0,
                "the lanes split a slice evenly");

 public:
  /// The quads of one slice that a lane carries from the sheet.
  using Quads = float4[kQuads];

  __device__ PanelExchange(float* sheet, long row0, int rows, int rank)
      : sheet_(sheet ? sheet + row0 * S::width : nullptr),
        rows_(rows),
        rank_(rank) {
    release();
  }

  /// Wait until every CTA has loaded the previous exchange out of the sheet.
  __device__ __forceinline__ void acquire() const {
    if constexpr (S::cluster > 1) {
      cluster_wait();
    }
  }

  /// Store quad ``v`` of this CTA's slice at (row r, columns [n, n + 4)).
  __device__ __forceinline__ void publish(int r, int n, float4 v) const {
    if constexpr (S::cluster > 1) {
      if (r < rows_) {
        store4(sheet_ + (long)r * S::width + n, v);
      }
    }
  }

  /// Wait until every CTA of the cluster has stored its slice.
  __device__ __forceinline__ void open() const {
    if constexpr (S::cluster > 1) {
      cluster_arrive();
      cluster_wait();
    }
  }

  /// The first peer after ``peer`` in ascending rank, skipping this CTA, or
  /// S::cluster past the last.
  __device__ __forceinline__ int after(int peer) const {
    ++peer;
    return peer == rank_ ? peer + 1 : peer;
  }

  /// Load the lane's quads of the slice of CTA ``peer``; rows past the run
  /// are zeros. Two lanes cover the 32-byte segment of one row.
  __device__ __forceinline__ void load(int peer, Quads& v) const {
#pragma unroll
    for (int s = 0; s < kQuads; ++s) {
      v[s] = row(s) < rows_ ? load4_rw(sheet_ + (long)row(s) * S::width +
                                       peer * S::cols + feature(s))
                            : zero4();
    }
  }

  /// Store the lane's quads of the slice of CTA ``peer`` feature-major. A
  /// warp stores two quads of 16 rows, which lands the four scalar stores of
  /// each quad on 32 distinct banks.
  __device__ __forceinline__ void store(float (*act)[S::act_stride],
                                        int peer,
                                        const Quads& v) const {
#pragma unroll
    for (int s = 0; s < kQuads; ++s) {
      store_feature_quad<S>(act, peer * S::cols + feature(s), row(s), v[s]);
    }
  }

  /// In the first CTA, read the (width / 32, rows) head partials of the
  /// groups that the other CTAs own, which the barrier of the seed exchange
  /// has made visible, into its own partial rows.
  __device__ __forceinline__ void collect(float* partial) const {
    if constexpr (S::cluster > 1) {
      constexpr int kOwn = S::cols / kHeadGroup * S::rows;
      constexpr int kAll = S::width / kHeadGroup * S::rows;
      if (rank_ == 0) {
        for (int item = kOwn + threadIdx.x; item < kAll; item += S::threads) {
          partial[item] = cluster_shared(partial, item / kOwn)[item];
        }
      }
    }
  }

  /// Release the sheet to the next exchange.
  __device__ __forceinline__ void release() const {
    if constexpr (S::cluster > 1) {
      cluster_arrive();
    }
  }

 private:
  /// Row and first feature of the lane's quad ``s`` within a slice.
  __device__ static int row(int s) {
    return (threadIdx.x + s * S::threads) / 2 % S::rows;
  }
  __device__ static int feature(int s) {
    const int q = threadIdx.x + s * S::threads;
    return 4 * (q % 2) + 8 * (q / (2 * S::rows));
  }

  float* sheet_;
  int rows_;
  int rank_;
};

/// C = A @ B over a resident A operand of ``width`` features. With
/// ``gather``, the A operand is that of an open exchange: the CTA's own
/// columns are in place, and the slices of the other CTAs stream in from the
/// exchange sheet in ascending column order, the contraction order, each
/// loaded while the slices before it are multiplied and stored just before
/// its first use, so the GEMM waits on the transfer of the first slice only.
/// Storing the last of them releases the sheet. Without, the operand is
/// complete already.
template <class S, bool Gradient>
__device__ __forceinline__ void fused_gathered_gemm(
    float (*act)[S::act_stride],
    WeightStream<S, Gradient>& stream,
    const PanelExchange<S>& exchange,
    bool gather,
    const LaneOrigin& o,
    Accumulators<S>& acc) {
  constexpr int kSlices = S::width / S::depth;
  if constexpr (S::cluster == 1) {
    fused_resident_gemm<S>(act, stream, kSlices, o, acc);
  } else {
    static_assert(S::cols % S::depth == 0,
                  "every column slice is whole depth slices");
    constexpr int kPerPeer = S::cols / S::depth;
    zero_accumulators<S>(acc);
    typename PanelExchange<S>::Quads incoming;
    int peer = gather ? exchange.after(-1) : S::cluster;
    if (peer < S::cluster) {
      exchange.load(peer, incoming);
    }
    for (int s = 0; s < kSlices; ++s) {
      if (s == peer * kPerPeer) {
        exchange.store(act, peer, incoming);
        peer = exchange.after(peer);
        if (peer < S::cluster) {
          exchange.load(peer, incoming);
        } else {
          exchange.release();
        }
      }
      multiply_slice<S>(act + s * S::depth, stream.next(), o, acc);
    }
    __syncthreads();
  }
}

/// e = (sum of the group partials in ascending order + b_head) +
/// bias_atom_e[atype] for the ``rows`` rows of the panel at ``row0``.
template <class S>
__device__ __forceinline__ void panel_energy(const FusedNetwork& p,
                                             const float* partial,
                                             long row0,
                                             int rows) {
  for (int r = threadIdx.x; r < rows; r += S::threads) {
    const long m = row0 + r;
    p.e[m] = head_energy(partial + r, S::rows, S::width / kHeadGroup, p.b_head,
                         atomic_bias(p.bias_atom_e, p.ntypes, p.atype[m]));
  }
}

template <class S>
constexpr int fused_min_blocks() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1000
  // Twelve-warp panels on Ampere and Hopper require more registers per
  // thread than two concurrent panels allow.
  if constexpr (S::width == 96 && S::threads == 384) {
    return 1;
  }
#endif
  return S::min_blocks;
}

template <class S, int ACT, bool Gradient = true>
__global__ void __launch_bounds__(S::threads, fused_min_blocks<S>())
    fused_network_kernel(const FusedNetwork p) {
  extern __shared__ __align__(16) float fused_smem[];
  auto act = reinterpret_cast<float (*)[S::act_stride]>(fused_smem);
  auto ring = reinterpret_cast<float (*)[S::depth][S::weight_stride]>(
      fused_smem + S::act_floats);
  auto xbuf = reinterpret_cast<float (*)[S::depth][S::act_stride]>(
      fused_smem + S::act_floats + S::weight_floats);
  // (width / 32, rows) partials of the energy head, in the input staging of
  // the first layer, which the forward has passed by then.
  float* const partial = &xbuf[0][0][0];
  const LaneOrigin o = lane_origin<S>();
  // A cluster is S::cluster consecutive CTAs of the grid, and its CTA
  // ``rank`` owns the columns from ``col0`` of every GEMM.
  const int rank = blockIdx.x % S::cluster;
  const int col0 = rank * S::cols;
  const long row0 = (long)(blockIdx.x / S::cluster) * S::rows;
  // Rows of the panel inside the run. Panel rows past it compute on the run's
  // last row, and in a cluster on zeros in the columns of the other CTAs;
  // every GEMM keeps rows apart, so their values reach only rows that are
  // never stored.
  const int rows = (int)min((long)S::rows, p.nodes - row0);
  const int last = p.n_layer - 1;
  const long sheet = p.nodes * S::width;
  float* const buffer = Gradient ? p.saved + last * sheet : p.saved;
  const PanelExchange<S> exchange(buffer, row0, rows, rank);
  Accumulators<S> acc;

  // Energy cotangent of accumulator row ``i``; rows past the run carry none.
  const auto de = [&](int i) {
    const int r = accumulator_row<S>(o, i);
    return r < rows ? (float)p.d_e[row0 + r] : 0.f;
  };

  // === Step 1. Forward through every hidden layer ===
  WeightStream<S, Gradient> stream(p, ring, col0);
  for (int l = 0; l <= last; ++l) {
    if (l == 0) {
      const bool vector_x = p.din_stride % 4 == 0 &&
                            reinterpret_cast<std::uintptr_t>(p.x) % 16 == 0;
      zero_accumulators<S>(acc);
      const int slices = (p.din + S::depth - 1) / S::depth;
      const auto run_first = [&](auto& sa) {
        sa.fetch(0);
        sa.commit(xbuf[0]);
        for (int s = 0; s < slices; ++s) {
          const bool next = s + 1 < slices;
          if (next) {
            sa.fetch((s + 1) * S::depth);
          }
          multiply_slice<S>(xbuf[s & 1], stream.next(), o, acc);
          if (next) {
            sa.commit(xbuf[(s + 1) & 1]);
          }
        }
      };
      if (vector_x) {
        FusedInputColumns<S, true> sa(p.x, row0, p.nodes, p.din, p.din_stride);
        run_first(sa);
      } else {
        FusedInputColumns<S, false> sa(p.x, row0, p.nodes, p.din, p.din_stride);
        run_first(sa);
      }
      __syncthreads();
    } else {
      exchange.open();
      fused_gathered_gemm<S>(act, stream, exchange, true, o, acc);
    }

    // Pre-activation, activation and identity residual. The last layer
    // reduces its activation against the head weight and leaves the seed
    // cotangent d_e * w_head * act'(pre + b) of the backward in its place.
    // The parameter quads are loaded before the barrier and the stores of
    // the epilogue, so that their L2 round trips overlap.
    float4 bias[S::tn / 4];
    float4 wh[S::tn / 4];
#pragma unroll
    for (int g = 0; g < S::tn / 4; ++g) {
      const int n = col0 + accumulator_col<S>(o, g);
      bias[g] = p.b[l] ? load4_ro(p.b[l] + n) : zero4();
      wh[g] = l == last ? load4_ro(p.w_head + n) : zero4();
    }
    exchange.acquire();
    // Only the residual of the first layer reads the input, and a layer has a
    // residual only when it is square, so its input rows are whole quads.
    const bool vector_input = p.din_stride % 4 == 0 &&
                              reinterpret_cast<std::uintptr_t>(p.x) % 16 == 0;
    float head[S::tm][S::tn / 4];
#pragma unroll
    for (int i = 0; i < S::tm; ++i) {
      const int r = accumulator_row<S>(o, i);
      const long mc = row0 + min(r, rows - 1);
#pragma unroll
      for (int g = 0; g < S::tn / 4; ++g) {
        const int n = col0 + accumulator_col<S>(o, g);
        const float4 z = accumulator_quad<S>(acc, i, g);
        if (Gradient && l < last && r < rows) {
          store4(p.saved + l * sheet + mc * S::width + n, z);
        }
        float4 v = act_value4<ACT>(add4(z, bias[g]));
        if (p.residual[l]) {
          float4 rv;
          if (l > 0) {
            rv = load_feature_quad<S>(act, n, r);
          } else if (vector_input) {
            rv = load4_rw(p.x + mc * p.din_stride + n);
          } else {
            const float* xr = p.x + mc * p.din_stride + n;
            rv = make_float4(__ldcg(xr), __ldcg(xr + 1), __ldcg(xr + 2),
                             __ldcg(xr + 3));
          }
          v = add4_rn(v, rv);
        }
        if (l == last) {
          float q = v.x * wh[g].x;
          q = fmaf(v.y, wh[g].y, q);
          q = fmaf(v.z, wh[g].z, q);
          head[i][g] = fmaf(v.w, wh[g].w, q);
          if constexpr (!Gradient) {
            continue;
          }
          const float4 dh = scale4(de(i), wh[g]);
          const float4 slope = act_derivative4<ACT>(add4(z, bias[g]));
          v = make_float4(dh.x * slope.x, dh.y * slope.y, dh.z * slope.z,
                          dh.w * slope.w);
        }
        store_feature_quad<S>(act, n, r, v);
        exchange.publish(r, n, v);
      }
    }
    if (l < last) {
      continue;
    }

    // === Step 2. Energy head: 32-channel group partials, ascending groups ===
    // Each CTA reduces the groups of its own columns; the first CTA of a
    // cluster collects those of the others once the seed exchange opens and
    // sums every group in order.
#pragma unroll
    for (int i = 0; i < S::tm; ++i) {
      const int r = accumulator_row<S>(o, i);
#pragma unroll
      for (int g = 0; g < S::tn / 4; ++g) {
        float q = head[i][g];
        q += __shfl_xor_sync(0xffffffffu, q, lane_col_stride<S>(1));
        q += __shfl_xor_sync(0xffffffffu, q, lane_col_stride<S>(2));
        q += __shfl_xor_sync(0xffffffffu, q, lane_col_stride<S>(4));
        if (lane_col<S>(threadIdx.x % 32) == 0) {
          partial[((col0 + accumulator_col<S>(o, g)) / kHeadGroup) * S::rows +
                  r] = q;
        }
      }
    }
  }

  const auto finish_head = [&] {
    exchange.collect(partial);
    __syncthreads();
    if (rank == 0) {
      panel_energy<S>(p, partial, row0, rows);
    }
  };
  if constexpr (!Gradient) {
    // No seed exchange follows the head. All peers must keep their
    // shared partials alive until the first CTA has collected them.
    exchange.open();
    finish_head();
    exchange.release();
  }

  // === Step 3. Backward from the seed cotangent to the input ===
  for (int l = Gradient ? last : -1; l >= 0; --l) {
    const int din = l == 0 ? p.din : S::width;
    const int passes = (din + S::width - 1) / S::width;
    for (int pass = 0; pass < passes; ++pass) {
      const int n0 = pass * S::width + col0;
      if (pass == 0) {
        exchange.open();
        if (l == last) {
          finish_head();
        }
      }
      fused_gathered_gemm<S>(act, stream, exchange, pass == 0, o, acc);

      // The global operands of the epilogue: the bias of the layer below,
      // and per quad the factor of the identity residual -- the head weight
      // at the last layer, which the energy cotangent scales, and below it
      // the output cotangent that replaced the pre-activation sheet of the
      // layer -- and the stored pre-activation of the layer below. A tile of
      // at most 16 accumulators in a CTA of at most 256 threads loads the
      // operands of every quad before the barrier and its stores, as the
      // forward loads its parameters, so that their round trips overlap each
      // other and the wait of a cluster; every other shape loads those of
      // each quad where it uses them. The two placements compute the same
      // values; the split keeps every shape within its register budget
      // without spills on sm_80, sm_90 and sm_120.
      const float* bb = l > 0 ? p.b[l - 1] : nullptr;
      float4 bias[S::tn / 4];
#pragma unroll
      for (int g = 0; g < S::tn / 4; ++g) {
        bias[g] = bb ? load4_ro(bb + n0 + accumulator_col<S>(o, g)) : zero4();
      }
      float4 factor[S::tm][S::tn / 4];
      float4 pre[S::tm][S::tn / 4];
      const auto load_operands = [&](int i, int g) {
        const int n = n0 + accumulator_col<S>(o, g);
        const long mc = row0 + min(accumulator_row<S>(o, i), rows - 1);
        factor[i][g] = !p.residual[l] ? zero4()
                       : l == last
                           ? load4_ro(p.w_head + n)
                           : load4_rw(p.saved + l * sheet + mc * S::width + n);
        pre[i][g] =
            l > 0 ? load4_rw(p.saved + (l - 1) * sheet + mc * S::width + n)
                  : zero4();
      };
      constexpr bool kAhead = S::tm * S::tn <= 16 && S::threads <= 256;
      if constexpr (kAhead) {
#pragma unroll
        for (int i = 0; i < S::tm; ++i) {
#pragma unroll
          for (int g = 0; g < S::tn / 4; ++g) {
            load_operands(i, g);
          }
        }
      }
      if (l > 0) {
        exchange.acquire();
      }
      const bool vector_output =
          p.din_stride % 4 == 0 &&
          reinterpret_cast<std::uintptr_t>(p.d_x) % 16 == 0;
#pragma unroll
      for (int i = 0; i < S::tm; ++i) {
        const int r = accumulator_row<S>(o, i);
        const long mc = row0 + min(r, rows - 1);
#pragma unroll
        for (int g = 0; g < S::tn / 4; ++g) {
          const int n = n0 + accumulator_col<S>(o, g);
          if constexpr (!kAhead) {
            load_operands(i, g);
          }
          float4 v = accumulator_quad<S>(acc, i, g);
          if (p.residual[l]) {
            // v + d_e * w_head with one rounding, as the per-layer path forms
            // it; below the last layer the scale of one leaves a plain sum.
            v = fma4(l == last ? de(i) : 1.f, factor[i][g], v);
          }
          if (l > 0) {
            // dpre of the layer below, from its stored pre-activation, which
            // the cotangent then replaces.
            const float4 slope = act_derivative4<ACT>(add4(pre[i][g], bias[g]));
            const float4 dpre = make_float4(v.x * slope.x, v.y * slope.y,
                                            v.z * slope.z, v.w * slope.w);
            store_feature_quad<S>(act, n, r, dpre);
            exchange.publish(r, n, dpre);
            if (p.residual[l - 1] && r < rows) {
              store4(p.saved + (l - 1) * sheet + mc * S::width + n, v);
            }
          } else if (r < rows && n < p.din) {
            float* out = p.d_x + mc * p.din_stride + n;
            if (vector_output) {
              if (n + 4 > p.din) {
                if (n + 1 >= p.din) {
                  v.y = 0.f;
                }
                if (n + 2 >= p.din) {
                  v.z = 0.f;
                }
                if (n + 3 >= p.din) {
                  v.w = 0.f;
                }
              }
              store4(out, v);
            } else {
              const float c[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
              for (int q = 0; q < 4; ++q) {
                if (n + q < p.din) {
                  out[q] = c[q];
                }
              }
            }
          }
        }
      }
    }
  }
  exchange.acquire();
}

/// Destinations of the transposed weight sheets of one network, passed by
/// value so that a captured launch carries them in its parameters.
struct TransposedSheets {
  float* wt[kFusedLayers];
};

using deepmd::kTransposeTile;

/// A single launch transposes every layer into its own zero-padded sheet.
/// The input layer and the hidden layers can have different row counts.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
#define DP_FITTING_PARAM const
#else
#define DP_FITTING_PARAM const __grid_constant__
#endif
__global__ void transpose_weights_kernel(DP_FITTING_PARAM FusedNetwork p,
                                         int width,
                                         int hidden,
                                         DP_FITTING_PARAM TransposedSheets
                                             sheets) {
#undef DP_FITTING_PARAM
  const int l = blockIdx.z;
  const int din = l == 0 ? p.din : hidden;
  const int row = blockIdx.x * kTransposeTile;
  const int col = blockIdx.y * kTransposeTile;
  if (row < p.pitch[l]) {
    deepmd::transpose_tile(p.w[l], sheets.wt[l], din, width, width, p.pitch[l],
                           row, col);
  }
}

// ---------------------------------------------------------------------------
// Launch.
// ---------------------------------------------------------------------------

using deepmd::FittingNetwork;

// Positive keys identify measured fused shapes.
constexpr int64_t kFittingPerLayer = -1;
constexpr int64_t kFittingRules = 0;

/// The tiles break even at four and a half small CTAs per SM on the fitting
/// shapes of the DPA4C presets on sm_120.
long small_tile_capacity(long sms) { return 9 * sms / 2; }

/// Last run size whose complete grid fits the small-tile budget.
template <class Tile>
long small_tile_limit(long sms, long width) {
  return Tile::rows * (small_tile_capacity(sms) / ceil_div(width, Tile::cols));
}

template <typename Fn>
void dispatch_tile(long nodes, int width, Fn&& launch) {
  const long sms = deepmd::current_device_caps().sm_count;
  if (SmallTile::blocks(nodes, width) <= small_tile_capacity(sms)) {
    launch(SmallTile{});
  } else {
    launch(LargeTile{});
  }
}

constexpr std::array<int64_t, 5> kSwiGLURows = {1, 2, 4, SwiGLUShort::rows,
                                                SwiGLUTall::rows};

/// The tiled pullback produces one column per hidden channel, half the
/// number of columns of the value/gate projection.
int64_t swiglu_rule(long nodes, int width, bool tiled) {
  const long sms = deepmd::current_device_caps().sm_count;
  if (nodes <= sms) {
    return 1;
  }
  if (nodes <= 2 * sms) {
    return 2;
  }
  if (!tiled) {
    return 4;
  }
  return SwiGLUShort::blocks(nodes, width) <= small_tile_capacity(sms)
             ? SwiGLUShort::rows
             : SwiGLUTall::rows;
}

template <class Tile>
void launch_swiglu_tiles(cudaStream_t stream,
                         const FusedNetwork& p,
                         int width) {
  const unsigned forward = Tile::blocks(p.nodes, 2 * width);
  swiglu_projection<Tile, false, false>
      <<<forward, Tile::threads, 0, stream>>>(p, width, 0);
  for (int l = 1; l < p.n_layer; ++l) {
    swiglu_projection<Tile, true, false>
        <<<forward, Tile::threads, 0, stream>>>(p, width, l);
  }
  swiglu_head<<<p.nodes, kSwiGLUThreads, 0, stream>>>(p, width);
  if (!p.d_x) {
    return;
  }
  for (int l = p.n_layer - 1; l > 0; --l) {
    swiglu_projection<Tile, true, true>
        <<<Tile::blocks(p.nodes, width), Tile::threads, 0, stream>>>(p, width,
                                                                     l);
  }
  swiglu_projection<Tile, false, true>
      <<<Tile::blocks(p.nodes, p.din), Tile::threads, 0, stream>>>(p, width, 0);
}

void launch_swiglu_panels(cudaStream_t stream,
                          const FusedNetwork& p,
                          int width,
                          int64_t route) {
  const auto panel = [&](auto rows) {
    constexpr int r = decltype(rows)::value;
    const int sheets = p.d_x ? 3 : (p.n_layer > 2 ? 2 : 1);
    const int bytes =
        (gate_activation_words(r, width) + (sheets - 1) * r * width) *
        sizeof(float);
    swiglu_network<r>
        <<<ceil_div(p.nodes, r), kSwiGLUThreads, bytes, stream>>>(p, width);
  };
  if (route == 1) {
    panel(std::integral_constant<int, 1>{});
  } else if (route == 2) {
    panel(std::integral_constant<int, 2>{});
  } else {
    panel(std::integral_constant<int, 4>{});
  }
}

}  // namespace

cudaError_t deepmd::launch_swiglu(cudaStream_t stream,
                                  const FusedNetwork& p,
                                  int width,
                                  int64_t route) {
  // A tiled forward uses both value/gate sheets. Only a seeded pullback
  // overwrites them with cotangents and reads the packed transpose.
  const bool tiled = p.x && width % 4 == 0 && p.din % 4 == 0 &&
                     p.din_stride % 4 == 0 &&
                     reinterpret_cast<std::uintptr_t>(p.x) % 16 == 0 &&
                     reinterpret_cast<std::uintptr_t>(p.d_x) % 16 == 0 &&
                     reinterpret_cast<std::uintptr_t>(p.wt[0]) % 16 == 0;
  if (route == kFittingRules) {
    route = swiglu_rule(p.nodes, width, tiled);
  }
  if (!tiled || route <= 4) {
    // The panel keeps both activations on chip. A tiled run sharing its
    // workspace may be shorter and need fewer rows than this panel run.
    FusedNetwork panel = p;
    if (!p.d_x) {
      panel.saved = nullptr;
    }
    launch_swiglu_panels(stream, panel, width, route);
  } else if (route == SwiGLUShort::rows) {
    launch_swiglu_tiles<SwiGLUShort>(stream, p, width);
  } else {
    launch_swiglu_tiles<SwiGLUTall>(stream, p, width);
  }
  return cudaGetLastError();
}

namespace {

/// Column tiles of a GEMM with ``width`` outputs under its routed tile.
long column_tiles(long nodes, int width) {
  long tiles = 0;
  dispatch_tile(nodes, width, [&](auto tile) {
    tiles = ceil_div(width, decltype(tile)::cols);
  });
  return tiles;
}

/// Launch one forward layer. Returns whether the energy still needs
/// head_finalize_kernel, which is the case when the last layer is wider than
/// a tile.
bool launch_layer_forward(cudaStream_t stream,
                          const LayerForward& p,
                          long act) {
  bool finalize = false;
  dispatch_tile(p.nodes, p.dout, [&](auto tile) {
    using Tile = decltype(tile);
    const unsigned grid = Tile::blocks(p.nodes, p.dout);
    const bool vector =
        p.x_stride % 4 == 0 && reinterpret_cast<std::uintptr_t>(p.x) % 16 == 0;
    dispatch_fitting_activation<true>(act, [&](auto tag) {
      constexpr int kAct = decltype(tag)::value;
      if (vector) {
        layer_forward_kernel<Tile, kAct, true>
            <<<grid, Tile::threads, 0, stream>>>(p);
      } else {
        layer_forward_kernel<Tile, kAct, false>
            <<<grid, Tile::threads, 0, stream>>>(p);
      }
    });
    finalize = p.y == nullptr && p.dout > Tile::cols;
  });
  return finalize;
}

void launch_layer_backward(cudaStream_t stream,
                           const LayerBackward& p,
                           Cotangent source,
                           long act) {
  // An input of zero width has no cotangent to compute.
  if (p.din == 0) {
    return;
  }
  dispatch_tile(p.nodes, p.din, [&](auto tile) {
    using Tile = decltype(tile);
    const unsigned grid = Tile::blocks(p.nodes, p.din);
    dispatch_fitting_activation<true>(act, [&](auto tag) {
      constexpr int kAct = decltype(tag)::value;
      switch (source) {
        case Cotangent::kHead:
          layer_backward_kernel<Tile, kAct, Cotangent::kHead>
              <<<grid, Tile::threads, 0, stream>>>(p);
          break;
        case Cotangent::kChain:
          layer_backward_kernel<Tile, kAct, Cotangent::kChain>
              <<<grid, Tile::threads, 0, stream>>>(p);
          break;
        case Cotangent::kFormed:
          layer_backward_kernel<Tile, kAct, Cotangent::kFormed>
              <<<grid, Tile::threads, 0, stream>>>(p);
          break;
      }
    });
  });
}

}  // namespace

namespace {

/// Whether `t` is a contiguous tensor of `dtype` on the current CUDA device,
/// or empty when `optional`.
bool resident_parameter(const torch::Tensor& t,
                        at::ScalarType dtype,
                        bool optional) {
  if (optional && t.numel() == 0) {
    return true;
  }
  return t.is_cuda() && t.get_device() == c10::cuda::current_device() &&
         t.is_contiguous() && t.scalar_type() == dtype;
}

bool aligned_parameter(const torch::Tensor& t) {
  return t.numel() == 0 ||
         reinterpret_cast<std::uintptr_t>(t.data_ptr()) % 16 == 0;
}

/// Vectorized panels require aligned addresses. A partial vector at a
/// row boundary selects the scalar path.
void check_weights(const std::vector<torch::Tensor>& ws) {
  TORCH_CHECK(!ws.empty(), "graph_fitting: the network has no layer");
  for (size_t l = 0; l < ws.size(); ++l) {
    TORCH_CHECK(resident_parameter(ws[l], torch::kFloat32, false) &&
                    aligned_parameter(ws[l]) && ws[l].dim() == 2,
                "graph_fitting: the weight of layer ", l,
                " must be a contiguous, 16-byte aligned fp32 matrix on the "
                "current CUDA device");
  }
}

/// `check_weights` together with the biases, the residual flags and the head
/// weight, which the kernels read like the weights.
void check_parameters(const std::vector<torch::Tensor>& ws,
                      const std::vector<torch::Tensor>& bs,
                      const std::vector<int64_t>& resnets,
                      const torch::Tensor& w_head,
                      int columns = 1) {
  check_weights(ws);
  check_fitting_layout(ws, bs, resnets, w_head, columns);
  for (const auto& b : bs) {
    TORCH_CHECK(
        resident_parameter(b, torch::kFloat32, true) && aligned_parameter(b),
        "graph_fitting: expected an aligned CUDA FP32 bias or timestep");
  }
  TORCH_CHECK(resident_parameter(w_head, torch::kFloat32, false) &&
                  aligned_parameter(w_head),
              "graph_fitting: expected an aligned CUDA FP32 head");
}

/// `check_parameters` together with the head bias and the per-type energy
/// bias of a pass that forms the energy.
void check_energy_parameters(const FittingNetwork& network) {
  const auto& b_head = network.b_head;
  const auto& bias_atom_e = network.bias_atom_e;
  check_parameters(network.ws, network.bs, network.resnets, network.w_head,
                   network.plan.columns_per_channel);
  TORCH_CHECK(
      resident_parameter(b_head, torch::kFloat32, true) && b_head.numel() <= 1,
      "graph_fitting: the head bias must be empty or a single fp32 "
      "value on the current CUDA device");
  TORCH_CHECK(bias_atom_e.dim() == 1 &&
                  resident_parameter(bias_atom_e, torch::kFloat64, false),
              "graph_fitting: bias_atom_e must be a contiguous fp64 vector on "
              "the current CUDA device");
}

// Tiled FP32 fallback for variable-width gates, networks exceeding the
// fused parameter block, and rows with a partial vector. Each slab reuses
// the per-layer activation slots, including when x and d_x alias.
void linear(bool reverse,
            int nodes,
            int din,
            int dout,
            int stride,
            const float* weight,
            const float* input,
            float* output,
            bool residual = false) {
  const float alpha = 1.f, beta = residual ? 1.f : 0.f;
  TORCH_CUDABLAS_CHECK(cublasGemmEx(
      at::cuda::getCurrentCUDABlasHandle(), reverse ? CUBLAS_OP_T : CUBLAS_OP_N,
      CUBLAS_OP_N, reverse ? din : dout, nodes, reverse ? dout : din, &alpha,
      weight, CUDA_R_32F, dout, input, CUDA_R_32F, reverse ? dout : stride,
      &beta, output, CUDA_R_32F, reverse ? stride : dout,
      CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
}

__global__ void layer_output(LayerForward p, int act, float* rows) {
  const long n = blockIdx.x, base = n * p.dout;
  const bool gated = act == kFittingSwiGLU;
  const int width = gated ? p.dout / 2 : p.dout;
  double sum = 0.;
  for (int j = threadIdx.x; j < width; j += blockDim.x) {
    auto affine = [&](int c) {
      float z = rows[base + c] + (p.b ? p.b[c] : 0.f);
      if (p.pre) {
        p.pre[base + c] = z;
      }
      return z;
    };
    const float z = affine(j);
    const float value =
        gated ? SwiGLUPair(z, affine(j + width)).activation()
              : deepmd::activation(act, z).x * (p.dt ? p.dt[j] : 1.f) +
                    (p.residual ? p.x[n * p.x_stride + j] : 0.f);
    if (p.y) {
      rows[base + j] = value;
    } else {
      sum += double(value) * p.w_head[j];
    }
  }
  if (!p.y) {
    __shared__ double partial[kSwiGLUThreads / 32];
    row_energy(p, n, sum, partial, kSwiGLUThreads / 32);
  }
}

__global__ void layer_cotangent(LayerBackward p, int act, float* dz) {
  const long n = blockIdx.x, base = n * p.dout;
  const bool gated = act == kFittingSwiGLU;
  const int width = gated ? p.dout / 2 : p.dout;
  for (int j = threadIdx.x; j < width; j += blockDim.x) {
    const float g = p.dh ? p.dh[n * width + j] : float(p.d_e[n]) * p.w_head[j];
    if (p.residual) {
      p.out[n * p.out_stride + j] = g;
    }
    if (gated) {
      SwiGLUPair(p.pre[base + j], p.pre[base + width + j])
          .pullback(g, dz[base + j], dz[base + width + j]);
    } else {
      dz[base + j] =
          (p.dt ? g * p.dt[j] : g) * deepmd::activation(act, p.pre[base + j]).y;
    }
  }
}

// Evaluate the network over one contiguous run of nodes. Every full-width
// tensor is indexed from the run's first node, so the same code serves the
// whole node axis and a single tile of it. ``saved`` and ``activation`` are
// 16-byte aligned and sized for the run, not for the system.
void fitting_forward_range(cudaStream_t stream,
                           const FittingNetwork& network,
                           const float* x,
                           long input_width,
                           const long* atype,
                           long run_nodes,
                           float* saved,
                           float* const activation[2],
                           double* e,
                           long input_stride = -1) {
  const auto& plan = network.plan;
  const auto& ws = network.ws;
  const auto& bs = network.bs;
  const float* cur = x;
  int din = (int)input_width;
  int x_stride = (int)(input_stride >= 0 ? input_stride : input_width);
  LayerForward p{};
  p.w_head = network.w_head.data_ptr<float>();
  p.b_head =
      network.b_head.numel() ? network.b_head.data_ptr<float>() : nullptr;
  p.bias_atom_e = network.bias_atom_e.data_ptr<double>();
  p.ntypes = network.bias_atom_e.numel();
  p.atype = atype;
  p.e = e;
  p.nodes = run_nodes;
  bool finalize = false;
  for (int l = 0; l < plan.n_layer; ++l) {
    const int dout = (int)ws[l].size(1);
    const bool last = l == plan.n_layer - 1;
    p.x = cur;
    p.w = ws[l].data_ptr<float>();
    p.b = bs[l].numel() ? bs[l].data_ptr<float>() : nullptr;
    p.dt = has_timestep(bs[l]) ? p.b + dout : nullptr;
    p.pre = saved ? saved + plan.offset[l] * run_nodes : nullptr;
    // The last layer stores no activation; its slot, which it does not read,
    // holds the partial head dots instead.
    p.y = last ? nullptr : activation[l & 1];
    p.head_partial = last ? activation[l & 1] : nullptr;
    p.din = din;
    p.x_stride = x_stride;
    p.dout = dout;
    p.residual = network.resnets[l] && dout == din;
    if (plan.gated() || !plan.vector_rows) {
      auto* rows = activation[l & 1];
      linear(false, run_nodes, din, dout, x_stride, p.w, cur, rows);
      layer_output<<<run_nodes, kSwiGLUThreads, 0, stream>>>(p, network.act,
                                                             rows);
    } else {
      finalize = launch_layer_forward(stream, p, network.act);
    }
    FITTING_CHECK_LAUNCH("graph_fitting layer");
    cur = p.y;
    din = dout / plan.columns_per_channel;
    x_stride = dout;
  }
  if (finalize) {
    head_finalize_kernel<<<ceil_div(run_nodes, 256), 256, 0, stream>>>(
        run_nodes, (int)ceil_div(din, kHeadGroup), p.head_partial, p.b_head,
        p.bias_atom_e, p.ntypes, atype, e);
    FITTING_CHECK_LAUNCH("graph_fitting head");
  }
}

// Propagate the head cotangent of one run of nodes back to the input. ``dh``
// and ``dh_next`` are 16-byte aligned (run, width_max) scratch, written from
// the last layer down: ``dh`` is needed by networks of two or more layers and
// ``dh_next`` by networks of three or more. ``d_x`` is indexed from the run's
// first node.
void fitting_backward_range(cudaStream_t stream,
                            const FittingLayerPlan& plan,
                            const double* d_e,
                            const float* saved,
                            const std::vector<torch::Tensor>& ws,
                            const std::vector<torch::Tensor>& bs,
                            const std::vector<int64_t>& resnets,
                            const torch::Tensor& w_head,
                            int64_t act,
                            long run_nodes,
                            float* dh,
                            float* dh_next,
                            float* d_x,
                            long input_stride = -1) {
  // Layer l writes its input cotangent to the slot its successor did not
  // write, or to d_x for the first layer. Above a layer without identity
  // residual whose GEMM spans several column tiles it writes that layer's dpre
  // instead, so the dpre is formed once rather than once per column tile. A
  // GEMM of a single column tile forms its dpre once in its pipelined main
  // loop, which costs less than forming it in this epilogue.
  const auto residual = [&](int l) {
    return resnets[l] && ws[l].size(0) == ws[l].size(1);
  };
  float* const slot[2] = {dh, dh_next};
  LayerBackward p{};
  p.d_e = d_e;
  p.w_head = w_head.data_ptr<float>();
  p.nodes = run_nodes;
  Cotangent source = Cotangent::kHead;
  for (int l = plan.n_layer - 1; l >= 0; --l) {
    const bool emit = l > 0 && !residual(l - 1) &&
                      column_tiles(run_nodes, (int)ws[l - 1].size(0)) > 1;
    p.pre = saved + plan.offset[l] * run_nodes;
    p.b = bs[l].numel() ? bs[l].data_ptr<float>() : nullptr;
    p.w = ws[l].data_ptr<float>();
    p.dt = has_timestep(bs[l]) ? p.b + ws[l].size(1) : nullptr;
    p.out = l > 0 ? slot[(plan.n_layer - 1 - l) & 1] : d_x;
    p.below_pre = emit ? saved + plan.offset[l - 1] * run_nodes : nullptr;
    p.below_b =
        emit && bs[l - 1].numel() ? bs[l - 1].data_ptr<float>() : nullptr;
    p.below_dt = emit && has_timestep(bs[l - 1]) ? p.below_b + ws[l - 1].size(1)
                                                 : nullptr;
    p.din = (int)ws[l].size(0);
    p.out_stride =
        l > 0 ? p.din : (int)(input_stride >= 0 ? input_stride : p.din);
    p.dout = (int)ws[l].size(1);
    p.residual = residual(l) ? 1 : 0;
    if (plan.gated() || !plan.vector_rows) {
      // dpre occupies slot 0. The narrow upstream cotangent in slot 1
      // remains live until every value and gate pair has consumed it.
      p.out = l ? dh_next : d_x;
      layer_cotangent<<<run_nodes, kSwiGLUThreads, 0, stream>>>(p, act, dh);
      linear(true, run_nodes, p.din, p.dout, p.out_stride, p.w, dh, p.out,
             p.residual);
    } else {
      launch_layer_backward(stream, p, source, act);
    }
    FITTING_CHECK_LAUNCH("graph_fitting backward layer");
    p.dh = p.out;
    source = emit ? Cotangent::kFormed : Cotangent::kChain;
  }
}

/// Launch configuration of ``panels`` panels under shape S: one CTA per
/// panel, in clusters of S::cluster consecutive CTAs. ``cluster`` holds the
/// cluster attribute that the configuration points to.
template <class S>
cudaLaunchConfig_t fused_launch_config(long panels,
                                       cudaStream_t stream,
                                       cudaLaunchAttribute* cluster) {
  cluster->id = cudaLaunchAttributeClusterDimension;
  cluster->val.clusterDim.x = S::cluster;
  cluster->val.clusterDim.y = 1;
  cluster->val.clusterDim.z = 1;
  cudaLaunchConfig_t config{};
  config.gridDim = dim3((unsigned)(panels * S::cluster));
  config.blockDim = dim3(S::threads);
  config.dynamicSmemBytes = S::bytes;
  config.stream = stream;
  config.attrs = cluster;
  config.numAttrs = S::cluster > 1 ? 1 : 0;
  return config;
}

/// Opt the kernel of shape S into its dynamic shared memory and, for a
/// cluster above the portable size of eight, into non-portable cluster sizes,
/// up to the largest cluster that the device launches.
template <class S>
cudaError_t set_fused_attributes(void (*kernel)(FusedNetwork)) {
  if constexpr (S::cluster > 8) {
    const cudaError_t error = cudaFuncSetAttribute(
        kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    if (error != cudaSuccess) {
      return error;
    }
  }
  return cudaFuncSetAttribute(
      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)S::bytes);
}

/// `set_fused_attributes` for a launch, which fails when the device refuses
/// them.
template <class S>
void configure_fused_kernel(void (*kernel)(FusedNetwork)) {
  const cudaError_t error = set_fused_attributes<S>(kernel);
  if (error != cudaSuccess) {
    // The refusal is cleared, so that no later launch check reports it.
    (void)cudaGetLastError();
    TORCH_CHECK(false,
                "graph_fitting fused network: cannot configure "
                "clusters of ",
                S::cluster, " CTAs with ", S::bytes,
                " bytes of dynamic shared memory: ", cudaGetErrorString(error));
  }
}

/// Whether a query of the fused kernel succeeded. A refused query leaves its
/// error behind, which is cleared, so that the shape it asked about is merely
/// not used.
bool accepted(cudaError_t error) {
  if (error == cudaSuccess) {
    return true;
  }
  (void)cudaGetLastError();
  return false;
}

// Minimum device resources across both strict activations. A refused
// query reports zero capacity so execution can use the per-layer route.
struct FusedCapacity {
  int version;   // Selected PTX architecture, possibly below the device.
  int clusters;  // Concurrent clusters on the device for a clustered shape.
  int resident;  // Active CTAs per SM for a single-CTA shape.
};

template <class S>
FusedCapacity fused_capacity() {
  static std::mutex mutex;
  static std::map<c10::DeviceIndex, FusedCapacity> capacities;
  const c10::DeviceIndex device = c10::cuda::current_device();
  const std::lock_guard<std::mutex> lock(mutex);
  const auto known = capacities.find(device);
  if (known != capacities.end()) {
    return known->second;
  }
  FusedCapacity capacity{std::numeric_limits<int>::max(), 0,
                         S::cluster == 1 ? std::numeric_limits<int>::max() : 0};
  const auto kernels = {fused_network_kernel<S, kFittingTanh>,
                        fused_network_kernel<S, kFittingSilu>};
  for (auto kernel : kernels) {
    cudaFuncAttributes attributes{};
    const bool known = accepted(cudaFuncGetAttributes(&attributes, kernel));
    capacity.version =
        std::min(capacity.version, known ? attributes.ptxVersion : 0);
    if constexpr (S::cluster == 1) {
      int resident = 0;
      if (!accepted(set_fused_attributes<S>(kernel)) ||
          !accepted(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
              &resident, kernel, S::threads, S::bytes))) {
        resident = 0;
      }
      capacity.resident = std::min(capacity.resident, resident);
    }
  }
  int cluster_launch = 0;
  const bool launches_clusters =
      accepted(cudaDeviceGetAttribute(&cluster_launch, cudaDevAttrClusterLaunch,
                                      device)) &&
      cluster_launch != 0;
  if (S::cluster > 1 && launches_clusters && capacity.version >= 90) {
    capacity.clusters = std::numeric_limits<int>::max();
    for (auto kernel : kernels) {
      cudaLaunchAttribute cluster;
      const cudaLaunchConfig_t config =
          fused_launch_config<S>(1, nullptr, &cluster);
      int largest = 0;
      int clusters = 0;
      if (!accepted(set_fused_attributes<S>(kernel)) ||
          !accepted(cudaOccupancyMaxPotentialClusterSize(&largest, kernel,
                                                         &config)) ||
          largest < S::cluster ||
          !accepted(
              cudaOccupancyMaxActiveClusters(&clusters, kernel, &config))) {
        clusters = 0;
      }
      capacity.clusters = std::min(capacity.clusters, clusters);
    }
  }
  capacities.emplace(device, capacity);
  return capacity;
}

/// Launch the first of ``shapes`` that takes a run of ``panels`` panels: of
/// the shapes whose dynamic shared memory the device lets one CTA opt in to,
/// a cluster shape when the device keeps a cluster per panel resident at once,
/// a single-CTA shape unconditionally. Returns whether a shape launched.
template <typename Fn, class... Shapes>
bool launch_first_fit(long panels, Fn&& launch, Shapes... shapes) {
  const auto take = [&](auto shape) {
    using S = decltype(shape);
    if (S::bytes >
        at::cuda::getCurrentDeviceProperties()->sharedMemPerBlockOptin) {
      return false;
    }
    if constexpr (S::cluster > 1) {
      if (fused_capacity<S>().clusters < panels) {
        return false;
      }
    }
    launch(shape);
    return true;
  };
  return (take(shapes) || ...);
}

/// A list of fused shapes.
template <class... Shapes>
struct ShapeList {};

/// launch_first_fit over the shapes of a list.
template <typename Fn, class... Shapes>
bool launch_first_listed(long panels, Fn&& launch, ShapeList<Shapes...>) {
  return launch_first_fit(panels, launch, Shapes{}...);
}

/// The fused shapes compiled for a hidden width, in the order of the dispatch:
/// the latency shapes, the largest cluster first, then the throughput shapes.
template <int W>
struct FusedShapes;
template <>
struct FusedShapes<64> {
  using Latency = ShapeList<FusedShape<64, 2, 2, 4, 4, 1, 1, 4, 32>,
                            FusedShape<64, 1, 4, 4, 2, 2, 1, 8>>;
  using Throughput = ShapeList<FusedShape<64, 1, 4, 4, 2, 2, 4, 3>,
                               FusedShape<64, 1, 4, 4, 4, 2, 2, 2, 16>>;
};
template <>
struct FusedShapes<96> {
  using Latency = ShapeList<FusedShape<96, 3, 2, 4, 4, 1, 1, 4, 32>,
                            FusedShape<96, 1, 4, 4, 2, 3, 1, 8>>;
  using WidePanels = FusedShape<96, 1, 4, 4, 4, 3, 2, 2, 16>;
  using NarrowPanels = FusedShape<96, 1, 4, 4, 2, 3, 3, 3>;
  using Throughput = ShapeList<WidePanels, NarrowPanels>;
};
template <>
struct FusedShapes<192> {
  using Latency = ShapeList<FusedShape<192, 6, 2, 4, 4, 1, 1, 4, 32>,
                            FusedShape<192, 3, 4, 4, 2, 2, 1, 4, 32>,
                            FusedShape<192, 2, 4, 4, 2, 3, 1, 4, 16>,
                            FusedShape<192, 1, 4, 4, 2, 6, 1, 8>>;
  using Throughput = ShapeList<FusedShape<192, 1, 4, 8, 2, 3, 2, 3>>;
};
template <>
struct FusedShapes<256> {
  using Latency = ShapeList<FusedShape<256, 8, 2, 4, 4, 1, 1, 4, 32>,
                            FusedShape<256, 4, 4, 4, 2, 2, 1, 4, 32>,
                            FusedShape<256, 2, 4, 4, 2, 4, 1, 4, 16>,
                            FusedShape<256, 1, 4, 4, 2, 8, 1, 7, 8, 3>>;
  using Throughput = ShapeList<FusedShape<256, 1, 8, 8, 2, 4, 1, 3>>;
};
template <>
struct FusedShapes<384> {
  using Latency = ShapeList<FusedShape<384, 12, 2, 4, 4, 1, 1, 4, 32>,
                            FusedShape<384, 6, 4, 4, 2, 2, 1, 4, 32>,
                            FusedShape<384, 4, 4, 4, 2, 3, 1, 4, 16>,
                            FusedShape<384, 3, 4, 4, 2, 4, 1, 4, 16>,
                            FusedShape<384, 2, 4, 4, 2, 6, 1, 3, 16>,
                            FusedShape<384, 1, 8, 4, 1, 12, 1, 3, 8>>;
  using Throughput = ShapeList<>;
};

/// Call ``fn`` with the FusedShapes of ``width``; false for a width that no
/// fused shape is compiled for.
template <typename Fn>
bool with_fused_shapes(long width, Fn&& fn) {
  switch (width) {
    case 64:
      return fn(FusedShapes<64>{});
    case 96:
      return fn(FusedShapes<96>{});
    case 192:
      return fn(FusedShapes<192>{});
    case 256:
      return fn(FusedShapes<256>{});
    case 384:
      return fn(FusedShapes<384>{});
    default:
      return false;
  }
}

/// Call ``visit`` with the shapes of a list in order until it returns true;
/// returns whether it did.
template <typename Fn, class... Shapes>
bool visit_shapes(ShapeList<Shapes...>, [[maybe_unused]] Fn&& visit) {
  return (visit(Shapes{}) || ...);
}

/// Call ``visit`` with every fused shape compiled for ``width`` until it
/// returns true; returns whether it did.
template <typename Fn>
bool visit_fused_shapes(long width, Fn&& visit) {
  return with_fused_shapes(width, [&](auto shapes) {
    using Shapes = decltype(shapes);
    return visit_shapes(typename Shapes::Latency{}, visit) ||
           visit_shapes(typename Shapes::Throughput{}, visit);
  });
}

/// Call ``visit`` with the fused shapes of ``width`` that a measurement of
/// the fitting routes compares on runs of ``latency`` or of more panels than
/// multiprocessors: the latency shapes on the former, and on the latter the
/// throughput shapes, or the single-CTA latency shapes of a width that has
/// none; until it returns true. Returns whether it did.
template <typename Fn>
bool visit_compared_shapes(long width, bool latency, Fn&& visit) {
  return with_fused_shapes(width, [&](auto shapes) {
    using Shapes = decltype(shapes);
    if (latency) {
      return visit_shapes(typename Shapes::Latency{}, visit);
    }
    if constexpr (std::is_same_v<typename Shapes::Throughput, ShapeList<>>) {
      return visit_shapes(typename Shapes::Latency{}, [&](auto shape) {
        return decltype(shape)::cluster == 1 && visit(shape);
      });
    } else {
      return visit_shapes(typename Shapes::Throughput{}, visit);
    }
  });
}

// A latency run has at most one 32-row panel per SM. Fit its largest
// resident cluster first. Throughput runs prefer narrower panels until
// a wider tile eliminates a wave or fills two waves. Where FP32 throughput
// limits a full large tile, leave the contraction to per-layer kernels.
template <typename Fn>
bool dispatch_fused_shape(long width, long run_nodes, Fn&& launch) {
  const long sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  const long panels = ceil_div(run_nodes, 32);
  const bool latency = panels <= sms;
  if (!latency && width % LargeTile::cols == 0 &&
      deepmd::fp32_ridge() < width / 4.0) {
    return false;
  }
  return with_fused_shapes(width, [&](auto shapes) {
    using Shapes = decltype(shapes);
    if (latency) {
      return launch_first_listed(panels, launch, typename Shapes::Latency{});
    }
    if constexpr (std::is_same_v<Shapes, FusedShapes<96>>) {
      using WidePanels = typename Shapes::WidePanels;
      using NarrowPanels = typename Shapes::NarrowPanels;
      // Panels of each shape that one wave of the device holds.
      const long wide_wave = fused_capacity<WidePanels>().resident * sms;
      const long narrow_wave = fused_capacity<NarrowPanels>().resident * sms;
      if (wide_wave > 0 &&
          (run_nodes >= 2 * wide_wave * WidePanels::rows ||
           (narrow_wave > 0 &&
            ceil_div(ceil_div(run_nodes, WidePanels::rows), wide_wave) <
                ceil_div(ceil_div(run_nodes, NarrowPanels::rows),
                         narrow_wave)))) {
        return launch_first_fit(panels, launch, WidePanels{});
      }
      return launch_first_fit(panels, launch, NarrowPanels{});
    } else {
      return launch_first_listed(panels, launch, typename Shapes::Throughput{});
    }
  });
}

// Workspace sizing and execution resolve the same stored route or rule.
template <typename Fn>
void with_fused_route(long width, long run_nodes, int64_t route, Fn&& launch) {
  const bool launched = route == kFittingRules
                            ? dispatch_fused_shape(width, run_nodes, launch)
                            : visit_fused_shapes(width, [&](auto shape) {
                                if (decltype(shape)::key != route) {
                                  return false;
                                }
                                launch(shape);
                                return true;
                              });
  TORCH_CHECK(launched, "graph_fitting fused network: no fused shape serves ",
              run_nodes, " nodes of hidden width ", width, " on route ", route,
              "");
}

/// Whether the device runs shape S on a run of ``run_nodes`` nodes: an image
/// of compute_70 or later whose shared memory the device admits and, for a
/// cluster shape, a cluster per panel resident at once. A single-CTA shape
/// runs a run of any size, in as many waves as it takes.
template <class S>
bool fused_shape_runs(long run_nodes) {
  const FusedCapacity capacity = fused_capacity<S>();
  if (capacity.version < 70) {
    return false;
  }
  if constexpr (S::cluster > 1) {
    return capacity.clusters >= ceil_div(run_nodes, S::rows);
  } else {
    return capacity.resident > 0;
  }
}

/// CTAs of the per-layer kernels of ``Tile`` that a multiprocessor of the
/// current device keeps resident, the fewest over the forward and the backward
/// kernels and both activations. Each device answers once.
template <class Tile>
int tile_resident() {
  static std::mutex mutex;
  static std::map<c10::DeviceIndex, int> residents;
  const c10::DeviceIndex device = c10::cuda::current_device();
  const std::lock_guard<std::mutex> lock(mutex);
  const auto known = residents.find(device);
  if (known != residents.end()) {
    return known->second;
  }
  int resident = std::numeric_limits<int>::max();
  for (int act : {kFittingTanh, kFittingSilu}) {
    dispatch_fitting_activation<>(act, [&](auto tag) {
      constexpr int kAct = decltype(tag)::value;
      int forward = 0;
      int backward = 0;
      if (!accepted(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
              &forward, layer_forward_kernel<Tile, kAct, true>, Tile::threads,
              0))) {
        forward = 0;
      }
      if (!accepted(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
              &backward, layer_backward_kernel<Tile, kAct, Cotangent::kChain>,
              Tile::threads, 0))) {
        backward = 0;
      }
      resident = std::min({resident, forward, backward});
    });
  }
  residents.emplace(device, resident);
  return resident;
}

// A fitting-route table records which route serves each run size of one
// network on one device, as measured at freeze time; the fused energy-force
// operator of DPA4C receives it as a literal argument of the frozen program.
// It holds kRouteTableMagic, the fingerprint of the device it was measured on
// (device_fingerprint), the number n of its intervals of run sizes, the
// inclusive upper bounds of the first n - 1 intervals in increasing order, and
// one choice per interval: kFittingPerLayer or the key of a fused shape
// (FusedShape::key) where the measurement departs from the rules, and
// kFittingRules, which leaves the run to them, everywhere else.

/// First word of a fitting-route table, which also names its layout.
constexpr int64_t kRouteTableMagic = 0x52545431;
/// Words of the device fingerprint of a fitting-route table.
constexpr size_t kFingerprintWords = 11;

/// What sets the waves and the speed of the fitting kernels on the current
/// device: its compute capability, multiprocessors, L2 size, registers and
/// shared memory per multiprocessor, shared memory a block may opt in to,
/// thread and block limits per multiprocessor, memory bus width, and memory and
/// SM clocks. Each device answers once.
std::vector<int64_t> device_fingerprint() {
  static std::mutex mutex;
  static std::map<int, std::vector<int64_t>> fingerprints;
  int device = 0;
  C10_CUDA_CHECK(cudaGetDevice(&device));
  const std::lock_guard<std::mutex> lock(mutex);
  const auto known = fingerprints.find(device);
  if (known != fingerprints.end()) {
    return known->second;
  }
  const cudaDeviceAttr attributes[] = {
      cudaDevAttrComputeCapabilityMajor,
      cudaDevAttrComputeCapabilityMinor,
      cudaDevAttrMultiProcessorCount,
      cudaDevAttrL2CacheSize,
      cudaDevAttrMaxRegistersPerMultiprocessor,
      cudaDevAttrMaxSharedMemoryPerMultiprocessor,
      cudaDevAttrMaxSharedMemoryPerBlockOptin,
      cudaDevAttrMaxThreadsPerMultiProcessor,
      cudaDevAttrMaxBlocksPerMultiprocessor,
      cudaDevAttrGlobalMemoryBusWidth,
      cudaDevAttrMemoryClockRate,
      cudaDevAttrClockRate};
  std::vector<int64_t> values;
  for (const cudaDeviceAttr attribute : attributes) {
    int value = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&value, attribute, device));
    values.push_back(value);
  }
  std::vector<int64_t> fingerprint{10 * values[0] + values[1]};
  fingerprint.insert(fingerprint.end(), values.begin() + 2, values.end());
  TORCH_INTERNAL_ASSERT(fingerprint.size() == kFingerprintWords);
  fingerprints.emplace(device, fingerprint);
  return fingerprint;
}

/// The choice that ``table`` makes for a run of ``run_nodes`` nodes:
/// kFittingPerLayer or the key of a fused shape where the measurement departed
/// from the rules, and kFittingRules where it agreed with them or the table is
/// empty, malformed or measured on a device of another fingerprint.
int64_t table_choice(const std::vector<int64_t>& table, long run_nodes) {
  constexpr size_t kHead = 2 + kFingerprintWords;
  if (table.size() <= kHead || table[0] != kRouteTableMagic) {
    return kFittingRules;
  }
  const std::vector<int64_t> fingerprint = device_fingerprint();
  if (!std::equal(fingerprint.begin(), fingerprint.end(), table.begin() + 1)) {
    return kFittingRules;
  }
  const int64_t intervals = table[kHead - 1];
  if (intervals < 1 ||
      table.size() != kHead + 2 * static_cast<size_t>(intervals) - 1) {
    return kFittingRules;
  }
  const int64_t* bounds = table.data() + kHead;
  const int64_t* choices = bounds + intervals - 1;
  for (int64_t i = 1; i < intervals - 1; ++i) {
    if (bounds[i - 1] >= bounds[i]) {
      return kFittingRules;
    }
  }
  int64_t interval = 0;
  while (interval < intervals - 1 && run_nodes > bounds[interval]) {
    ++interval;
  }
  return choices[interval];
}

// Every layer except the first reads one hidden row. Both row pitches
// are rounded up to four floats for the vectorized transpose.
long place_transposed_weights(FusedNetwork* net,
                              const FittingLayerPlan& plan,
                              long din,
                              const float* wt = nullptr) {
  const long first = ceil_div(din, 4) * 4;
  const long hidden = ceil_div(plan.hidden_width(), 4) * 4;
  if (net) {
    for (int l = 0; l < plan.n_layer; ++l) {
      net->pitch[l] = l ? hidden : first;
      net->wt[l] = wt;
      wt += net->pitch[l] * plan.width_max;
    }
  }
  return (first + (plan.n_layer - 1) * hidden) * plan.width_max;
}

// Every layer contributes at most width_max columns. Equality means
// the entire chain fits a single hidden width and the parameter arrays.
bool fused_network_eligible(const FittingLayerPlan& plan,
                            int limit = kFusedLayers) {
  return plan.n_layer > 0 && plan.n_layer <= limit &&
         plan.saved_width() == plan.n_layer * plan.width_max;
}

// A panel retains a whole row and its two adjoint branches, with up to
// four rows resident. Larger matrices stream through per-layer GEMMs.
bool gate_panel_fits(long width) {
  return width > 0 &&
         width <=
             long(at::cuda::getCurrentDeviceProperties()->sharedMemPerBlock) /
                 (3 * 4 * sizeof(float));
}

// Select the same default shape for the route query and for execution.
// Latency panels depend on asynchronous copies, available with SM80 PTX.
// A throughput shape also needs a valid single-panel tail.
int64_t fitting_rule(const FittingLayerPlan& plan,
                     const std::vector<torch::Tensor>& ws,
                     long run_nodes) {
  if (!fused_network_eligible(plan)) {
    return kFittingPerLayer;
  }
  const long width = plan.hidden_width();
  if (plan.gated()) {
    if (!gate_panel_fits(width)) {
      return kFittingPerLayer;
    }
    return swiglu_rule(run_nodes, width,
                       ws[0].size(0) % 4 == 0 && width % 4 == 0);
  }
  if (!plan.vector_rows) {
    return kFittingPerLayer;
  }
  const long panels = ceil_div(run_nodes, 32);
  const long sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  int64_t key = kFittingPerLayer;
  dispatch_fused_shape(width, run_nodes, [&](auto shape) {
    using S = decltype(shape);
    if (fused_capacity<S>().version >= (panels <= sms ? 80 : 70) &&
        (S::cluster > 1 || 4 * panels >= S::serve_quarters * sms)) {
      key = S::key;
    }
  });
  return key != kFittingPerLayer && dispatch_fused_shape(width, 1, [](auto) {})
             ? key
             : kFittingPerLayer;
}

// Apply the freeze-time table only for a route supported by this device
// and run size. The strict routes share their FP32 contraction order.
int64_t fitting_route(const FittingLayerPlan& plan,
                      const std::vector<torch::Tensor>& ws,
                      long run_nodes,
                      const std::vector<int64_t>& table) {
  const int64_t choice = table_choice(table, run_nodes);
  if (plan.gated()) {
    if (!fused_network_eligible(plan) ||
        !gate_panel_fits(plan.hidden_width())) {
      return kFittingPerLayer;
    }
    const auto& rows = kSwiGLURows;
    return std::find(rows.begin(), rows.end(), choice) != rows.end()
               ? choice
               : kFittingRules;
  }
  if (choice == kFittingPerLayer || !plan.vector_rows) {
    return kFittingPerLayer;
  }
  if (choice > 0 && fused_network_eligible(plan) &&
      visit_fused_shapes(ws[0].size(1), [&](auto shape) {
        using S = decltype(shape);
        return S::key == choice && fused_shape_runs<S>(run_nodes);
      })) {
    return choice;
  }
  return fitting_rule(plan, ws, run_nodes) == kFittingPerLayer
             ? kFittingPerLayer
             : kFittingRules;
}

void fitting_fused_transpose(cudaStream_t stream,
                             const FittingLayerPlan& plan,
                             const std::vector<torch::Tensor>& ws,
                             float* wt) {
  check_weights(ws);
  TORCH_CHECK(fused_network_eligible(plan),
              "graph_fitting: invalid transpose shape");
  FusedNetwork p{};
  TransposedSheets sheets{};
  p.din = (int)ws[0].size(0);
  place_transposed_weights(&p, plan, p.din, wt);
  // The sheets lie in the caller's writable ``wt``.
  int pitch = 0;
  for (int l = 0; l < plan.n_layer; ++l) {
    p.w[l] = ws[l].data_ptr<float>();
    sheets.wt[l] = const_cast<float*>(p.wt[l]);
    pitch = std::max(pitch, p.pitch[l]);
  }
  const int width = (int)ws[0].size(1);
  const dim3 grid((unsigned)ceil_div(pitch, kTransposeTile),
                  (unsigned)ceil_div(width, kTransposeTile),
                  (unsigned)plan.n_layer);
  const dim3 block(kTransposeTile, deepmd::kTransposeThreadsY);
  transpose_weights_kernel<<<grid, block, 0, stream>>>(
      p, width, plan.hidden_width(), sheets);
  FITTING_CHECK_LAUNCH("graph_fitting weight transpose");
}

// Only the exchange between CTAs or a tiled SwiGLU projection needs
// temporary state on forward-only runs.
long fitting_output_workspace(const FittingLayerPlan& plan,
                              long nodes,
                              int64_t route) {
  if (plan.gated()) {
    if (route == kFittingRules) {
      route = swiglu_rule(nodes, plan.hidden_width(), true);
    }
    return route >= SwiGLUShort::rows ? nodes * plan.saved_width() : 0;
  }
  bool exchange = false;
  if (plan.n_layer > 1) {
    with_fused_route(plan.width_max, nodes, route, [&](auto shape) {
      exchange = decltype(shape)::cluster > 1;
    });
  }
  return exchange ? nodes * plan.width_max : 0;
}

}  // namespace

deepmd::FittingRuns::FittingRuns(cudaStream_t stream,
                                 const FittingNetwork& f,
                                 long run,
                                 long nodes,
                                 std::optional<std::vector<int64_t>> table,
                                 const torch::TensorOptions& f32,
                                 Derivative derivative,
                                 FittingSplit split)
    : fitting_(f), split_(std::move(split)), run_(run) {
  if (!nodes) {
    return;
  }
  TORCH_CHECK(nodes > 0 && run > 0, "graph_fitting: invalid run size");
  check_energy_parameters(f);
  const auto& plan = f.plan;
  if (f.products && !split_.tiled()) {
    split_ = fitting_split(plan, f.ws, f.products, f.packed_weights, run,
                           plan.gated());
    TORCH_CHECK(split_.tiled(),
                "graph_fitting: requested split products unavailable for this "
                "network or device");
  }
  if (split_.tiled()) {
    // A fused readout owns its scratch. Other split paths reuse the same
    // sheet for each slab, including a partial tail.
    if (split_.retry.defined() || split_.workspace.defined()) {
      saved_ =
          torch::empty({split_.storage_rows(run) * plan.saved_width()}, f32);
    }
    return;
  }

  const auto routes = std::move(table).value_or(std::vector<int64_t>{});
  const bool gradients = derivative != Derivative::None;
  const bool per_layer = f.act == kFittingGelu ||
                         std::any_of(f.bs.begin(), f.bs.end(), has_timestep);
  bool transpose = false;
  long layer_rows = 0, elements = 0;
  auto select = [&](long count) {
    const auto route =
        per_layer ? kFittingPerLayer : fitting_route(plan, f.ws, count, routes);
    if (route == kFittingPerLayer) {
      layer_rows = std::max(layer_rows, count);
    } else if (gradients) {
      transpose = true;
    } else {
      elements =
          std::max(elements, fitting_output_workspace(plan, count, route));
    }
    return route;
  };
  full_route_ = select(std::min(run, nodes));
  tail_route_ = nodes > run && nodes % run ? select(nodes % run) : full_route_;
  if (transpose) {
    const long size =
        place_transposed_weights(nullptr, plan, f.ws.front().size(0));
    if (f.wt) {
      transposed_ = *f.wt;
      TORCH_CHECK(resident_parameter(transposed_, torch::kFloat32, false) &&
                      transposed_.dim() == 1 && transposed_.numel() == size &&
                      size && aligned_parameter(transposed_),
                  "graph fitting: packed fitting transpose must be a 1-D "
                  "contiguous, 16-byte aligned float32 tensor of ",
                  size, " elements on the weight device");
    } else {
      transposed_ = torch::empty({size}, f32);
      fitting_fused_transpose(stream, plan, f.ws,
                              transposed_.data_ptr<float>());
    }
  }
  if (layer_rows) {
    const auto sheet = layer_rows * plan.width_max;
    scratch_ = torch::empty({std::min(plan.n_layer, 2), sheet}, f32);
    slot_[0] = scratch_.data_ptr<float>();
    slot_[1] = slot_[0] + (plan.n_layer > 1 ? sheet : 0);
    kept_ = derivative == Derivative::Deferred;
  }
  if (gradients) {
    elements = (kept_ ? nodes : run) * plan.saved_width();
  }
  if (elements) {
    saved_ = torch::empty({elements}, f32);
  }
}

namespace {
template <class Net = FusedNetwork>
Net fitting_parameters(const FittingNetwork& f, const float* wt = nullptr) {
  const auto& plan = f.plan;
  const auto& ws = f.ws;
  const auto& bs = f.bs;
  if constexpr (std::is_same_v<Net, FusedNetwork>) {
    TORCH_CHECK(fused_network_eligible(plan),
                "graph_fitting: invalid fused network shape");
  }
  Net p{};
  for (int l = 0; l < plan.n_layer; ++l) {
    p.w[l] = ws[l].data_ptr<float>();
    p.b[l] = bs[l].numel() ? bs[l].data_ptr<float>() : nullptr;
    p.residual[l] = f.resnets[l] && ws[l].size(0) == ws[l].size(1);
    if constexpr (std::is_same_v<Net, fitting_mma::Network>) {
      p.scaled[l] = has_timestep(bs[l]);
    }
  }
  p.w_head = f.w_head.data_ptr<float>();
  p.b_head = f.b_head.numel() ? f.b_head.data_ptr<float>() : nullptr;
  p.bias_atom_e = f.bias_atom_e.data_ptr<double>();
  p.ntypes = f.bias_atom_e.numel();
  p.din = static_cast<int>(ws[0].size(0));
  p.n_layer = plan.n_layer;
  if constexpr (std::is_same_v<Net, FusedNetwork>) {
    p.din_stride = p.din;
    if (wt) {
      place_transposed_weights(&p, plan, p.din, wt);
    }
  }
  return p;
}
}  // namespace

namespace fitting_mma {

void bind_weights(Network& net, const FittingSplit& split, int hidden) {
  auto* plane = reinterpret_cast<__half*>(split.weights.data_ptr<at::Half>());
  for (int l = 0; l < net.n_layer; ++l) {
    net.split[l] = plane;
    plane +=
        2L * planes(split.products) * net.width * (l ? hidden : pitch(net.din));
  }
}

// The frozen layout follows the compiled MMA instruction, including a
// portable PTX image executing on a more recent device.
int layout(const FittingLayerPlan& plan, int products) {
  if (at::cuda::getCurrentDeviceProperties()->major < 7) {
    return 0;
  }
  const int width = plan.width_max;
  if (width > kPanel || plan.hidden_width() % 16) {
    return plan.gated() ? FittingSplit::kGatedRowMajor
                        : FittingSplit::kRowMajor;
  }
  cudaFuncAttributes attr{};
  auto kernel = products == 6 ? pack_weights<true> : pack_weights<false>;
  if (!accepted(cudaFuncGetAttributes(&attr, kernel))) {
    return 0;
  }
  return dp_gpu::cuda_mma_columns(attr.ptxVersion);
}

}  // namespace fitting_mma

FittingSplit fitting_split(const FittingLayerPlan& plan,
                           const std::vector<torch::Tensor>& ws,
                           int64_t products,
                           const std::optional<torch::Tensor>& packed_weights,
                           long run,
                           bool gated) {
  using namespace fitting_mma;
  check_fitting_products(products);
  TORCH_CHECK(gated == plan.gated(), "graph_fitting: inconsistent gate layout");
  if (!products) {
    return {};
  }
  const long h = plan.width_max, hidden = plan.hidden_width();
  const long din = ws.at(0).size(0);
  if (din > std::numeric_limits<int>::max() - 15 ||
      h > std::numeric_limits<int>::max() / planes(products) /
              std::max<long>(h, pitch(din)) ||
      !fused_network_eligible(plan, kMaxLayers)) {
    return {};
  }
  check_weights(ws);
  const int vector = layout(plan, products);
  if (!vector) {
    return {};
  }
  FittingSplit split;
  split.products = products;
  if (run) {
    if (vector <= FittingSplit::kGatedRowMajor) {
      // Reuse one slab for every run. Keep GEMM offsets in int range.
      const long ld = std::max<long>(h, pitch(din));
      const long sms =
          at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
      const long rows =
          std::min({run, 256 * sms, std::max(1L, (1L << 24) / ld)});
      // FP32 product and residual followed by FP16 operand planes.
      const long size = ld + h + (ld * planes(products) + 1) / 2;
      split.workspace = torch::empty({rows, size}, ws[0].options());
    }
    split.retry = torch::empty({2, split.storage_rows(run)},
                               ws[0].options().dtype(torch::kInt32));
  }
  const long count =
      2 * planes(products) * h * (pitch(din) + (plan.n_layer - 1) * hidden);
  if (packed_weights && packed_weights->numel()) {
    const auto& w = *packed_weights;
    TORCH_CHECK(w.numel() == count && w.dim() == 2 &&
                    resident_parameter(w, torch::kFloat16, false) &&
                    aligned_parameter(w),
                "graph_fitting: invalid packed_weights for these layers");
    if (w.size(1) == vector) {
      split.weights = w;
      return split;
    }
  }
  split.weights = torch::empty({count / vector, vector},
                               ws[0].options().dtype(torch::kFloat16));
  Network net{};
  net.width = h;
  net.din = din;
  net.n_layer = plan.n_layer;
  for (int l = 0; l < net.n_layer; ++l) {
    net.w[l] = ws[l].data_ptr<float>();
  }
  bind_weights(net, split, hidden);
  auto pack = products == 6 ? pack_weights<true> : pack_weights<false>;
  const dim3 grid(pitch(std::max(h, din)) / 16, pitch(h) / 16, plan.n_layer);
  pack<<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(net, hidden,
                                                           split.row_major());
  FITTING_CHECK_LAUNCH("graph_fitting split weights");
  return split;
}

torch::Tensor graph_fitting_prepare(const std::vector<torch::Tensor>& ws,
                                    int64_t products,
                                    bool gated) {
  TORCH_CHECK(!ws.empty(), "graph_fitting: the network has no layer");
  const c10::cuda::CUDAGuard guard(ws[0].device());
  auto split = fitting_split(fitting_layer_plan(ws, gated ? kFittingSwiGLU : 0),
                             ws, products, std::nullopt, 0, gated);
  return split.weights.defined()
             ? split.weights
             : torch::empty({0}, ws[0].options().dtype(torch::kFloat16));
}

void deepmd::FittingRuns::backward(cudaStream_t stream,
                                   long begin,
                                   long count,
                                   const double* seed,
                                   float* d_x,
                                   long input_stride) const {
  if (d_x && !split_.tiled() && route_for(count) == kFittingPerLayer) {
    const auto& f = fitting_;
    fitting_backward_range(stream, f.plan, seed, saved(begin), f.ws, f.bs,
                           f.resnets, f.w_head, f.act, count, slot_[0],
                           slot_[1], d_x, input_stride);
  }
}

void deepmd::FittingRuns::forward(cudaStream_t stream,
                                  long first,
                                  long run_nodes,
                                  const float* x,
                                  float* d_x,
                                  long input_width,
                                  const long* atype,
                                  const double* d_e,
                                  double* e,
                                  long input_stride) const {
  const auto& plan = fitting_.plan;
  const auto act = fitting_.act;
  const auto route = route_for(run_nodes);
  const auto& split = split_;
  auto* state = saved(first);
  if (!split.tiled() && route == kFittingPerLayer) {
    fitting_forward_range(stream, fitting_, x, input_width, atype, run_nodes,
                          d_x ? state : nullptr, slot_, e, input_stride);
    return;
  }
  if (split.tiled()) {
    using namespace fitting_mma;
    const int h = plan.width_max, layers = plan.n_layer,
              products = split.products;
    auto net = fitting_parameters<Network>(fitting_);
    net.stride = input_stride < 0 ? input_width : input_stride;
    net.width = h;
    net.saved = state;
    net.first_bias = split.first_bias;
    bind_weights(net, split, plan.hidden_width());
    net.retry = reinterpret_cast<unsigned*>(split.retry.data_ptr<int>());
    if (split.workspace.defined()) {
      net.workspace = split.workspace.data_ptr<float>();
    }
    const long sms =
        at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    const long slab = split.storage_rows(run_nodes);
    for (long begin = 0; begin < run_nodes; begin += slab) {
      net.nodes = std::min(slab, run_nodes - begin);
      net.x = x + begin * net.stride;
      net.d_x = d_x ? d_x + begin * net.stride : nullptr;
      net.e = e + begin;
      net.d_e = d_e ? d_e + begin : nullptr;
      net.atype = atype + begin;
      C10_CUDA_CHECK(cudaMemsetAsync(net.retry, 0,
                                     2 * net.nodes * sizeof(unsigned), stream));
      auto execute = [&](auto tag) {
        constexpr int code = decltype(tag)::value;
        constexpr bool gated = code == kFittingSwiGLU;
        if (net.workspace) {
          auto launch = products == 6 ? run_blas<6, gated> : run_blas<3, gated>;
          launch(net, stream, act);
        } else {
          auto kernel = d_x ? (products == 6 ? forward_vjp<code, 6, true>
                                             : forward_vjp<code, 3, true>)
                            : (products == 6 ? forward_vjp<code, 6, false>
                                             : forward_vjp<code, 3, false>);
          const auto bytes = shared_bytes(h, layers + int(gated), products);
          kernel<<<ceil_div(net.nodes, kRows), gated ? h : h * 2, bytes,
                   stream>>>(net);
          FITTING_CHECK_LAUNCH("graph_fitting split energy and gradient");
        }
        retry_rows<code>
            <<<std::min(ceil_div(net.nodes, 32), sms),
               std::min((h + 31) / 32 * 32, kPanel), 0, stream>>>(net);
      };
      dispatch_fitting_activation<true, true>(act, execute);
      FITTING_CHECK_LAUNCH("graph_fitting retry");
    }
    return;
  }
  const auto* wt =
      transposed_.defined() ? transposed_.data_ptr<float>() : nullptr;
  auto p = fitting_parameters(fitting_, wt);
  p.x = x;
  p.atype = atype;
  p.d_e = d_e;
  p.saved = state;
  p.e = e;
  p.d_x = d_x;
  p.nodes = run_nodes;
  p.din = (int)input_width;
  p.din_stride = (int)(input_stride >= 0 ? input_stride : input_width);
  if (plan.gated()) {
    TORCH_CHECK(act == kFittingSwiGLU && (!d_x || (wt && d_e)),
                "SwiGLU input gradients require a transpose and a seed");
    C10_CUDA_CHECK(
        deepmd::launch_swiglu(stream, p, plan.hidden_width(), route));
    return;
  }
  const auto launch = [&](auto shape) {
    using S = decltype(shape);
    dispatch_fitting_activation<>(act, [&](auto tag) {
      constexpr int kAct = decltype(tag)::value;
      const auto kernel = d_x ? fused_network_kernel<S, kAct, true>
                              : fused_network_kernel<S, kAct, false>;
      configure_fused_kernel<S>(kernel);
      cudaLaunchAttribute cluster;
      const cudaLaunchConfig_t config = fused_launch_config<S>(
          ceil_div(run_nodes, S::rows), stream, &cluster);
      C10_CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, p));
    });
  };
  with_fused_route(plan.width_max, run_nodes, route, launch);
}

// Forward: per-atom energy (fp64 (N, 1)) plus the flat saved buffer of the
// layer pre-activations -- chunk l a contiguous (N, width_l) sheet. The
// activations themselves stay in a forward-only ping-pong.
std::tuple<torch::Tensor, torch::Tensor> graph_fitting(
    torch::Tensor x,
    torch::Tensor atype,
    std::vector<torch::Tensor> ws,
    std::vector<torch::Tensor> bs,
    std::vector<int64_t> resnets,
    torch::Tensor w_head,
    torch::Tensor b_head,
    torch::Tensor bias_atom_e,
    int64_t act) {
  const FittingLayerPlan plan = validate_fitting_forward_inputs(
      "graph_fitting", x, atype, ws, bias_atom_e, act, torch::kCUDA);
  const c10::cuda::CUDAGuard device_guard(x.device());
  const long n_node = x.size(0);
  auto f32 = x.options().dtype(torch::kFloat32);
  auto saved = torch::empty({n_node * plan.saved_width()}, f32);
  auto e = torch::empty({n_node, 1}, x.options().dtype(torch::kFloat64));
  if (n_node == 0) {
    return {e, saved};
  }
  const FittingNetwork network{plan,   ws,     {},          bs, resnets,
                               w_head, b_head, bias_atom_e, act};
  check_energy_parameters(network);
  if (plan.gated() && fitting_rule(plan, ws, n_node) != kFittingPerLayer) {
    // A separate backward consumes all value/gate sheets.
    auto p = fitting_parameters(network);
    p.x = x.data_ptr<float>();
    p.atype = atype.data_ptr<long>();
    p.nodes = n_node;
    p.saved = saved.data_ptr<float>();
    p.e = e.data_ptr<double>();
    const int width = plan.hidden_width();
    launch_swiglu_panels(at::cuda::getCurrentCUDAStream(), p, width,
                         swiglu_rule(n_node, width, false));
    FITTING_CHECK_LAUNCH("graph_fitting SwiGLU forward");
    return {e, saved};
  }
  // Two-slot ping-pong for the activations: layer l writes slot ``l & 1``
  // while reading the previous layer's slot, so an activation is overwritten
  // only after the next GEMM has consumed it (kernels run in stream order).
  // The last layer stores no activation; its slot holds the head partial dots,
  // so a single-layer network requires only that slot.
  const int slots = plan.n_layer > 1 ? 2 : 1;
  auto act_buf = torch::empty({slots, n_node, plan.width_max}, f32);
  float* activation[2] = {
      act_buf[0].data_ptr<float>(),
      slots > 1 ? act_buf[1].data_ptr<float>() : act_buf[0].data_ptr<float>()};
  fitting_forward_range(at::cuda::getCurrentCUDAStream(), network,
                        x.data_ptr<float>(), x.size(1), atype.data_ptr<long>(),
                        n_node, saved.data_ptr<float>(), activation,
                        e.data_ptr<double>());
  return {e, saved};
}

// Backward: d_x from the upstream d_e (fp64 (N, 1)). The saved pre-activation
// extent and fitting widths determine the output shape, so the descriptor is
// not retained solely for shape metadata.
torch::Tensor graph_fitting_backward(torch::Tensor d_e,
                                     torch::Tensor saved,
                                     std::vector<torch::Tensor> ws,
                                     std::vector<torch::Tensor> bs,
                                     std::vector<int64_t> resnets,
                                     torch::Tensor w_head,
                                     int64_t act) {
  const FittingLayerPlan plan = fitting_layer_plan(ws, act);
  TORCH_CHECK(plan.saved_width() > 0 && saved.numel() % plan.saved_width() == 0,
              "graph_fitting_backward: saved buffer does not match the "
              "fitting widths");
  const long n_node = saved.numel() / plan.saved_width();
  const long input_width = ws[0].size(0);
  TORCH_CHECK(
      saved.is_cuda() && saved.is_contiguous() && aligned_parameter(saved) &&
          saved.scalar_type() == torch::kFloat32 && d_e.numel() == n_node &&
          d_e.device() == saved.device(),
      "graph_fitting_backward: expected aligned contiguous CUDA FP32 state and "
      "one seed per saved node on the same device");
  auto d_x = torch::empty({n_node, input_width}, saved.options());
  if (!n_node) {
    return d_x;
  }
  const c10::cuda::CUDAGuard device_guard(saved.device());
  auto f32 = saved.options().dtype(torch::kFloat32);
  auto d_e_c = d_e.contiguous();
  check_parameters(ws, bs, resnets, w_head, plan.columns_per_channel);
  if (plan.gated() && fitting_rule(plan, ws, n_node) != kFittingPerLayer) {
    auto wt = torch::empty(
        {place_transposed_weights(nullptr, plan, input_width)}, f32);
    auto stream = at::cuda::getCurrentCUDAStream();
    fitting_fused_transpose(stream, plan, ws, wt.data_ptr<float>());
    FusedNetwork p{};
    p.d_e = d_e_c.data_ptr<double>();
    p.w_head = w_head.data_ptr<float>();
    p.saved = saved.data_ptr<float>();
    p.nodes = n_node;
    p.n_layer = plan.n_layer;
    p.din = input_width;
    p.din_stride = p.din;
    p.d_x = d_x.data_ptr<float>();
    place_transposed_weights(&p, plan, p.din, wt.data_ptr<float>());
    C10_CUDA_CHECK(
        deepmd::launch_swiglu(stream, p, plan.hidden_width(), kFittingRules));
    return d_x;
  }
  const long sheet = n_node * plan.width_max;
  const int slots =
      std::min(plan.n_layer - int(!plan.gated() && plan.vector_rows), 2);
  auto scratch = torch::empty({slots, sheet}, f32);
  float* dh = scratch.data_ptr<float>();
  fitting_backward_range(
      at::cuda::getCurrentCUDAStream(), plan, d_e_c.data_ptr<double>(),
      saved.data_ptr<float>(), ws, bs, resnets, w_head, act, n_node, dh,
      slots > 1 ? dh + sheet : nullptr, d_x.data_ptr<float>());
  return d_x;
}

// The ownership mask supplies the seed before the forward run, so each
// tile can replace its descriptor rows with their cotangents in place.
namespace {
// The routed overload takes a frozen FP32 transpose and route table.
// The default overload takes a product count and optional split planes.
template <bool Routed>
torch::Tensor graph_fitting_energy_gradient(
    torch::Tensor x,
    torch::Tensor atype,
    std::vector<torch::Tensor> ws,
    std::vector<torch::Tensor> bs,
    std::vector<int64_t> resnets,
    torch::Tensor w_head,
    torch::Tensor b_head,
    torch::Tensor bias_atom_e,
    int64_t act,
    torch::Tensor seed,
    int64_t tile,
    std::conditional_t<Routed, const torch::Tensor&, int64_t> mode,
    std::conditional_t<Routed,
                       const std::vector<int64_t>&,
                       const std::optional<torch::Tensor>&> metadata) {
  std::optional<torch::Tensor> packed, packed_weights;
  std::vector<int64_t> routes;
  int64_t products = 0;
  if constexpr (Routed) {
    if (mode.numel()) {
      packed = mode;
    }
    routes = metadata;
  } else {
    check_fitting_products(mode);
    products = mode;
    packed_weights = metadata;
  }
  const FittingLayerPlan plan =
      validate_fitting_forward_inputs("graph_fitting_energy_gradient", x, atype,
                                      ws, bias_atom_e, act, torch::kCUDA);
  const c10::cuda::CUDAGuard device_guard(x.device());
  const long n_node = x.size(0);
  const long input_width = x.size(1);
  auto f32 = x.options().dtype(torch::kFloat32);
  auto e = torch::empty({n_node, 1}, x.options().dtype(torch::kFloat64));
  if (n_node == 0) {
    return e;
  }
  auto seed_c = seed.contiguous();
  TORCH_CHECK(
      seed_c.numel() == n_node && seed_c.scalar_type() == torch::kFloat64 &&
          seed_c.is_cuda() && seed_c.device() == x.device(),
      "graph_fitting_energy_gradient: seed must be CUDA fp64 with one entry "
      "per node on the device of x");

  const long run = tile > 0 ? std::min<long>(tile, n_node) : n_node;
  auto stream = at::cuda::getCurrentCUDAStream();
  const deepmd::FittingNetwork network{
      plan,   ws,          packed, bs,       resnets,       w_head,
      b_head, bias_atom_e, act,    products, packed_weights};
  const deepmd::FittingRuns runs(stream, network, run, n_node,
                                 std::move(routes), f32);
  for (long begin = 0; begin < n_node; begin += run) {
    float* first = x.data_ptr<float>() + begin * input_width;
    runs.output_and_cotangent(
        stream, begin, std::min(run, n_node - begin), first, first, input_width,
        atype.data_ptr<long>() + begin, seed_c.data_ptr<double>() + begin,
        e.data_ptr<double>() + begin);
  }
  return e;
}

// Queries of the freeze-time measurement of the fitting routes
// (deepmd/pt_expt/kernels/fitting_routes.py) and of its tests. They answer for
// CUDA device ``device``.

/// The fingerprint that a fitting-route table measured on the device carries.
std::vector<int64_t> graph_fitting_route_fingerprint(int64_t device) {
  const c10::cuda::CUDAGuard device_guard(
      static_cast<c10::DeviceIndex>(device));
  return device_fingerprint();
}

/// Fused routes that a measurement compares, in dispatch order. A SwiGLU
/// input with a partial float4 at the end of each row admits only panels.
std::vector<int64_t> graph_fitting_route_choices(int64_t device,
                                                 int64_t width,
                                                 int64_t run_nodes,
                                                 int64_t act,
                                                 int64_t din) {
  const c10::cuda::CUDAGuard device_guard(
      static_cast<c10::DeviceIndex>(device));
  if (act == kFittingSwiGLU) {
    TORCH_CHECK(din > 0, "SwiGLU route choices require a positive input width");
    const auto& rows = kSwiGLURows;
    if (!gate_panel_fits(width)) {
      return {};
    }
    return {rows.begin(),
            din % 4 == 0 && width % 4 == 0 ? rows.end() : rows.begin() + 3};
  }
  const long sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  std::vector<int64_t> keys;
  visit_compared_shapes(width, ceil_div(run_nodes, 32) <= sms, [&](auto shape) {
    using S = decltype(shape);
    if (fused_shape_runs<S>(run_nodes)) {
      keys.push_back(S::key);
    }
    return false;
  });
  return keys;
}

/// The route for a joint energy and gradient evaluation with aligned storage.
int64_t graph_fitting_route_rule(std::vector<torch::Tensor> ws,
                                 int64_t run_nodes,
                                 int64_t act) {
  TORCH_CHECK(!ws.empty() && ws[0].is_cuda(),
              "graph_fitting_route_rule: the weights must be CUDA tensors");
  const c10::cuda::CUDAGuard device_guard(ws[0].device());
  return fitting_rule(fitting_layer_plan(ws, act), ws, run_nodes);
}

/// The route that the fused energy-force operator takes for the
/// network ``ws`` on a run of ``run_nodes`` nodes under the fitting-route
/// table ``table`` (fitting_route): kFittingPerLayer, kFittingRules or the key
/// of a fused shape.
int64_t graph_fitting_route_resolve(std::vector<torch::Tensor> ws,
                                    int64_t run_nodes,
                                    std::vector<int64_t> table,
                                    int64_t act) {
  TORCH_CHECK(!ws.empty() && ws[0].is_cuda(),
              "graph_fitting_route_resolve: the weights must be CUDA tensors");
  const c10::cuda::CUDAGuard device_guard(ws[0].device());
  return fitting_route(fitting_layer_plan(ws, act), ws, run_nodes, table);
}

// Sample both ends of bands where the dispatch and number of resident
// waves stay fixed. Only the fill of the last wave changes within a band.
std::vector<int64_t> graph_fitting_route_bands(int64_t device,
                                               int64_t width,
                                               int64_t din,
                                               int64_t max_nodes,
                                               int64_t act) {
  const c10::cuda::CUDAGuard device_guard(
      static_cast<c10::DeviceIndex>(device));
  TORCH_CHECK(width > 0 && din > 0,
              "Fitting route bands require positive hidden and input widths");
  const int64_t sms =
      at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  std::set<int64_t> bounds;
  const auto add = [&](int64_t nodes) {
    if (nodes >= 1) {
      bounds.insert(std::min(nodes, max_nodes));
    }
  };
  if (act == kFittingSwiGLU) {
    for (const int panels : {1, 2, 4, 8}) {
      add(panels * sms);
    }
    const auto limit = small_tile_limit<SwiGLUShort>(sms, width);
    if (din % 4 == 0 && width % 4 == 0 && limit > 2 * sms) {
      add(limit);
      add(2 * limit);
    }
    return {bounds.begin(), bounds.end()};
  }
  const int64_t latency_nodes = 32 * sms;
  add(latency_nodes);
  visit_compared_shapes(width, true, [&](auto shape) {
    using S = decltype(shape);
    const FusedCapacity capacity = fused_capacity<S>();
    if constexpr (S::cluster > 1) {
      add(std::min<int64_t>(capacity.clusters * S::rows, latency_nodes));
    } else {
      add(32 * (ceil_div(S::serve_quarters * sms, 4) - 1));
    }
    return false;
  });
  visit_compared_shapes(width, false, [&](auto shape) {
    using S = decltype(shape);
    const int64_t wave =
        static_cast<int64_t>(fused_capacity<S>().resident) * sms * S::rows;
    for (int64_t nodes = wave; wave > 0 && nodes < max_nodes; nodes += wave) {
      if (nodes > latency_nodes) {
        add(nodes);
      }
    }
    return false;
  });
  // The per-layer kernels take the small tile up to the run size at which its
  // grid reaches four and a half CTAs per multiprocessor (dispatch_tile), and
  // the large tile beyond it, on each GEMM of the network.
  for (const int64_t columns : {width, din}) {
    const int64_t small_limit = small_tile_limit<SmallTile>(sms, columns);
    add(small_limit);
    const auto add_tile_waves = [&](auto tile, int64_t from, int64_t to) {
      using Tile = decltype(tile);
      const int64_t wave = static_cast<int64_t>(tile_resident<Tile>()) * sms;
      const int64_t tiles = ceil_div(columns, Tile::cols);
      for (int64_t waves = 1; wave > 0; ++waves) {
        const int64_t nodes = Tile::rows * (waves * wave / tiles);
        if (nodes >= to) {
          break;
        }
        if (nodes > from) {
          add(nodes);
        }
      }
    };
    add_tile_waves(SmallTile{}, 0, small_limit);
    add_tile_waves(LargeTile{}, small_limit, max_nodes);
  }
  bounds.insert(max_nodes);
  return {bounds.begin(), bounds.end()};
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(deepmd, m) {
  m.def(
      "graph_fitting_energy_gradient.routed(Tensor(a!) x, Tensor atype, "
      "Tensor[] ws, Tensor[] bs, int[] resnets, Tensor w_head, Tensor b_head, "
      "Tensor bias_atom_e, int act, Tensor seed, int tile, Tensor packed, "
      "int[] routes) -> Tensor");
  m.impl("graph_fitting_energy_gradient.routed", torch::kCUDA,
         &graph_fitting_energy_gradient<true>);
  m.impl("graph_fitting_prepare", torch::kCUDA, &graph_fitting_prepare);
  m.impl("graph_fitting", torch::kCUDA, &graph_fitting);
  m.impl("graph_fitting_backward", torch::kCUDA, &graph_fitting_backward);
  m.impl("graph_fitting_energy_gradient", torch::kCUDA,
         &graph_fitting_energy_gradient<false>);
  m.def("graph_fitting_route_fingerprint(int device) -> int[]",
        &graph_fitting_route_fingerprint);
  m.def(
      "graph_fitting_route_choices(int device, int width, int run_nodes, "
      "int act=0, int din=0) -> int[]",
      &graph_fitting_route_choices);
  m.def(
      "graph_fitting_route_bands(int device, int width, int din, "
      "int max_nodes, int act=0) -> int[]",
      &graph_fitting_route_bands);
  m.def(
      "graph_fitting_route_rule(Tensor[] ws, int run_nodes, int act=0) -> int");
  m.impl("graph_fitting_route_rule", torch::kCUDA, &graph_fitting_route_rule);
  m.def(
      "graph_fitting_route_resolve(Tensor[] ws, int run_nodes, int[] table, "
      "int act=0) -> int");
  m.impl("graph_fitting_route_resolve", torch::kCUDA,
         &graph_fitting_route_resolve);
}
