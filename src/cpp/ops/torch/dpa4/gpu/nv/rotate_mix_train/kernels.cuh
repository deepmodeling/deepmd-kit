// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Kernel bodies of the SeZM rotation / degree-mixing training operators.
// Included by the (degree, rank, dtype) build shards and by the host file; the
// kernels live in a named namespace so explicit instantiations link across
// translation units. The header carries device code and its launchers only and
// stays free of ATen: the input validation and the runtime dispatch live in the
// host file, so the shards compile without the framework headers. Arithmetic
// runs in ``acc_type<scalar_t>``: float for the float and bfloat16 storage
// types, double for the optional float64 instantiations.

#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <type_traits>

#include "dpa4/gpu/nv/sezm_mixer_layout.cuh"
#include "dpa4/gpu/nv/sezm_train_rows.cuh"

namespace dpa4_sezm_kernels {

// Threads per block: one thread per channel lane, padded to a warp multiple.
__host__ inline int lane_count(int c_wide) { return ((c_wide + 31) / 32) * 32; }

// A single block barrier separates the warp partial sums from the final
// reductions for all slots. The warp index is the inner dimension.
template <typename acc_t>
__device__ __forceinline__ void warp_partial_sum(acc_t v,
                                                 int slot,
                                                 int n_warps,
                                                 acc_t* __restrict__ part) {
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_down_sync(0xffffffff, v, off);
  }
  if ((threadIdx.x & 31) == 0) {
    part[slot * n_warps + (threadIdx.x >> 5)] = v;
  }
}

// Cross-warp completion of one batched slot.
template <typename acc_t>
__device__ __forceinline__ acc_t
finish_partial_sum(const acc_t* __restrict__ part, int slot, int n_warps) {
  acc_t t = acc_t(0);
  for (int w = 0; w < n_warps; ++w) {
    t += part[slot * n_warps + w];
  }
  return t;
}

// ---------------------------------------------------------------------------
// Forward: one block per edge, one thread per channel.
// ---------------------------------------------------------------------------
template <typename scalar_t, int L, int RANK, class Rows>
__global__ void rotate_mix_fwd_kernel(Rows x,
                                      const scalar_t* __restrict__ wig,
                                      const scalar_t* __restrict__ kc,
                                      const scalar_t* __restrict__ cb,
                                      scalar_t* __restrict__ u,
                                      int64_t n_edge,
                                      int cf,
                                      int c_wide) {
  using acc_t = typename acc_type<scalar_t>::type;
  constexpr int RED = 3 * L + 1;
  constexpr int DIM = (L + 1) * (L + 1);
  constexpr int NW = 3 * DIM - 2;
  const int64_t edge = blockIdx.x;
  if (edge >= n_edge) {
    return;
  }
  const int c = threadIdx.x;
  if (c >= c_wide) {
    return;
  }
  const int64_t row_w = (int64_t)RED * cf;
  const auto xb = x.channel(edge, c);
  acc_t xr[DIM];
#pragma unroll
  for (int r = 0; r < DIM; ++r) {
    xr[r] = (acc_t)xb[r];
  }
  acc_t xl[RED];
  rotate_lane<scalar_t, L>(xr, wig + edge * NW, xl);

  // Focus-major store offset for this channel.
  scalar_t* ub =
      u + (int64_t)(c / cf) * n_edge * row_w + edge * row_w + (c % cf);

  // === Phase 2. Degree mixing, store focus-major ===
  mix_lane<L, RANK>(xl, kc, cb, edge, c, c_wide, ub, cf);
}

// ---------------------------------------------------------------------------
// Paired forward for the second order: one traversal produces both the
// rotated input u0 = M(kc) R(wig) x and the upstream cotangent of the
// rotation backward,
//
//   h_gu0 = M(kc) R(wig) h_e + M(kc) R(h_gwig) x + M(h_gkc) R(wig) x,
//
// with h_e the node cotangent gathered onto edges. The mixer is linear in
// its feature operand, so the two kc-mixed terms share one mixing pass over
// the summed rotated lanes.
// ---------------------------------------------------------------------------
template <typename scalar_t,
          int L,
          int RANK,
          int MAX_THREADS,
          int MIN_BLOCKS,
          class Rows>
__global__
__launch_bounds__(MAX_THREADS, MIN_BLOCKS) void rotate_mix_fwd_pair_kernel(
    Rows x,
    Rows h_gx,
    const scalar_t* __restrict__ wig,
    const scalar_t* __restrict__ h_gwig,
    const scalar_t* __restrict__ kc,
    const scalar_t* __restrict__ h_gkc,
    const scalar_t* __restrict__ cb,
    scalar_t* __restrict__ u0,
    scalar_t* __restrict__ hgu0,
    int64_t n_edge,
    int cf,
    int c_wide) {
  using acc_t = typename acc_type<scalar_t>::type;
  constexpr int NS0 = L + 1;
  constexpr int RED = 3 * L + 1;
  constexpr int DIM = (L + 1) * (L + 1);
  constexpr int NW = 3 * DIM - 2;
  const int64_t edge = blockIdx.x;
  if (edge >= n_edge) {
    return;
  }
  const int c = threadIdx.x;
  if (c >= c_wide) {
    return;
  }
  const int64_t row_w = (int64_t)RED * cf;

  acc_t cbv[RANK > 0 ? RANK : 1];
#pragma unroll
  for (int t = 0; t < RANK; ++t) {
    cbv[t] = (acc_t)cb[t * (int64_t)c_wide + c];
  }

  // === Rotated lanes: xl_x for u0 and the h_gkc term; xl_s for the summed
  // kc-mixed cotangent terms (linearity of the mixer merges them) ===
  const scalar_t* db = wig + edge * NW;
  acc_t xl_x[RED];
  acc_t xl_s[RED];
  {
    acc_t xr[DIM];
    const auto xb = x.channel(edge, c);
#pragma unroll
    for (int r = 0; r < DIM; ++r) {
      xr[r] = (acc_t)xb[r];
    }
    rotate_lane<scalar_t, L>(xr, db, xl_x);
    if (h_gwig != nullptr) {
      rotate_lane<scalar_t, L>(xr, h_gwig + edge * NW, xl_s);
    } else {
#pragma unroll
      for (int r = 0; r < RED; ++r) {
        xl_s[r] = acc_t(0);
      }
    }
    const auto hxb = h_gx.channel(edge, c);
#pragma unroll
    for (int r = 0; r < DIM; ++r) {
      xr[r] = (acc_t)hxb[r];
    }
    acc_t xl_h[RED];
    rotate_lane<scalar_t, L>(xr, db, xl_h);
#pragma unroll
    for (int r = 0; r < RED; ++r) {
      xl_s[r] += xl_h[r];
    }
  }

  const int f = c / cf;
  const int cfi = c % cf;
  scalar_t* ub = u0 + (int64_t)f * n_edge * row_w + edge * row_w + cfi;
  scalar_t* hb = hgu0 + (int64_t)f * n_edge * row_w + edge * row_w + cfi;

  if (RANK == 0) {
    const scalar_t* rad = kc + edge * (int64_t)NS0 * c_wide + c;
    const scalar_t* hrad =
        h_gkc != nullptr ? h_gkc + edge * (int64_t)NS0 * c_wide + c : nullptr;
#pragma unroll
    for (int o = 0; o < NS0; ++o) {
      const acc_t r = (acc_t)rad[o * (int64_t)c_wide];
      ub[o * cf] = (scalar_t)(xl_x[o] * r);
      acc_t h = xl_s[o] * r;
      if (hrad != nullptr) {
        h += xl_x[o] * (acc_t)hrad[o * (int64_t)c_wide];
      }
      hb[o * cf] = (scalar_t)h;
    }
#pragma unroll
    for (int o = 0; o < L; ++o) {
      const acc_t r = (acc_t)rad[(o + 1) * (int64_t)c_wide];
      const acc_t hr =
          hrad != nullptr ? (acc_t)hrad[(o + 1) * (int64_t)c_wide] : acc_t(0);
      ub[(NS0 + o) * cf] = (scalar_t)(xl_x[NS0 + o] * r);
      ub[(NS0 + L + o) * cf] = (scalar_t)(xl_x[NS0 + L + o] * r);
      hb[(NS0 + o) * cf] = (scalar_t)(xl_s[NS0 + o] * r + xl_x[NS0 + o] * hr);
      hb[(NS0 + L + o) * cf] =
          (scalar_t)(xl_s[NS0 + L + o] * r + xl_x[NS0 + L + o] * hr);
    }
    return;
  }

  constexpr int64_t columns = compact_columns(L, RANK);
  const scalar_t* kb = kc + edge * columns;
  acc_t out_u[RED];
  acc_t out_h[RED];
#pragma unroll
  for (int r = 0; r < RED; ++r) {
    out_u[r] = acc_t(0);
    out_h[r] = acc_t(0);
  }
  degree_mix_rows<true, scalar_t, L, RANK>(xl_x, kb, cbv, out_u, 1);
  degree_mix_rows<true, scalar_t, L, RANK>(xl_s, kb, cbv, out_h, 1);
  if (h_gkc != nullptr) {
    degree_mix_rows<true, scalar_t, L, RANK>(xl_x, h_gkc + edge * columns, cbv,
                                             out_h, 1);
  }
#pragma unroll
  for (int r = 0; r < RED; ++r) {
    ub[r * cf] = (scalar_t)out_u[r];
    hb[r * cf] = (scalar_t)out_h[r];
  }
}

// Rank zero owns a radial row per degree and channel. Positive ranks
// share each compact slot across channels and accumulate warp partials.
template <int L, int RANK, typename scalar_t, typename acc_t>
__device__ __forceinline__ void radial_gradient(
    const acc_t* xl,
    const acc_t* gy,
    const acc_t* cbv,
    scalar_t* gkc,
    acc_t* part_kc,
    int64_t edge,
    int c,
    int c_wide,
    int n_warps,
    const acc_t* xl_primal = nullptr,
    acc_t head = acc_t(0)) {
  constexpr int NS0 = L + 1;
  using Layout = CompactKernelIndex<L, RANK>;
  if (RANK == 0) {
    if (c < c_wide) {
      scalar_t* gkb = gkc + edge * (int64_t)NS0 * c_wide + c;
      gkb[0] = (scalar_t)(gy[0] * xl[0] +
                          (xl_primal ? head * xl_primal[0] : acc_t(0)));
#pragma unroll
      for (int d = 1; d < NS0; ++d) {
        gkb[d * (int64_t)c_wide] =
            (scalar_t)(gy[d] * xl[d] + gy[NS0 + d - 1] * xl[NS0 + d - 1] +
                       gy[NS0 + L + d - 1] * xl[NS0 + L + d - 1]);
      }
    }
  } else {
#pragma unroll
    for (int i = 0; i < NS0; ++i) {
#pragma unroll
      for (int o = 0; o < NS0; ++o) {
        acc_t prod = gy[o] * xl[i];
        if (o == 0 && xl_primal) {
          prod += head * xl_primal[i];
        }
        const int column = Layout::column0(i, o);
#pragma unroll
        for (int t = 0; t < RANK; ++t) {
          warp_partial_sum(prod * cbv[t], column + t, n_warps, part_kc);
        }
      }
    }
#pragma unroll
    for (int i = 0; i < L; ++i) {
#pragma unroll
      for (int o = 0; o < L; ++o) {
        const acc_t prod =
            gy[NS0 + o] * xl[NS0 + i] + gy[NS0 + L + o] * xl[NS0 + L + i];
        const int column = Layout::column1(i, o);
#pragma unroll
        for (int t = 0; t < RANK; ++t) {
          warp_partial_sum(prod * cbv[t], column + t, n_warps, part_kc);
        }
      }
    }
  }
}

template <int L, int RANK, typename scalar_t, typename acc_t>
__device__ __forceinline__ void finish_gradients(const acc_t* part_kc,
                                                 const acc_t* part_wig,
                                                 scalar_t* gkc,
                                                 scalar_t* gdb,
                                                 int64_t edge,
                                                 int n_warps) {
  using Layout = CompactKernelIndex<L, RANK>;
  constexpr int WIG_SLOTS = 3 * (L + 1) * (L + 1) - 2;
  __syncthreads();
  if (RANK > 0) {
    scalar_t* gkb = gkc + edge * (int64_t)Layout::columns();
    for (int s2 = threadIdx.x; s2 < Layout::columns(); s2 += blockDim.x) {
      gkb[s2] = (scalar_t)finish_partial_sum(part_kc, s2, n_warps);
    }
  }
  for (int s2 = threadIdx.x; s2 < WIG_SLOTS; s2 += blockDim.x) {
    gdb[s2] = (scalar_t)finish_partial_sum(part_wig, s2, n_warps);
  }
}

// ---------------------------------------------------------------------------
// Rotation-curvature kernel for the second order: one traversal evaluates
// the three multilinear re-entries of the rotation backward,
//
//   <h_e,    RotBwd(gy; x slot)>      -> Wigner, kernel, basis curvature
//   <h_gwig, RotBwd(gy; wig slot)>    -> node, kernel, basis curvature
//   <h_gkc,  RotBwd(gy; kc slot)>     -> node, Wigner, basis curvature
//
// against the shared upstream gy = grad_u0. Terms landing on the same
// output are linear in the rotated lanes, so they merge before the block
// reductions: the kernel gradient contracts gy against the summed lanes
// rot(wig) h_e + rot(h_gwig) x, the Wigner gradient sums the kc- and
// h_gkc-mixed local gradients' outer products, and the node gradient sums
// the two projections. The kernel reloads the endpoint rows for the outer
// products.
// ---------------------------------------------------------------------------
template <typename scalar_t,
          int L,
          int RANK,
          int MAX_THREADS,
          int MIN_BLOCKS,
          class Rows>
__global__ __launch_bounds__(
    MAX_THREADS,
    MIN_BLOCKS) void rotate_mix_bwd2_kernel(const scalar_t* __restrict__ gu,
                                            const scalar_t* __restrict__ head,
                                            Rows x,
                                            Rows h_gx,
                                            const scalar_t* __restrict__ wig,
                                            const scalar_t* __restrict__ h_gwig,
                                            const scalar_t* __restrict__ kc,
                                            const scalar_t* __restrict__ h_gkc,
                                            const scalar_t* __restrict__ cb,
                                            scalar_t* __restrict__ gxe,
                                            scalar_t* __restrict__ gw,
                                            scalar_t* __restrict__ gkc,
                                            scalar_t* __restrict__ pcb,
                                            int64_t n_edge,
                                            int cf,
                                            int c_wide) {
  using acc_t = typename acc_type<scalar_t>::type;
  constexpr int NS0 = L + 1;
  constexpr int RED = 3 * L + 1;
  constexpr int DIM = (L + 1) * (L + 1);
  constexpr int NW = 3 * DIM - 2;
  // Batched-reduction scratch, as in the first-order backward.
  constexpr int KC_SLOTS = RANK > 0 ? compact_columns(L, RANK) : 1;
  constexpr int WIG_SLOTS = NW;
  constexpr int MAX_WARPS = (MAX_THREADS + 31) / 32;
  __shared__ acc_t part_kc[KC_SLOTS * MAX_WARPS];
  __shared__ acc_t part_wig[WIG_SLOTS * MAX_WARPS];

  const int64_t edge = blockIdx.x;
  if (edge >= n_edge) {
    return;
  }
  const int c = threadIdx.x;
  const bool active = c < c_wide;
  const int n_warps = (int)((blockDim.x + 31) >> 5);
  const int64_t row_w = (int64_t)RED * cf;
  using Layout = CompactKernelIndex<L, RANK>;
  const scalar_t* db = wig + edge * NW;
  const scalar_t* dbh = h_gwig != nullptr ? h_gwig + edge * NW : nullptr;

  // === Phase 0. Rotated lanes (the raw rows are re-read from L2 in the
  // phase-2 outer products; two DIM-wide register arrays are what would
  // otherwise cap the residency) ===
  const auto xb = x.channel(edge, active ? c : 0);
  const auto hxb = h_gx.channel(edge, active ? c : 0);
  // xl_x: rot(wig) x, feeds the h_gkc-route basis partials.
  // xl_s: rot(wig) h_e + rot(h_gwig) x, feeds the kernel curvature.
  acc_t xl_x[RED];
  acc_t xl_s[RED];
  {
    acc_t xr[DIM];
#pragma unroll
    for (int r = 0; r < DIM; ++r) {
      xr[r] = active ? (acc_t)hxb[r] : acc_t(0);
    }
    rotate_lane<scalar_t, L>(xr, db, xl_s);
#pragma unroll
    for (int r = 0; r < DIM; ++r) {
      xr[r] = active ? (acc_t)xb[r] : acc_t(0);
    }
    rotate_lane<scalar_t, L>(xr, db, xl_x);
    if (dbh != nullptr) {
      acc_t xl_w[RED];
      rotate_lane<scalar_t, L>(xr, dbh, xl_w);
#pragma unroll
      for (int r = 0; r < RED; ++r) {
        xl_s[r] = xl_w[r] + xl_s[r];
      }
    }
  }

  acc_t cbv[RANK > 0 ? RANK : 1];
#pragma unroll
  for (int t = 0; t < RANK; ++t) {
    cbv[t] = active ? (acc_t)cb[t * (int64_t)c_wide + c] : acc_t(0);
  }

  const scalar_t* gub =
      gu + (int64_t)(c / cf) * n_edge * row_w + edge * row_w + (c % cf);
  acc_t gy[RED];
#pragma unroll
  for (int r = 0; r < RED; ++r) {
    gy[r] = active ? (acc_t)gub[r * cf] : acc_t(0);
  }
  // === Phase 1. Kernel curvature: gy contracted against the summed lanes ===
  // The RMS Hessian contributes only on the scalar output row. Its
  // derivative pairs with the primal rotation and the m = 0 kernel.
  const acc_t scalar =
      head && active ? (acc_t)head[edge * c_wide + c] : acc_t(0);
  radial_gradient<L, RANK>(xl_s, gy, cbv, gkc, part_kc, edge, c, c_wide,
                           n_warps, head ? xl_x : nullptr, scalar);

  // === Phase 2. Local gradients of both kernel routes; Wigner curvature,
  // node curvature and basis partials accumulate alongside ===
  scalar_t* gdb = gw + edge * NW;
  scalar_t* gxb = gxe != nullptr
                      ? gxe + edge * (int64_t)DIM * c_wide + (active ? c : 0)
                      : nullptr;
  const scalar_t* kb = RANK == 0 ? kc + edge * (int64_t)NS0 * c_wide
                                 : kc + edge * (int64_t)Layout::columns();
  const scalar_t* khb =
      h_gkc == nullptr
          ? nullptr
          : (RANK == 0 ? h_gkc + edge * (int64_t)NS0 * c_wide
                       : h_gkc + edge * (int64_t)Layout::columns());
  acc_t pcb_acc[RANK > 0 ? RANK : 1];
#pragma unroll
  for (int t = 0; t < RANK; ++t) {
    pcb_acc[t] = acc_t(0);
  }
#pragma unroll
  for (int l = 0; l <= L; ++l) {
    const int base = l * l;
    // g_k: local gradient through the stored kernel (row l).
    // g_h: local gradient through the kernel cotangent (row l).
    acc_t g0k = acc_t(0), gmk = acc_t(0), gpk = acc_t(0);
    acc_t g0h = acc_t(0), gmh = acc_t(0), gph = acc_t(0);
    if (RANK == 0) {
      const acc_t rad_l =
          active ? (acc_t)kb[l * (int64_t)c_wide + c] : acc_t(0);
      g0k = gy[l] * rad_l;
      if (l >= 1) {
        gmk = gy[NS0 + l - 1] * rad_l;
        gpk = gy[NS0 + L + l - 1] * rad_l;
      }
      if (l == 0 && head) {
        g0h = rad_l * scalar;
      }
      if (khb != nullptr) {
        const acc_t hr =
            active ? (acc_t)khb[l * (int64_t)c_wide + c] : acc_t(0);
        g0h += gy[l] * hr;
        if (l >= 1) {
          gmh = gy[NS0 + l - 1] * hr;
          gph = gy[NS0 + L + l - 1] * hr;
        }
      }
    } else {
      acc_t raw0[RANK > 0 ? RANK : 1];
#pragma unroll
      for (int t = 0; t < RANK; ++t) {
        raw0[t] = acc_t(0);
      }
#pragma unroll
      for (int o = 0; o < NS0; ++o) {
        const int column = Layout::column0(l, o);
        const acc_t ak = compact_entry_weight<scalar_t, RANK>(kb, column, cbv);
        g0k += ak * gy[o];
        if (o == 0 && head) {
          g0h += ak * scalar;
#pragma unroll
          for (int t = 0; t < RANK; ++t) {
            pcb_acc[t] += ((acc_t)kb[column + t] * scalar) * xl_x[l];
          }
        }
#pragma unroll
        for (int t = 0; t < RANK; ++t) {
          raw0[t] += (acc_t)kb[column + t] * gy[o];
        }
        if (khb != nullptr) {
          const acc_t ah =
              compact_entry_weight<scalar_t, RANK>(khb, column, cbv);
          g0h += ah * gy[o];
#pragma unroll
          for (int t = 0; t < RANK; ++t) {
            pcb_acc[t] += ((acc_t)khb[column + t] * gy[o]) * xl_x[l];
          }
        }
      }
#pragma unroll
      for (int t = 0; t < RANK; ++t) {
        pcb_acc[t] += raw0[t] * xl_s[l];
      }
      if (l >= 1) {
        acc_t rawm[RANK > 0 ? RANK : 1];
        acc_t rawp[RANK > 0 ? RANK : 1];
#pragma unroll
        for (int t = 0; t < RANK; ++t) {
          rawm[t] = acc_t(0);
          rawp[t] = acc_t(0);
        }
#pragma unroll
        for (int o = 0; o < L; ++o) {
          const int column = Layout::column1(l - 1, o);
          const acc_t ak =
              compact_entry_weight<scalar_t, RANK>(kb, column, cbv);
          gmk += ak * gy[NS0 + o];
          gpk += ak * gy[NS0 + L + o];
#pragma unroll
          for (int t = 0; t < RANK; ++t) {
            const acc_t k = (acc_t)kb[column + t];
            rawm[t] += k * gy[NS0 + o];
            rawp[t] += k * gy[NS0 + L + o];
          }
          if (khb != nullptr) {
            const acc_t ah =
                compact_entry_weight<scalar_t, RANK>(khb, column, cbv);
            gmh += ah * gy[NS0 + o];
            gph += ah * gy[NS0 + L + o];
            const acc_t basis = gy[NS0 + o] * xl_x[NS0 + l - 1] +
                                gy[NS0 + L + o] * xl_x[NS0 + L + l - 1];
#pragma unroll
            for (int t = 0; t < RANK; ++t) {
              pcb_acc[t] += (acc_t)khb[column + t] * basis;
            }
          }
        }
#pragma unroll
        for (int t = 0; t < RANK; ++t) {
          pcb_acc[t] +=
              rawm[t] * xl_s[NS0 + l - 1] + rawp[t] * xl_s[NS0 + L + l - 1];
        }
      }
    }
    {
      // The paired traversal holds both endpoint fields and both
      // rotations. Retire one angular component before loading the next.
      constexpr int components = Rows::paired && RANK > 1 ? 1 : 2 * L + 1;
#pragma unroll components
      for (int j = 0; j < 2 * l + 1; ++j) {
        const int col = base + j;
        const acc_t xv = active ? (acc_t)xb[col] : acc_t(0);
        const acc_t hv = active ? (acc_t)hxb[col] : acc_t(0);
        // Wigner curvature: kc-route outer product against the cotangent
        // rows plus h_gkc-route outer product against the feature rows.
        warp_partial_sum(g0k * hv + g0h * xv, base + j, n_warps, part_wig);
        acc_t gx_row = acc_t(0);
        if (dbh != nullptr) {
          gx_row += (acc_t)dbh[base + j] * g0k;
        }
        if (khb != nullptr || head) {
          gx_row += (acc_t)db[base + j] * g0h;
        }
        if (l >= 1) {
          const int minus = wigner_slot<L>(1, base + j);
          const int plus = wigner_slot<L>(2, base + j);
          warp_partial_sum(gmk * hv + gmh * xv, minus, n_warps, part_wig);
          warp_partial_sum(gpk * hv + gph * xv, plus, n_warps, part_wig);
          if (dbh != nullptr) {
            gx_row += (acc_t)dbh[minus] * gmk + (acc_t)dbh[plus] * gpk;
          }
          if (khb != nullptr) {
            gx_row += (acc_t)db[minus] * gmh + (acc_t)db[plus] * gph;
          }
        }
        if (gxb != nullptr && active) {
          gxb[col * (int64_t)c_wide] = (scalar_t)gx_row;
        }
      }
    }
  }
  if (RANK > 0 && active) {
    scalar_t* pcb_out = pcb + edge * (int64_t)RANK * c_wide + c;
#pragma unroll
    for (int t = 0; t < RANK; ++t) {
      pcb_out[t * (int64_t)c_wide] = (scalar_t)pcb_acc[t];
    }
  }

  // === Phase 3. Write the reduced gradients ===
  finish_gradients<L, RANK>(part_kc, part_wig, gkc, gdb, edge, n_warps);
}

// ---------------------------------------------------------------------------
// Backward: one block per edge, one thread per channel. Recomputes the
// rotated rows, then emits the degree-kernel gradient (block channel
// reductions for the compact kernels), the Wigner gradient on the
// structural non-zeros, and the dense per-edge node gradient.
// ---------------------------------------------------------------------------
template <typename scalar_t,
          int L,
          int RANK,
          int MAX_THREADS,
          int MIN_BLOCKS,
          class Rows>
__global__ __launch_bounds__(
    MAX_THREADS,
    MIN_BLOCKS) void rotate_mix_bwd_kernel(const scalar_t* __restrict__ gu,
                                           Rows x,
                                           const scalar_t* __restrict__ wig,
                                           const scalar_t* __restrict__ kc,
                                           const scalar_t* __restrict__ cb,
                                           scalar_t* __restrict__ gxe,
                                           scalar_t* __restrict__ gw,
                                           scalar_t* __restrict__ gkc,
                                           scalar_t* __restrict__ pcb,
                                           int64_t n_edge,
                                           int cf,
                                           int c_wide) {
  using acc_t = typename acc_type<scalar_t>::type;
  constexpr int NS0 = L + 1;
  constexpr int RED = 3 * L + 1;
  constexpr int DIM = (L + 1) * (L + 1);
  constexpr int NW = 3 * DIM - 2;
  // Batched-reduction scratch: one partial per (slot, warp). Kernel-gradient
  // slots map linearly onto the compact kernel layout. Wigner slots follow
  // the block-diagonal enumeration of phase 2.
  constexpr int KC_SLOTS = RANK > 0 ? compact_columns(L, RANK) : 1;
  constexpr int WIG_SLOTS = NW;
  constexpr int MAX_WARPS = (MAX_THREADS + 31) / 32;
  // The paired high-degree traversal and the largest single-input
  // traversal reuse the same structural rows in phases zero and two.
  // The complete tile must fit in the static shared-memory budget.
  constexpr int SCRATCH_BYTES =
      (KC_SLOTS + WIG_SLOTS) * MAX_WARPS * (int)sizeof(acc_t);
  constexpr int STAGED_BYTES = (NW + KC_SLOTS) * (int)sizeof(scalar_t);
  constexpr bool reuse = L == kWideDegree || (Rows::paired && L >= 3);
  constexpr bool STAGE = reuse && SCRATCH_BYTES + STAGED_BYTES <= 48 * 1024;
  __shared__ acc_t part_kc[KC_SLOTS * MAX_WARPS];
  __shared__ acc_t part_wig[WIG_SLOTS * MAX_WARPS];
  __shared__ scalar_t edge_runs[STAGE ? NW : 1];
  __shared__ scalar_t edge_kernel[STAGE ? KC_SLOTS : 1];

  const int64_t edge = blockIdx.x;
  if (edge >= n_edge) {
    return;
  }
  const int c = threadIdx.x;
  const bool active = c < c_wide;
  const int n_warps = (int)((blockDim.x + 31) >> 5);
  const int64_t row_w = (int64_t)RED * cf;
  using Layout = CompactKernelIndex<L, RANK>;

  const auto xb = x.channel(edge, active ? c : 0);
  const scalar_t* db = wig + edge * NW;
  if constexpr (STAGE) {
    for (int i = threadIdx.x; i < NW; i += blockDim.x) {
      edge_runs[i] = db[i];
    }
    if constexpr (RANK > 0) {
      const scalar_t* global_kernel = kc + edge * (int64_t)Layout::columns();
      for (int i = threadIdx.x; i < Layout::columns(); i += blockDim.x) {
        edge_kernel[i] = global_kernel[i];
      }
    }
    __syncthreads();
    db = edge_runs;
  }

  // === Phase 0. Recompute the rotated rows ===
  acc_t xl[RED];
  {
    acc_t xr[DIM];
#pragma unroll
    for (int r = 0; r < DIM; ++r) {
      xr[r] = active ? (acc_t)xb[r] : acc_t(0);
    }
    rotate_lane<scalar_t, L>(xr, db, xl);
  }

  acc_t cbv[RANK > 0 ? RANK : 1];
#pragma unroll
  for (int t = 0; t < RANK; ++t) {
    cbv[t] = active ? (acc_t)cb[t * (int64_t)c_wide + c] : acc_t(0);
  }

  // The raw upstream rows: the degree-kernel and channel-basis gradients
  // contract against them directly, while the rotation gradient of the
  // uniform rank-1 form folds the single basis in at use.
  const scalar_t* gub =
      gu + (int64_t)(c / cf) * n_edge * row_w + edge * row_w + (c % cf);
  acc_t gy[RED];
#pragma unroll
  for (int r = 0; r < RED; ++r) {
    gy[r] = active ? (acc_t)gub[r * cf] : acc_t(0);
  }

  // === Phase 1. Degree-kernel (or radial-feature) gradient ===
  radial_gradient<L, RANK>(xl, gy, cbv, gkc, part_kc, edge, c, c_wide, n_warps);

  // === Phase 2. Rotation backward with g_local formed on the fly; the
  // channel-basis partials accumulate alongside since every operand is
  // already in registers ===
  scalar_t* gdb = gw + edge * NW;
  scalar_t* gxb = gxe + edge * (int64_t)DIM * c_wide + (active ? c : 0);
  const scalar_t* kb =
      RANK == 0
          ? kc + edge * (int64_t)NS0 * c_wide
          : (STAGE ? edge_kernel : kc + edge * (int64_t)Layout::columns());
  acc_t pcb_acc[RANK > 0 ? RANK : 1];
#pragma unroll
  for (int t = 0; t < RANK; ++t) {
    pcb_acc[t] = acc_t(0);
  }
#pragma unroll
  for (int l = 0; l <= L; ++l) {
    const int base = l * l;
    acc_t g0 = acc_t(0), gm = acc_t(0), gp = acc_t(0);
    if (RANK == 0) {
      const acc_t rad_l =
          active ? (acc_t)kb[l * (int64_t)c_wide + c] : acc_t(0);
      g0 = gy[l] * rad_l;
      if (l >= 1) {
        gm = gy[NS0 + l - 1] * rad_l;
        gp = gy[NS0 + L + l - 1] * rad_l;
      }
    } else {
      acc_t raw0[RANK > 0 ? RANK : 1];
#pragma unroll
      for (int t = 0; t < RANK; ++t) {
        raw0[t] = acc_t(0);
      }
#pragma unroll
      for (int o = 0; o < NS0; ++o) {
        const int column = Layout::column0(l, o);
        acc_t keff = acc_t(0);
#pragma unroll
        for (int t = 0; t < RANK; ++t) {
          const acc_t k = (acc_t)kb[column + t];
          keff += k * cbv[t];
          raw0[t] += k * gy[o];
        }
        g0 += keff * gy[o];
      }
#pragma unroll
      for (int t = 0; t < RANK; ++t) {
        pcb_acc[t] += raw0[t] * xl[l];
      }
      if (l >= 1) {
        acc_t rawm[RANK > 0 ? RANK : 1];
        acc_t rawp[RANK > 0 ? RANK : 1];
#pragma unroll
        for (int t = 0; t < RANK; ++t) {
          rawm[t] = acc_t(0);
          rawp[t] = acc_t(0);
        }
#pragma unroll
        for (int o = 0; o < L; ++o) {
          const int column = Layout::column1(l - 1, o);
          acc_t keff = acc_t(0);
#pragma unroll
          for (int t = 0; t < RANK; ++t) {
            const acc_t k = (acc_t)kb[column + t];
            keff += k * cbv[t];
            rawm[t] += k * gy[NS0 + o];
            rawp[t] += k * gy[NS0 + L + o];
          }
          gm += keff * gy[NS0 + o];
          gp += keff * gy[NS0 + L + o];
        }
#pragma unroll
        for (int t = 0; t < RANK; ++t) {
          pcb_acc[t] +=
              rawm[t] * xl[NS0 + l - 1] + rawp[t] * xl[NS0 + L + l - 1];
        }
      }
    }
    {
#pragma unroll
      for (int j = 0; j < 2 * l + 1; ++j) {
        const int col = base + j;
        const acc_t xv = active ? (acc_t)xb[col] : acc_t(0);
        acc_t gx_row = (acc_t)db[base + j] * g0;
        warp_partial_sum(g0 * xv, base + j, n_warps, part_wig);
        if (l >= 1) {
          const int minus = wigner_slot<L>(1, base + j);
          const int plus = wigner_slot<L>(2, base + j);
          gx_row += (acc_t)db[minus] * gm + (acc_t)db[plus] * gp;
          warp_partial_sum(gm * xv, minus, n_warps, part_wig);
          warp_partial_sum(gp * xv, plus, n_warps, part_wig);
        }
        if (active) {
          gxb[col * (int64_t)c_wide] = (scalar_t)gx_row;
        }
      }
    }
  }
  if (RANK > 0 && active) {
    scalar_t* pcb_out = pcb + edge * (int64_t)RANK * c_wide + c;
#pragma unroll
    for (int t = 0; t < RANK; ++t) {
      pcb_out[t * (int64_t)c_wide] = (scalar_t)pcb_acc[t];
    }
  }

  // === Phase 3. Write the reduced gradients ===
  finish_gradients<L, RANK>(part_kc, part_wig, gkc, gdb, edge, n_warps);
}

// ---------------------------------------------------------------------------
// Host launchers: one static (L, RANK, dtype) specialization per build shard.
// ---------------------------------------------------------------------------
// Paired gathers instantiate the wider launch bound only for degrees that
// support it. Narrower rows keep their own occupancy.
template <int L, class Launch, class T, class... Others>
void dispatch_rows(int threads,
                   Launch launch,
                   RotationRows<T> x,
                   Others... others) {
  using Narrow = std::integral_constant<int, kNarrowChannelLanes>;
  if (x.destination.data) {
    constexpr int width = paired_max_channels(L);
    static_assert(width <= kMediumChannelLanes);
    if constexpr (width > kPairedChannelLanes) {
      if (threads > kPairedChannelLanes) {
        launch(std::integral_constant<int, kMediumChannelLanes>{}, x,
               others...);
        return;
      }
    }
    launch(std::integral_constant<int, kPairedChannelLanes>{}, x, others...);
    return;
  }
  if constexpr (L == kWideDegree) {
    if (threads > kNarrowChannelLanes) {
      launch(std::integral_constant<int, kWideChannelLanes>{}, x.source,
             others.source...);
      return;
    }
    if (threads == kMediumChannelLanes) {
      launch(std::integral_constant<int, kMediumChannelLanes>{}, x.source,
             others.source...);
      return;
    }
  }
  launch(Narrow{}, x.source, others.source...);
}

// The high-degree second-order traversals keep two rotations live per
// edge. A larger register budget limits local traffic in their inner loops.
template <int L, int Threads, bool SecondOrder>
constexpr int rotation_blocks() {
  constexpr bool high = SecondOrder && L >= 5;
  if constexpr (Threads == kPairedChannelLanes) {
    return L >= (SecondOrder ? 5 : 3) ? 2 : 3;
  }
  const bool wide = Threads == kWideChannelLanes;
  return wide || (high && Threads == kNarrowChannelLanes) ? 1 : 2;
}

template <typename scalar_t, int L, int RANK>
void launch_rotate_mix_fwd(RotationRows<scalar_t> x,
                           const scalar_t* wig,
                           const scalar_t* kc,
                           const scalar_t* cb,
                           scalar_t* u,
                           int64_t n_edge,
                           int cf,
                           int c_wide,
                           int threads,
                           cudaStream_t stream) {
  const auto launch = [&](auto, auto input) {
    rotate_mix_fwd_kernel<scalar_t, L, RANK><<<n_edge, threads, 0, stream>>>(
        input, wig, kc, cb, u, n_edge, cf, c_wide);
  };
  dispatch_rows<L>(threads, launch, x);
}

template <typename scalar_t, int L, int RANK>
void launch_rotate_mix_fwd_pair(RotationRows<scalar_t> x,
                                RotationRows<scalar_t> h_gx,
                                const scalar_t* wig,
                                const scalar_t* h_gwig,
                                const scalar_t* kc,
                                const scalar_t* h_gkc,
                                const scalar_t* cb,
                                scalar_t* u0,
                                scalar_t* hgu0,
                                int64_t n_edge,
                                int cf,
                                int c_wide,
                                int threads,
                                cudaStream_t stream) {
  const auto launch = [&](auto nt, auto input, auto h) {
    constexpr int lanes = decltype(nt)::value;
    constexpr int blocks = rotation_blocks<L, lanes, true>();
    rotate_mix_fwd_pair_kernel<scalar_t, L, RANK, lanes, blocks>
        <<<n_edge, threads, 0, stream>>>(input, h, wig, h_gwig, kc, h_gkc, cb,
                                         u0, hgu0, n_edge, cf, c_wide);
  };
  dispatch_rows<L>(threads, launch, x, h_gx);
}

template <typename scalar_t, int L, int RANK>
void launch_rotate_mix_bwd(const scalar_t* gu,
                           RotationRows<scalar_t> x,
                           const scalar_t* wig,
                           const scalar_t* kc,
                           const scalar_t* cb,
                           scalar_t* gxe,
                           scalar_t* gw,
                           scalar_t* gkc,
                           scalar_t* pcb,
                           int64_t n_edge,
                           int cf,
                           int c_wide,
                           int threads,
                           cudaStream_t stream) {
  const auto launch = [&](auto nt, auto input) {
    constexpr int lanes = decltype(nt)::value;
    constexpr int blocks = rotation_blocks<L, lanes, false>();
    rotate_mix_bwd_kernel<scalar_t, L, RANK, lanes, blocks>
        <<<n_edge, threads, 0, stream>>>(gu, input, wig, kc, cb, gxe, gw, gkc,
                                         pcb, n_edge, cf, c_wide);
  };
  dispatch_rows<L>(threads, launch, x);
}

template <typename scalar_t, int L, int RANK>
void launch_rotate_mix_bwd2(const scalar_t* gu,
                            const scalar_t* head,
                            RotationRows<scalar_t> x,
                            RotationRows<scalar_t> h_gx,
                            const scalar_t* wig,
                            const scalar_t* h_gwig,
                            const scalar_t* kc,
                            const scalar_t* h_gkc,
                            const scalar_t* cb,
                            scalar_t* gxe,
                            scalar_t* gw,
                            scalar_t* gkc,
                            scalar_t* pcb,
                            int64_t n_edge,
                            int cf,
                            int c_wide,
                            int threads,
                            cudaStream_t stream) {
  const auto launch = [&](auto nt, auto input, auto h) {
    constexpr int lanes = decltype(nt)::value;
    constexpr int blocks = rotation_blocks<L, lanes, true>();
    rotate_mix_bwd2_kernel<scalar_t, L, RANK, lanes, blocks>
        <<<n_edge, threads, 0, stream>>>(gu, head, input, h, wig, h_gwig, kc,
                                         h_gkc, cb, gxe, gw, gkc, pcb, n_edge,
                                         cf, c_wide);
  };
  dispatch_rows<L>(threads, launch, x, h_gx);
}

}  // namespace dpa4_sezm_kernels
