// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Fused SO(2) convolution value path for SeZM / DPA4 inference: kernels.
//
// One operator pair spans the whole per-edge path of one ``SO2Convolution``:
//
//   x_edge  = x[src[e]] + optional x_dst[dst[e]]            // (D, Cf)
//   x_local = Wigner_e @ x_edge                            // (RED, Cf)
//   u0      = degree_mix(x_local; kc[e], cb)              // (RED, Cf)
//   u       = gated_stack(u0; W0, W1, Gw)                 // n_layers
//   pre[n]  = rescale * sum_{dst[e]=n} alpha[e] * Wigner_e^T @ u
//   out[n]  = pre[n] * head_gate[n]
//
// Each edge uses the source feature plus the optional destination feature.
// The stack keeps live activations in registers and saves gated
// pre-activations, the final activation and attention weights for the backward
// pass. Each warp broadcasts activation tiles through shared memory. A block
// shares each weight panel across BE = WARPS * TM edges.

#pragma once

#include <cuda_pipeline.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include "device/nv/math/scalar/reduction.cuh"
#include "so2_conv.cuh"

namespace dpa4 {

/// Read one reduction step from the warp's shared activation tile.
template <int TM>
DPA4_DEV void broadcast_tile(const float* step, float (&av)[TM]) {
  if constexpr (TM == 4) {
    const float4 v = *reinterpret_cast<const float4*>(step);
    av[0] = v.x;
    av[1] = v.y;
    av[2] = v.z;
    av[3] = v.w;
  } else if constexpr (TM == 8) {
    const float4 first = *reinterpret_cast<const float4*>(step);
    const float4 second = *reinterpret_cast<const float4*>(step + 4);
    av[0] = first.x;
    av[1] = first.y;
    av[2] = first.z;
    av[3] = first.w;
    av[4] = second.x;
    av[5] = second.y;
    av[6] = second.z;
    av[7] = second.w;
  } else if constexpr (TM == 2) {
    const float2 v = *reinterpret_cast<const float2*>(step);
    av[0] = v.x;
    av[1] = v.y;
  } else {
#pragma unroll
    for (int i = 0; i < TM; ++i) {
      av[i] = step[i];
    }
  }
}

/// Accumulate a register tile of A @ W. The unrolled column-group loop
/// indexes the register tile at a compile-time slot. Lanes stage these
/// activations in a_s for broadcast across the warp. The panel loop stays
/// rolled to bound code size.
///
/// The host packs W as (KK / 4, NN, 4). A lane reads four reduction steps
/// for one output column with a single vector load. The block publishes
/// one panel before fetching its successor into the alternate buffer.
/// Warps outside a short tail still stage the panel and cross every barrier.
template <typename T, int TM, int AB, int TN, int JBEG, int KK, int NN>
DPA4_DEV void row_multiply(const float* __restrict__ w,
                           const float (&areg)[TM][AB],
                           float* w_s,
                           float* a_s,
                           int lane,
                           bool active,
                           float acc[TM][TN]) {
  static_assert(NN % kWarp == 0, "weight width must cover the column groups");
  static_assert(KK % kWarp == 0,
                "reduction depth must cover the column groups");
  static_assert(T::PK % 4 == 0, "panel depth must cover the packed step group");
  constexpr int PANEL_ELEMS = T::PK * NN;
  constexpr int PANELS = KK / T::PK;
  // Activation column groups, and the panels each of them spans.
  constexpr int GROUPS = KK / kWarp;
  constexpr int PANELS_PER_GROUP = kWarp / T::PK;
  static_assert(kWarp % T::PK == 0,
                "a column group must hold a whole number of panels");
  // A panel splits into 16-byte copies whenever its size allows, and single
  // floats otherwise; the narrow case only arises for gate projections whose
  // width is not a power of two.
  constexpr int VEC = (PANEL_ELEMS % (T::NT * 4) == 0) ? 4 : 1;
  constexpr int VPT = PANEL_ELEMS / (T::NT * VEC);
  static_assert(PANEL_ELEMS % (T::NT * VEC) == 0,
                "panel must split evenly over the block");
  const int tid = threadIdx.x;
  // One panel is staged with asynchronous copies while the previous one is
  // being consumed, so the transfer neither passes through registers nor
  // exposes its latency to the barrier that publishes it.
  const auto stage = [&](int panel) {
    const float* from = w + static_cast<int64_t>(panel) * PANEL_ELEMS;
    float* into = w_s + (panel & 1) * PANEL_ELEMS;
#pragma unroll
    for (int p = 0; p < VPT; ++p) {
      const int at = (tid + p * T::NT) * VEC;
      __pipeline_memcpy_async(into + at, from + at, VEC * sizeof(float));
    }
    __pipeline_commit();
  };
  // The staging region is shared with the outer-product and reduction phases
  // and with the trailing panels of the previous multiply, so the first copy
  // may not be issued before every warp of the block is done with it.
  __syncthreads();
  stage(0);
#pragma unroll
  for (int i = 0; i < TM; ++i) {
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      acc[i][j] = 0.f;
    }
  }
#pragma unroll
  for (int group = 0; group < GROUPS; ++group) {
    // Publish this column group into the warp-private stage. The slot is a
    // compile-time index, so the tile is read straight out of the registers.
    // The stage is step major, so one vector load broadcasts the whole edge
    // tile of a reduction step to every lane.
    if (active) {
      __syncwarp();
#pragma unroll
      for (int i = 0; i < TM; ++i) {
        a_s[lane * TM + i] = areg[i][JBEG + group];
      }
      __syncwarp();
    }
#pragma unroll 1
    for (int p = 0; p < PANELS_PER_GROUP; ++p) {
      const int panel = group * PANELS_PER_GROUP + p;
      // The buffer the next copy fills was last read one iteration ago; the
      // barrier orders that read before the overwrite.
      __syncthreads();
      if (panel + 1 < PANELS) {
        stage(panel + 1);
        __pipeline_wait_prior(1);
      } else {
        __pipeline_wait_prior(0);
      }
      __syncthreads();
      const float* w_cur = w_s + (panel & 1) * PANEL_ELEMS;
      if (!active) {
        continue;
      }
      const int t0 = p * T::PK;
      // Two step groups, eight reduction steps, is enough to cover the
      // shared-memory latency; unrolling a deeper panel in full costs more in
      // instruction fetch than it recovers.
#pragma unroll 2
      for (int t4 = 0; t4 < T::PK / 4; ++t4) {
        // One 16-byte load per column group carries the whole step group.
        float bv[TN][4];
#pragma unroll
        for (int j = 0; j < TN; ++j) {
          const float4 v = *reinterpret_cast<const float4*>(
              w_cur + (t4 * NN + j * kWarp + lane) * 4);
          bv[j][0] = v.x;
          bv[j][1] = v.y;
          bv[j][2] = v.z;
          bv[j][3] = v.w;
        }
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          float av[TM];
          broadcast_tile<TM>(a_s + (t0 + t4 * 4 + t) * TM, av);
#pragma unroll
          for (int i = 0; i < TM; ++i) {
#pragma unroll
            for (int j = 0; j < TN; ++j) {
              acc[i][j] += av[i] * bv[j][t];
            }
          }
        }
      }
    }
  }
}

/// Contract both order signs as one row stack against a shared weight.
/// The uniform runtime branch preserves the instantiation grid while halving
/// the reduction and output widths of reflection-preserving order blocks.
template <int L, int CF, typename T>
DPA4_DEV void order_multiply(const float* w,
                             const float (&u)[T::TM][ConvShape<L, CF>::RB],
                             float* scratch,
                             float* astage,
                             int warp,
                             int lane,
                             bool active,
                             bool parity,
                             float (&out)[T::TM][ConvShape<L, CF>::M1B]) {
  using S = ConvShape<L, CF>;
  if (!parity) {
    row_multiply<T, T::TM, S::RB, S::M1B, S::M0B, S::M1, S::M1>(
        w, u, scratch, astage + warp * T::TM * kWarp, lane, active, out);
    return;
  }
  constexpr int HALF = S::M1B / 2;
  float rows[2 * T::TM][HALF];
  float result[2 * T::TM][HALF];
#pragma unroll
  for (int i = 0; i < T::TM; ++i) {
#pragma unroll
    for (int j = 0; j < HALF; ++j) {
      rows[i][j] = active ? u[i][S::M0B + j] : 0.f;
      rows[T::TM + i][j] = active ? u[i][S::M0B + HALF + j] : 0.f;
    }
  }
  row_multiply<T, 2 * T::TM, HALF, HALF, 0, S::M1 / 2, S::M1 / 2>(
      w, rows, scratch, astage + warp * 2 * T::TM * kWarp, lane, active,
      result);
#pragma unroll
  for (int i = 0; i < T::TM; ++i) {
#pragma unroll
    for (int j = 0; j < HALF; ++j) {
      out[i][j] = result[i][j];
      out[i][HALF + j] = result[T::TM + i][j];
    }
  }
}

/// Stage the per-edge geometry and topology of one chunk.
template <int L, int CF, typename T>
DPA4_DEV void load_chunk(const ConvArgs& a,
                         const ConvSmem<L, CF, T>& sm,
                         int64_t beg,
                         int ne,
                         int focus,
                         int64_t* edge_s,
                         int64_t* peer_s) {
  using S = ConvShape<L, CF>;
  // Slots a short tail chunk leaves unfilled point at edge zero so every
  // address the padded lanes form stays in range; their results are discarded
  // by the ``e < ne`` guards on the stores.
  for (int i = threadIdx.x; i < T::BE; i += T::NT) {
    const int64_t edge = i < ne ? a.order[beg + i] : 0;
    edge_s[i] = edge;
    peer_s[i] = a.peer[edge];
  }
  __syncthreads();
  for (int idx = threadIdx.x; idx < ne * S::NW; idx += T::NT) {
    const int i = idx / S::NW;
    const int t = idx - i * S::NW;
    sm.wig[idx] = a.runs[edge_s[i] * S::NW + t];
  }
  for (int idx = threadIdx.x; idx < ne * a.kc_len; idx += T::NT) {
    const int i = idx / a.kc_len;
    sm.kc[idx] = a.kc[edge_s[i] * a.kc_len + (idx - i * a.kc_len)];
  }
  if (a.alpha != nullptr) {
    for (int i = threadIdx.x; i < ne; i += T::NT) {
      sm.alpha[i] = a.alpha[edge_s[i] * a.n_focus + focus];
    }
  }
}

/// Attention logits and the online-softmax update of one forward chunk.
///
/// The logit combines the scaled query-key dot product, the radial bias
/// and twice the log envelope. The epilogue normalizes the saved logits
/// after the segment maximum is known. Each chunk publishes the rescale
/// of the running node accumulator through softr.
template <int L, int CF, typename T>
DPA4_DEV void attention_chunk(const ConvArgs& a,
                              const ConvSmem<L, CF, T>& sm,
                              const int64_t* edge_s,
                              const int64_t* peer_s,
                              const float (&qv)[ConvShape<L, CF>::CFB],
                              int ne,
                              int focus,
                              int warp,
                              int lane) {
  using S = ConvShape<L, CF>;
  // === Step 1. Raw logits of this warp's edges ===
#pragma unroll
  for (int i = 0; i < T::TM; ++i) {
    const int e = warp * T::TM + i;
    if (e >= ne) {
      continue;
    }
    const int64_t edge = edge_s[e];
    const int64_t src_node = peer_s[e];
    const float ev = a.env[edge];
    float qk = 0.f;
    float bias = 0.f;
#pragma unroll
    for (int cb = 0; cb < S::CFB; ++cb) {
      const int ca = cb * kWarp + lane;
      const float kv =
          a.k[src_node * static_cast<int64_t>(a.c_wide) + focus * CF + ca];
      qk += qv[cb] * kv;
      bias += a.kc0[edge * static_cast<int64_t>(a.c_wide) + focus * CF + ca] *
              a.logit_w[focus * CF + ca];
    }
    // The operator serves one attention head, so the warp sum completes both
    // contractions over the full focus width.
    const float dot = deepmd::warp_reduce(qk) * a.inv_sqrt_ch;
    const float bias_sum = deepmd::warp_reduce(bias);
    if (lane == 0) {
      const float eff =
          ev > 0.f ? dot + bias_sum + 2.f * logf(ev) : -CUDART_INF_F;
      sm.alpha[e] = eff;
      a.alpha_out[edge * a.n_focus + focus] = eff;
    }
  }
  __syncthreads();

  // === Step 2. Fold the chunk into the running segment state ===
  if (warp == 0) {
    float local = -CUDART_INF_F;
    for (int e = lane; e < ne; e += kWarp) {
      local = fmaxf(local, sm.alpha[e]);
    }
    const float chunk_max = deepmd::warp_reduce_max(local);
    const float m_old = *sm.softm;
    const float m_new = fmaxf(m_old, chunk_max);
    float part = 0.f;
    for (int e = lane; e < ne; e += kWarp) {
      const float w = expf(sm.alpha[e] - m_new);
      // The cross-focus competition scales the finished weight outside the
      // softmax, so it multiplies the staged value but not the denominator.
      const float fs =
          (a.fscale == nullptr) ? 1.f : a.fscale[edge_s[e] * a.n_focus + focus];
      sm.alpha[e] = w * fs;
      part += w;
    }
    const float chunk_sum = deepmd::warp_reduce(part);
    if (lane == 0) {
      const float r = expf(m_old - m_new);
      *sm.softd = *sm.softd * r + chunk_sum;
      *sm.softm = m_new;
      *sm.softr = r;
    }
  }
  __syncthreads();
}

// Both weight planes use the same layer and focus offsets. The saved
// activation has an extra edge axis between the layer and focus axes.
template <int L, int CF>
struct StackLayout {
  using S = ConvShape<L, CF>;
  const ConvArgs& a;
  int focus;

  DPA4_DEV int64_t layer_focus(int layer) const {
    return static_cast<int64_t>(layer) * a.n_focus + focus;
  }
  DPA4_DEV int64_t w0(int layer) const {
    return layer_focus(layer) * S::M0 * S::M0;
  }
  DPA4_DEV int64_t w1(int layer) const {
    constexpr int64_t size = static_cast<int64_t>(S::M1) * S::M1;
    return layer_focus(layer) * (a.parity ? size / 4 : size);
  }
  DPA4_DEV int64_t gate(int layer) const {
    return layer_focus(layer) * CF * S::GATE;
  }
  DPA4_DEV float* state(int layer, int64_t edge) const {
    return a.z_all + ((layer * a.n_edge + edge) * a.n_focus + focus) * S::ROW;
  }
};

/// Select the radial mixer for one edge and channel.
template <int L, int CF, typename T>
DPA4_DEV DegreeMixer<L> mixer_of(const ConvArgs& a,
                                 const ConvSmem<L, CF, T>& sm,
                                 int e,
                                 int focus,
                                 int cb,
                                 int lane) {
  DegreeMixer<L> mix;
  mix.kc = sm.kc + e * a.kc_len;
  mix.cb = a.cb;
  mix.c_wide = a.c_wide;
  mix.channel = focus * CF + cb * kWarp + lane;
  mix.rank = a.rank;
  return mix;
}

/// Run the gated mixing stack over the register activation, saving one slot of
/// state per layer for the backward.
///
/// Gated layers save their pre-activation; the final identity layer saves the
/// finished activation, which is what lets the reverse sweep start at the
/// inverse rotation instead of replaying the forward.
template <int L, int CF, typename T>
DPA4_DEV void run_stack(const ConvArgs& a,
                        const ConvSmem<L, CF, T>& sm,
                        const int64_t* edge_s,
                        int focus,
                        int warp,
                        int lane,
                        int ne,
                        float (&ureg)[T::TM][ConvShape<L, CF>::RB]) {
  using S = ConvShape<L, CF>;
  const bool active = warp * T::TM < ne;
  const StackLayout<L, CF> layout{a, focus};
#pragma unroll 1
  for (int layer = 0; layer < a.n_layers; ++layer) {
    const bool gated = layer < a.n_layers - 1;
    float sg[T::TM][S::GB];
    float acc0[T::TM][S::M0B];
    row_multiply<T, T::TM, S::RB, S::M0B, 0, S::M0, S::M0>(
        a.w0 + layout.w0(layer), ureg, sm.scratch,
        sm.astage + warp * T::TM * kWarp, lane, active, acc0);
    if (gated) {
      float accg[T::TM][S::GB];
      row_multiply<T, T::TM, S::M0B, S::GB, 0, CF, S::GATE>(
          a.gw + layout.gate(layer), acc0, sm.scratch,
          sm.astage + warp * T::TM * kWarp, lane, active, accg);
#pragma unroll
      for (int i = 0; i < T::TM; ++i) {
#pragma unroll
        for (int j = 0; j < S::GB; ++j) {
          sg[i][j] = sigmoid_f(accg[i][j]);
        }
      }
    }
    if (active) {
#pragma unroll
      for (int i = 0; i < T::TM; ++i) {
        const int e = warp * T::TM + i;
        const bool store = e < ne;
        float* zp = layout.state(layer, edge_s[e]);
#pragma unroll
        for (int j = 0; j < S::M0B; ++j) {
          ureg[i][j] += gated ? ((j < S::CFB) ? silu_f(acc0[i][j])
                                              : acc0[i][j] * sg[i][j - S::CFB])
                              : acc0[i][j];
          if (store) {
            zp[j * kWarp + lane] = gated ? acc0[i][j] : ureg[i][j];
          }
        }
      }
    }
    float acc1[T::TM][S::M1B];
    order_multiply<L, CF, T>(a.w1 + layout.w1(layer), ureg, sm.scratch,
                             sm.astage, warp, lane, active, a.parity, acc1);
    if (active) {
#pragma unroll
      for (int i = 0; i < T::TM; ++i) {
        const int e = warp * T::TM + i;
        const bool store = e < ne;
        float* zp = layout.state(layer, edge_s[e]) + S::M0;
#pragma unroll
        for (int j = 0; j < S::M1B; ++j) {
          const int slot = S::M0B + j;
          ureg[i][slot] += gated ? acc1[i][j] * sg[i][j % S::GB] : acc1[i][j];
          if (store) {
            zp[j * kWarp + lane] = gated ? acc1[i][j] : ureg[i][slot];
          }
        }
      }
    }
  }
}

/// Reduce a per-warp, per-channel node accumulator across the block.
template <int L, int CF, typename T>
DPA4_DEV float reduce_node(const ConvSmem<L, CF, T>& sm,
                           int warp,
                           int lane,
                           float value) {
  float* red = sm.scratch;
  __syncthreads();
  red[warp * kWarp + lane] = value;
  __syncthreads();
  float v = 0.f;
#pragma unroll
  for (int w = 0; w < T::WARPS; ++w) {
    v += red[w * kWarp + lane];
  }
  return v;
}

template <int L, int CF, typename T>
__global__ __launch_bounds__(T::NT,
                             T::OCC) void so2_conv_fwd_kernel(ConvArgs a,
                                                              float* out,
                                                              float* pre_gate) {
  using S = ConvShape<L, CF>;
  extern __shared__ float smem[];
  ConvSmem<L, CF, T> sm;
  sm.bind(smem, a.kc_len, false, a.parity);
  __shared__ ConvEdgeIndices<T> indices;
  auto& [edge_s, peer_s] = indices;

  const int node = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid / kWarp;
  const int lane = tid & (kWarp - 1);
  for (int d = tid; d < S::DIM; d += T::NT) {
    sm.rescale[d] = a.rescale[d];
  }
  const int64_t beg = a.row_ptr[node];
  const int64_t end = a.row_ptr[node + 1];

  // === Step 1. One focus stream at a time ===
  // The focus loop is outermost so the node accumulator stays register sized.
  // Restaging the per-edge geometry per stream costs a few hundred bytes per
  // edge, against ``n_focus`` times the accumulator registers if it were not.
  for (int focus = 0; focus < a.n_focus; ++focus) {
    float oacc[S::CFB][S::DIM];
#pragma unroll
    for (int cb = 0; cb < S::CFB; ++cb) {
#pragma unroll
      for (int d = 0; d < S::DIM; ++d) {
        oacc[cb][d] = 0.f;
      }
    }
    // The query of the owning node and the softmax state of this stream. The
    // running maximum starts at the null-mass logit, which keeps an empty or
    // fully cut segment finite without a fallback branch.
    float qv[S::CFB];
#pragma unroll
    for (int cb = 0; cb < S::CFB; ++cb) {
      qv[cb] = a.q[static_cast<int64_t>(node) * a.c_wide + focus * CF +
                   cb * kWarp + lane];
    }
    if (tid == 0) {
      *sm.softm = a.null_logit[focus];
      *sm.softd = 0.f;
    }

    for (int64_t chunk = beg; chunk < end; chunk += T::BE) {
      const int64_t left = end - chunk;
      const int ne = left < T::BE ? static_cast<int>(left) : T::BE;
      __syncthreads();
      load_chunk<L, CF, T>(a, sm, chunk, ne, focus, edge_s, peer_s);
      __syncthreads();

      // === Step 2. Attention weights of this chunk, online softmax frame ===
      attention_chunk<L, CF, T>(a, sm, edge_s, peer_s, qv, ne, focus, warp,
                                lane);
#pragma unroll
      for (int cb = 0; cb < S::CFB; ++cb) {
        const float r = *sm.softr;
#pragma unroll
        for (int d = 0; d < S::DIM; ++d) {
          oacc[cb][d] *= r;
        }
      }

      // === Step 3. Rotate into the edge frame, then mix the radial degrees ===
      float ureg[T::TM][S::RB];  // (TM, ROW / 32) activation, lane-major
#pragma unroll
      for (int i = 0; i < T::TM; ++i) {
        const int e = warp * T::TM + i;
        if (e >= ne) {
#pragma unroll
          for (int j = 0; j < S::RB; ++j) {
            ureg[i][j] = 0.f;
          }
          continue;
        }
        const int64_t src_node = peer_s[e];
#pragma unroll
        for (int cb = 0; cb < S::CFB; ++cb) {
          const float* xp =
              a.x + src_node * a.x_sn + focus * CF + cb * kWarp + lane;
          float xv[S::DIM];  // (DIM,) packed node coefficients of one channel
#pragma unroll
          for (int j = 0; j < S::DIM; ++j) {
            xv[j] = xp[static_cast<int64_t>(j) * a.x_sd];
          }
          if (a.x_dst != nullptr) {
            // The destination row of a two-source message is the segment
            // node's own, shared by every edge of the block.
            const float* dp = a.x_dst + static_cast<int64_t>(node) * a.xd_sn +
                              focus * CF + cb * kWarp + lane;
#pragma unroll
            for (int j = 0; j < S::DIM; ++j) {
              xv[j] += dp[static_cast<int64_t>(j) * a.xd_sd];
            }
          }
          float xl[S::RED];  // (RED,) reduced local-frame coefficients
          rotate_to_local<L>(xv, sm.wig + e * S::NW, xl);
          float y[S::RED];
          degree_mix<L>(xl, mixer_of<L, CF, T>(a, sm, e, focus, cb, lane), y);
#pragma unroll
          for (int r = 0; r < S::RED; ++r) {
            ureg[i][r * S::CFB + cb] = y[r];
          }
        }
      }

      // === Step 4. Gated mixing stack ===
      run_stack<L, CF, T>(a, sm, edge_s, focus, warp, lane, ne, ureg);

      // === Step 5. Inverse rotation, attention weight, destination reduction
      // ===
#pragma unroll
      for (int i = 0; i < T::TM; ++i) {
        const int e = warp * T::TM + i;
        if (e >= ne) {
          continue;
        }
#pragma unroll
        for (int cb = 0; cb < S::CFB; ++cb) {
          float xl[S::RED];
#pragma unroll
          for (int r = 0; r < S::RED; ++r) {
            xl[r] = ureg[i][r * S::CFB + cb];
          }
          float rb[S::DIM];  // (DIM,) packed global-frame message
          rotate_to_global<L>(xl, sm.wig + e * S::NW, sm.alpha[e], rb);
#pragma unroll
          for (int d = 0; d < S::DIM; ++d) {
            oacc[cb][d] += rb[d];
          }
        }
      }
    }

    // === Step 6. Normalize, rescale, apply the output head gate, store ===
    // An empty row has only the null mass and skips chunk synchronization.
    const float denom =
        beg == end ? 1.f : *sm.softd + expf(a.null_logit[focus] - *sm.softm);
    const float gate =
        a.head_gate[static_cast<int64_t>(node) * a.n_focus + focus];
    for (int cb = 0; cb < S::CFB; ++cb) {
      const int channel = focus * CF + cb * kWarp + lane;
      for (int d = 0; d < S::DIM; ++d) {
        const float v = reduce_node(sm, warp, lane, oacc[cb][d]);
        if (warp == 0) {
          const int64_t idx =
              (static_cast<int64_t>(node) * S::DIM + d) * a.c_wide + channel;
          const float pre = v * sm.rescale[d] / denom;
          pre_gate[idx] = pre;
          out[idx] = pre * gate;
        }
      }
    }

    // === Step 7. Normalize the stashed logits into the weight output ===
    __syncthreads();
    for (int64_t p = beg + tid; p < end; p += T::NT) {
      const int64_t edge = a.order[p];
      const int64_t offset = edge * a.n_focus + focus;
      const float fs = a.fscale == nullptr ? 1.f : a.fscale[offset];
      float& weight = a.alpha_out[offset];
      weight = expf(weight - *sm.softm) / denom * fs;
    }
    __syncthreads();
  }
}

template <int L, int CF, typename T>
__global__ __launch_bounds__(T::NT, T::OCC) void so2_conv_bwd_kernel(
    ConvArgs a,
    const float* g_out,
    const float* w0t,
    const float* w1t,
    const float* gwt,
    float* g_x,
    float* g_runs,
    float* g_kc,
    float* g_alpha) {
  using S = ConvShape<L, CF>;
  extern __shared__ float smem[];
  ConvSmem<L, CF, T> sm;
  sm.bind(smem, a.kc_len, true, a.parity);
  __shared__ ConvEdgeIndices<T> indices;
  auto& [edge_s, peer_s] = indices;

  const int node = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid / kWarp;
  const int lane = tid & (kWarp - 1);
  for (int d = tid; d < S::DIM; d += T::NT) {
    sm.rescale[d] = a.rescale[d];
  }
  const int64_t beg = a.row_ptr[node];
  const int64_t end = a.row_ptr[node + 1];

  for (int focus = 0; focus < a.n_focus; ++focus) {
    const StackLayout<L, CF> layout{a, focus};
    // The whole segment shares one source node, so its feature is read once.
    float xnode[S::CFB][S::DIM];
#pragma unroll
    for (int cb = 0; cb < S::CFB; ++cb) {
      const float* xp = a.x + static_cast<int64_t>(node) * a.x_sn + focus * CF +
                        cb * kWarp + lane;
#pragma unroll
      for (int j = 0; j < S::DIM; ++j) {
        xnode[cb][j] = xp[static_cast<int64_t>(j) * a.x_sd];
      }
    }
    float gx_acc[S::CFB][S::DIM];
#pragma unroll
    for (int cb = 0; cb < S::CFB; ++cb) {
#pragma unroll
      for (int d = 0; d < S::DIM; ++d) {
        gx_acc[cb][d] = 0.f;
      }
    }

    for (int64_t chunk = beg; chunk < end; chunk += T::BE) {
      const int64_t left_n = end - chunk;
      const int ne = left_n < T::BE ? static_cast<int>(left_n) : T::BE;
      const bool active = warp * T::TM < ne;
      __syncthreads();
      load_chunk<L, CF, T>(a, sm, chunk, ne, focus, edge_s, peer_s);
      for (int idx = tid; idx < ne * S::NW; idx += T::NT) {
        sm.gwig[idx] = 0.f;
      }
      __syncthreads();

      // === Step 1. Load the saved final activation ===
      float ureg[T::TM][S::RB];  // final activation, then the cotangent
#pragma unroll
      for (int i = 0; i < T::TM; ++i) {
        const float* zp =
            layout.state(a.n_layers - 1, edge_s[warp * T::TM + i]);
#pragma unroll
        for (int j = 0; j < S::RB; ++j) {
          ureg[i][j] = zp[j * kWarp + lane];
        }
      }

      // === Step 2. Inverse-rotation VJP, alpha gradient, Wigner outer product
      // === One warp owns one edge's full channel set, which is what makes the
      // alpha and Wigner channel reductions warp-local.
      float* ob = sm.scratch + warp * S::OUTER;
#pragma unroll
      for (int i = 0; i < T::TM; ++i) {
        const int e = warp * T::TM + i;
        if (e >= ne) {
#pragma unroll
          for (int j = 0; j < S::RB; ++j) {
            ureg[i][j] = 0.f;
          }
          continue;
        }
        const int64_t dst = peer_s[e];
        float ga[S::CFB];
#pragma unroll
        for (int cb = 0; cb < S::CFB; ++cb) {
          float uf[S::RED];
#pragma unroll
          for (int r = 0; r < S::RED; ++r) {
            uf[r] = ureg[i][r * S::CFB + cb];
          }
          float rb[S::DIM];
          rotate_to_global<L>(uf, sm.wig + e * S::NW, 1.f, rb);
          const float* gp =
              g_out + dst * S::DIM * a.c_wide + focus * CF + cb * kWarp + lane;
          const float gate = a.head_gate[dst * a.n_focus + focus];
          const float wgt = sm.alpha[e];
          float g_rb[S::DIM];
          ga[cb] = 0.f;
#pragma unroll
          for (int d = 0; d < S::DIM; ++d) {
            const float gv =
                sm.rescale[d] * gate * gp[static_cast<int64_t>(d) * a.c_wide];
            g_rb[d] = wgt * gv;
            ga[cb] += gv * rb[d];
          }
          float g_uf[S::RED];
          rotate_to_global_vjp<L>(g_rb, sm.wig + e * S::NW, 1.f, g_uf);
#pragma unroll
          for (int r = 0; r < S::RED; ++r) {
            ob[r * kStageStride + lane] = uf[r];
          }
#pragma unroll
          for (int d = 0; d < S::DIM; ++d) {
            ob[(S::RED + d) * kStageStride + lane] = g_rb[d];
          }
          __syncwarp();
          accumulate_wigner_grad<L>(ob, ob + S::RED * kStageStride, lane,
                                    sm.gwig + e * S::NW);
          __syncwarp();
#pragma unroll
          for (int r = 0; r < S::RED; ++r) {
            ureg[i][r * S::CFB + cb] = g_uf[r];
          }
        }
        float part = 0.f;
#pragma unroll
        for (int cb = 0; cb < S::CFB; ++cb) {
          part += ga[cb];
        }
        const float sum = deepmd::warp_reduce(part);
        if (lane == 0) {
          g_alpha[edge_s[e] * a.n_focus + focus] = sum;
        }
      }

      // === Step 3. Reverse the identity layer ===
      {
        float acc0[T::TM][S::M0B];
        row_multiply<T, T::TM, S::RB, S::M0B, 0, S::M0, S::M0>(
            w0t + layout.w0(a.n_layers - 1), ureg, sm.scratch,
            sm.astage + warp * T::TM * kWarp, lane, active, acc0);
        float acc1[T::TM][S::M1B];
        order_multiply<L, CF, T>(w1t + layout.w1(a.n_layers - 1), ureg,
                                 sm.scratch, sm.astage, warp, lane, active,
                                 a.parity, acc1);
#pragma unroll
        for (int i = 0; i < T::TM; ++i) {
#pragma unroll
          for (int j = 0; j < S::M0B; ++j) {
            ureg[i][j] += acc0[i][j];
          }
#pragma unroll
          for (int j = 0; j < S::M1B; ++j) {
            ureg[i][S::M0B + j] += acc1[i][j];
          }
        }
      }

      // === Step 4. Reverse the gated layers ===
#pragma unroll 1
      for (int layer = a.n_layers - 2; layer >= 0; --layer) {
        // The saved pre-activation is fetched before the gate projection so its
        // latency is covered by that multiply rather than exposed on the
        // point-wise use that follows.
        float zr[T::TM][S::RB];
#pragma unroll
        for (int i = 0; i < T::TM; ++i) {
          const float* zp = layout.state(layer, edge_s[warp * T::TM + i]);
#pragma unroll
          for (int j = 0; j < S::RB; ++j) {
            zr[i][j] = zp[j * kWarp + lane];
          }
        }
        float z0[T::TM][S::M0B];
#pragma unroll
        for (int i = 0; i < T::TM; ++i) {
#pragma unroll
          for (int j = 0; j < S::M0B; ++j) {
            z0[i][j] = zr[i][j];
          }
        }
        float sg[T::TM][S::GB];
        {
          float accg[T::TM][S::GB];
          row_multiply<T, T::TM, S::M0B, S::GB, 0, CF, S::GATE>(
              a.gw + layout.gate(layer), z0, sm.scratch,
              sm.astage + warp * T::TM * kWarp, lane, active, accg);
#pragma unroll
          for (int i = 0; i < T::TM; ++i) {
#pragma unroll
            for (int j = 0; j < S::GB; ++j) {
              sg[i][j] = sigmoid_f(accg[i][j]);
            }
          }
        }
        float gsave[T::TM][S::RB];
        float gsp[T::TM][S::GB];
#pragma unroll
        for (int i = 0; i < T::TM; ++i) {
          float gs[S::GB];
#pragma unroll
          for (int q = 0; q < S::GB; ++q) {
            gs[q] = 0.f;
          }
#pragma unroll
          for (int j = 0; j < S::M0B; ++j) {
            const float g = ureg[i][j];
            gsave[i][j] = g;
            if (j < S::CFB) {
              ureg[i][j] = g * silu_grad(zr[i][j]);
            } else {
              const int q = j - S::CFB;
              ureg[i][j] = g * sg[i][q];
              gs[q] += g * zr[i][j];
            }
          }
#pragma unroll
          for (int j = 0; j < S::M1B; ++j) {
            const int slot = S::M0B + j;
            const float g = ureg[i][slot];
            gsave[i][slot] = g;
            const int q = j % S::GB;
            ureg[i][slot] = g * sg[i][q];
            gs[q] += g * zr[i][slot];
          }
#pragma unroll
          for (int q = 0; q < S::GB; ++q) {
            const float s = sg[i][q];
            gsp[i][q] = gs[q] * s * (1.f - s);
          }
        }
        // The gate-weight path folds into the scalar block of the cotangent.
        {
          float accs[T::TM][S::CFB];
          row_multiply<T, T::TM, S::GB, S::CFB, 0, S::GATE, CF>(
              gwt + layout.gate(layer), gsp, sm.scratch,
              sm.astage + warp * T::TM * kWarp, lane, active, accs);
#pragma unroll
          for (int i = 0; i < T::TM; ++i) {
#pragma unroll
            for (int j = 0; j < S::CFB; ++j) {
              ureg[i][j] += accs[i][j];
            }
          }
        }
        float acc0[T::TM][S::M0B];
        row_multiply<T, T::TM, S::RB, S::M0B, 0, S::M0, S::M0>(
            w0t + layout.w0(layer), ureg, sm.scratch,
            sm.astage + warp * T::TM * kWarp, lane, active, acc0);
        float acc1[T::TM][S::M1B];
        order_multiply<L, CF, T>(w1t + layout.w1(layer), ureg, sm.scratch,
                                 sm.astage, warp, lane, active, a.parity, acc1);
#pragma unroll
        for (int i = 0; i < T::TM; ++i) {
#pragma unroll
          for (int j = 0; j < S::M0B; ++j) {
            ureg[i][j] = gsave[i][j] + acc0[i][j];
          }
#pragma unroll
          for (int j = 0; j < S::M1B; ++j) {
            ureg[i][S::M0B + j] = gsave[i][S::M0B + j] + acc1[i][j];
          }
        }
      }

      // The outer-product staging below overlays the weight-panel region, so
      // every warp must be past the multiplies before the first write.
      __syncthreads();

      // === Step 5. Mixer and rotation VJP into the node and edge gradients ===
#pragma unroll
      for (int i = 0; i < T::TM; ++i) {
        const int e = warp * T::TM + i;
        // A padded slot aliases edge zero, so its cotangent would otherwise
        // enter both the node accumulator and edge zero's own gradients. The
        // whole body is warp uniform, so skipping it crosses no barrier.
        if (e >= ne) {
          continue;
        }
#pragma unroll
        for (int cb = 0; cb < S::CFB; ++cb) {
          // The gathered input of the edge: the segment's source row, plus the
          // peer's destination row for a two-source message.
          float xin[S::DIM];
#pragma unroll
          for (int d = 0; d < S::DIM; ++d) {
            xin[d] = xnode[cb][d];
          }
          if (a.x_dst != nullptr) {
            const float* dp =
                a.x_dst + peer_s[e] * a.xd_sn + focus * CF + cb * kWarp + lane;
#pragma unroll
            for (int d = 0; d < S::DIM; ++d) {
              xin[d] += dp[static_cast<int64_t>(d) * a.xd_sd];
            }
          }
          float xl[S::RED];
          rotate_to_local<L>(xin, sm.wig + e * S::NW, xl);
          float g_y[S::RED];
#pragma unroll
          for (int r = 0; r < S::RED; ++r) {
            g_y[r] = ureg[i][r * S::CFB + cb];
          }
          const DegreeMixer<L> mix =
              mixer_of<L, CF, T>(a, sm, e, focus, cb, lane);
          float g_xl[S::RED];
          degree_mix_vjp<L>(g_y, mix, g_xl);
          float g_packed[S::DIM];
          rotate_to_local_vjp<L>(g_xl, sm.wig + e * S::NW, g_packed);
#pragma unroll
          for (int d = 0; d < S::DIM; ++d) {
            gx_acc[cb][d] += g_packed[d];
          }
          if (a.g_edge != nullptr) {
            // Every (edge, channel) pair is visited once, by the block owning
            // the edge's source and the focus stream owning the channel.
            float* gp = a.g_edge + edge_s[e] * S::DIM * a.c_wide + focus * CF +
                        cb * kWarp + lane;
#pragma unroll
            for (int d = 0; d < S::DIM; ++d) {
              gp[static_cast<int64_t>(d) * a.c_wide] = g_packed[d];
            }
          }
          accumulate_mixer_grad<L>(g_y, xl, mix, lane, ob,
                                   g_kc + edge_s[e] * a.kc_len);
#pragma unroll
          for (int r = 0; r < S::RED; ++r) {
            ob[r * kStageStride + lane] = g_xl[r];
          }
#pragma unroll
          for (int d = 0; d < S::DIM; ++d) {
            ob[(S::RED + d) * kStageStride + lane] = xin[d];
          }
          __syncwarp();
          accumulate_wigner_grad<L>(ob, ob + S::RED * kStageStride, lane,
                                    sm.gwig + e * S::NW);
          __syncwarp();
        }
      }
      // === Step 6. Scatter the packed-run cotangent ===
      // The contraction onto the quaternions is a standalone kernel; each edge
      // belongs to exactly one block and the focus streams visit it
      // sequentially, so the read-modify-write is exclusive.
      __syncthreads();
      for (int idx = tid; idx < ne * S::NW; idx += T::NT) {
        const int i = idx / S::NW;
        const int t = idx - i * S::NW;
        g_runs[edge_s[i] * S::NW + t] += sm.gwig[idx];
      }
    }

    // === Step 7. Reduce the node gradient across the block ===
    for (int cb = 0; cb < S::CFB; ++cb) {
      for (int d = 0; d < S::DIM; ++d) {
        const float v = reduce_node(sm, warp, lane, gx_acc[cb][d]);
        if (warp == 0) {
          g_x[(static_cast<int64_t>(node) * S::DIM + d) * a.c_wide +
              focus * CF + cb * kWarp + lane] = v;
        }
      }
    }
  }
}

}  // namespace dpa4
