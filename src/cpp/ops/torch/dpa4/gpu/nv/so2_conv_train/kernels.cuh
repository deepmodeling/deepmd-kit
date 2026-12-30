// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Kernel body of the fused SO(2) value-path training forward. Included by
// the per-degree instantiation units and by the host file; the kernel lives
// in a named namespace so explicit instantiations link across translation
// units. The header carries device code and its launcher only and stays free
// of ATen, so the instantiation units compile without the framework headers;
// the launcher reports failures as CUDA status codes for the host to raise.

#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <type_traits>

#include "dpa4/gpu/nv/sezm_mixer_layout.cuh"
#include "dpa4/gpu/nv/sezm_train_rows.cuh"

namespace dpa4_sezm_kernels {

constexpr int kThreads = 256;

// Consecutive edge slots start in different banks. Two activation tiles
// alternate between layers and share storage with the scalar gate staging.
struct ValueTile {
  int activation_stride;
  int gate_stride;
  int elements;

  __host__ __device__ ValueTile(int n_focus, int row_w, int lg)
      : activation_stride(n_focus * row_w + 1),
        gate_stride(n_focus * lg + 1),
        elements(2 * activation_stride + gate_stride + n_focus) {}
};

// One warp computes a single focus logit. Only lane zero consumes it.
// Resident tiles keep the scalar row in accumulator precision. Composed
// kernels read the working-precision row produced by the rotation.
template <typename row_t, typename scalar_t, typename acc_t>
__device__ __forceinline__ acc_t competition_logit(const row_t* gate,
                                                   const scalar_t* w_fc,
                                                   const scalar_t* bias,
                                                   const scalar_t* norm_scale,
                                                   int focus,
                                                   int n_focus,
                                                   int cf,
                                                   int lane,
                                                   acc_t norm_eps,
                                                   acc_t inv_tau) {
  acc_t logit = 0;
  acc_t sq = 0;
  if (norm_scale != nullptr) {
    for (int channel = lane; channel < cf; channel += 32) {
      const acc_t v = (acc_t)gate[channel];
      logit += v * (acc_t)norm_scale[(long)focus * cf + channel] *
               (acc_t)w_fc[channel * n_focus + focus];
      sq += v * v;
    }
  } else {
    for (int channel = lane; channel < cf; channel += 32) {
      logit += (acc_t)gate[channel] * (acc_t)w_fc[channel * n_focus + focus];
    }
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    logit += __shfl_down_sync(0xffffffff, logit, offset);
    sq += __shfl_down_sync(0xffffffff, sq, offset);
  }
  if (lane == 0) {
    if (norm_scale != nullptr) {
      logit /= sqrt(sq / (acc_t)cf + norm_eps);
    }
    if (bias != nullptr) {
      logit += (acc_t)bias[focus];
    }
  }
  return logit * inv_tau;
}

template <typename acc_t>
__device__ __forceinline__ acc_t smooth_weight(acc_t numerator,
                                               acc_t denominator,
                                               acc_t smoothing,
                                               int n_focus) {
  return numerator / denominator * (acc_t(1) - smoothing) +
         smoothing / (acc_t)n_focus;
}

// A weight column covers one m = 0 block or one |m| = 1 block. Parity
// reuses the signed block's weights for both signs but reads separate rows.
// Each weight load feeds every edge in the tile.
template <int TE, typename scalar_t, typename acc_t>
__device__ __forceinline__ void mixing_column(const acc_t* u,
                                              const scalar_t* w0,
                                              const scalar_t* w1,
                                              int focus,
                                              int column,
                                              int m0,
                                              int m1,
                                              int row_w,
                                              int stride,
                                              acc_t (&result)[TE]) {
  const bool scalar_block = column < m0;
  const int width = scalar_block ? m0 : m1;
  const int local = scalar_block ? column : (column - m0) % m1;
  const int start = focus * row_w + column - local;
  const scalar_t* w = (scalar_block ? w0 : w1) + (long)focus * width * width;
#pragma unroll
  for (int e = 0; e < TE; ++e) {
    result[e] = 0;
  }
#pragma unroll 4
  for (int i = 0; i < width; ++i) {
    const acc_t weight = (acc_t)w[(long)i * width + local];
#pragma unroll
    for (int e = 0; e < TE; ++e) {
      result[e] += u[e * stride + start + i] * weight;
    }
  }
}

// One block owns TE edges. Keeping all TE activations in shared memory
// lets the mixing stack reuse each weight column across these edges.
template <typename scalar_t, int L, int RANK, int TE>
__global__ void so2_value_fwd_kernel(
    RotationRows<scalar_t> x,
    const scalar_t* __restrict__ wig,
    const scalar_t* __restrict__ kc,
    const scalar_t* __restrict__ cb,
    const scalar_t* __restrict__ w_fc,
    const scalar_t* __restrict__ fc_bias,
    const scalar_t* __restrict__ norm_scale,
    const scalar_t* __restrict__ w0_all,
    const scalar_t* __restrict__ w1_all,
    const scalar_t* __restrict__ gw_all,
    scalar_t* __restrict__ x_out,
    scalar_t* __restrict__ z_all,
    scalar_t* __restrict__ u_final,
    typename acc_type<scalar_t>::type* __restrict__ alpha_out,
    long n_edge,
    int cf,
    int n_focus,
    int n_gated,
    bool apply_alpha,
    bool has_bias,
    bool parity,
    typename acc_type<scalar_t>::type inv_tau,
    typename acc_type<scalar_t>::type label_smooth,
    typename acc_type<scalar_t>::type norm_eps) {
  using acc_t = typename acc_type<scalar_t>::type;
  constexpr int NS0 = L + 1;
  constexpr int RED = 3 * L + 1;
  constexpr int DIM = (L + 1) * (L + 1);
  constexpr int NW = 3 * DIM - 2;
  const long edge0 = (long)blockIdx.x * TE;
  if (edge0 >= n_edge) {
    return;
  }
  const int n_here = (int)min((long)TE, n_edge - edge0);
  const int c_wide = n_focus * cf;
  const int row_w = RED * cf;
  const int m0 = NS0 * cf;
  const int lg = L * cf;
  const int m1 = parity ? lg : 2 * lg;
  const int frow = n_focus * row_w;
  const ValueTile tile(n_focus, row_w, lg);
  const int frow_p = tile.activation_stride;
  const int slg_p = tile.gate_stride;

  extern __shared__ char smem_raw[];
  acc_t* u_a = reinterpret_cast<acc_t*>(smem_raw);  // TE * (F * ROW + 1)
  acc_t* u_b = u_a + TE * frow_p;                   // TE * (F * ROW + 1)
  acc_t* sig = u_b + TE * frow_p;                   // TE * (F * L*CF + 1)
  acc_t* alp = sig + TE * slg_p;                    // TE * F

  // === Phase R. Rotate + radial degree mixing into shared memory ===
  for (int slot = threadIdx.x; slot < TE * c_wide; slot += blockDim.x) {
    const int e = slot / c_wide;
    const int c = slot % c_wide;
    const long edge = edge0 + e;
    const int f = c / cf;
    const int cfi = c % cf;
    acc_t* ub = u_a + e * frow_p + f * row_w + cfi;
    if (e >= n_here) {
      // Inactive tile slots hold zeros so the uniform phases below stay
      // NaN-free; nothing of theirs is ever written back.
      for (int o = 0; o < RED; ++o) {
        ub[o * cf] = acc_t(0);
      }
      continue;
    }
    const scalar_t* db = wig + edge * NW;
    acc_t xr[DIM];
    // The resident forward and both rotation derivatives use the same
    // working-precision endpoint sum before promotion to the accumulator.
    const auto gather = [&](const auto& rows) {
      const auto channel = rows.channel(edge, c);
#pragma unroll
      for (int r = 0; r < DIM; ++r) {
        xr[r] = (acc_t)channel[r];
      }
    };
    if (x.destination.data) {
      gather(x);
    } else {
      gather(x.source);
    }
    acc_t xl[RED];
    rotate_lane<scalar_t, L>(xr, db, xl);
    mix_lane<L, RANK>(xl, kc, cb, edge, c, c_wide, ub, cf);
  }
  __syncthreads();

  // === Phase A. Cross-focus competition weight from the l = 0 scalars ===
  // One warp owns one (tile slot, focus) pair: the lanes stride the scalar
  // channels and reduce by shuffles, so no block-wide barrier sits between
  // the pairs.
  {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_warps = (int)(blockDim.x >> 5);
    for (int pair = warp; pair < TE * n_focus; pair += n_warps) {
      const int e = pair / n_focus;
      const int f = pair % n_focus;
      if (e >= n_here) {
        continue;
      }
      const long edge = edge0 + e;
      if (!apply_alpha) {
        if (lane == 0) {
          alp[e * n_focus + f] = acc_t(1);
          alpha_out[edge * n_focus + f] = acc_t(1);
        }
        continue;
      }
      // Lane-strided dot of the scalar row with the head column, then the
      // full softmax evaluated redundantly per pair (n_focus is at most 4).
      // An active competition norm folds its per-focus scales into the
      // projection and rescales the logit by the inverse RMS of the gate
      // row, accumulated in the same pass.
      acc_t logits[kMaxFocus];
      for (int g = 0; g < n_focus; ++g) {
        const acc_t* gate = u_a + e * frow_p + g * row_w;
        logits[g] = competition_logit(gate, w_fc, has_bias ? fc_bias : nullptr,
                                      norm_scale, g, n_focus, cf, lane,
                                      norm_eps, inv_tau);
      }
      if (lane == 0) {
        acc_t mx = acc_t(-1e30);
        for (int g = 0; g < n_focus; ++g) {
          mx = max(mx, logits[g]);
        }
        acc_t denom = 0;
        for (int g = 0; g < n_focus; ++g) {
          logits[g] = exp_a(logits[g] - mx);
          denom += logits[g];
        }
        const acc_t a = smooth_weight(logits[f], denom, label_smooth, n_focus);
        alp[e * n_focus + f] = a;
        alpha_out[edge * n_focus + f] = a;
      }
    }
  }
  __syncthreads();

  // === Phase M. Gated mixing layers, activations resident in shared memory
  // (u_cur -> u_nxt double buffer; the pre-activations stream to z_all).
  // Every weight column is read once and contracted against all TE tile
  // slots in registers. ===
  acc_t* u_cur = u_a;
  acc_t* u_nxt = u_b;
  for (int layer = 0; layer < n_gated; ++layer) {
    const scalar_t* w0 = w0_all + (long)layer * n_focus * m0 * m0;
    const scalar_t* w1 = w1_all + (long)layer * n_focus * m1 * m1;
    const scalar_t* gw = gw_all + (long)layer * n_focus * cf * lg;
    scalar_t* z_l = z_all + (long)layer * n_focus * n_edge * row_w;

    // Scalar block first: the gates need it.
    for (int col = threadIdx.x; col < n_focus * cf; col += blockDim.x) {
      const int f = col / cf;
      const int o = col % cf;
      acc_t acc[TE];
      mixing_column(u_cur, w0, w1, f, o, m0, m1, row_w, frow_p, acc);
#pragma unroll
      for (int e = 0; e < TE; ++e) {
        if (e < n_here) {
          z_l[(long)f * n_edge * row_w + (edge0 + e) * row_w + o] =
              (scalar_t)acc[e];
        }
        // Staged for the gate projection below.
        u_nxt[e * frow_p + f * row_w + o] = acc[e];
      }
    }
    __syncthreads();

    // Gate sigmoids: q = z_s G, one output lane per (focus, gate column).
    for (int col = threadIdx.x; col < n_focus * lg; col += blockDim.x) {
      const int f = col / lg;
      const int g = col % lg;
      const scalar_t* gwf = gw + (long)f * cf * lg;
      acc_t acc[TE];
#pragma unroll
      for (int e = 0; e < TE; ++e) {
        acc[e] = 0;
      }
#pragma unroll 4
      for (int i = 0; i < cf; ++i) {
        const acc_t w = (acc_t)gwf[(long)i * lg + g];
#pragma unroll
        for (int e = 0; e < TE; ++e) {
          acc[e] += u_nxt[e * frow_p + f * row_w + i] * w;
        }
      }
#pragma unroll
      for (int e = 0; e < TE; ++e) {
        sig[e * slg_p + f * lg + g] = sigmoid_a(acc[e]);
      }
    }
    __syncthreads();

    // Remaining columns: pre-activation GEMV, gate, residual into u_nxt.
    for (int col = threadIdx.x; col < frow; col += blockDim.x) {
      const int f = col / row_w;
      const int o = col % row_w;
      acc_t z[TE];
      if (o < cf) {
#pragma unroll
        for (int e = 0; e < TE; ++e) {
          z[e] = u_nxt[e * frow_p + f * row_w + o];  // staged scalar
        }
      } else {
        mixing_column(u_cur, w0, w1, f, o, m0, m1, row_w, frow_p, z);
      }
#pragma unroll
      for (int e = 0; e < TE; ++e) {
        if (o >= cf && e < n_here) {
          z_l[(long)f * n_edge * row_w + (edge0 + e) * row_w + o] =
              (scalar_t)z[e];
        }
        acc_t act;
        if (o < cf) {
          act = z[e] * sigmoid_a(z[e]);
        } else if (o < m0) {
          act = z[e] * sig[e * slg_p + f * lg + (o - cf)];
        } else {
          act = z[e] * sig[e * slg_p + f * lg + ((o - m0) % lg)];
        }
        u_nxt[e * frow_p + f * row_w + o] =
            u_cur[e * frow_p + f * row_w + o] + act;
      }
    }
    __syncthreads();
    acc_t* t = u_cur;
    u_cur = u_nxt;
    u_nxt = t;
  }

  // === Phase F. Final identity layer, edge-major store with the scale ===
  for (int col = threadIdx.x; col < frow; col += blockDim.x) {
    const int f = col / row_w;
    const int o = col % row_w;
    const scalar_t* w0 = w0_all + (long)n_gated * n_focus * m0 * m0;
    const scalar_t* w1 = w1_all + (long)n_gated * n_focus * m1 * m1;
    acc_t z[TE];
    mixing_column(u_cur, w0, w1, f, o, m0, m1, row_w, frow_p, z);
#pragma unroll
    for (int e = 0; e < TE; ++e) {
      if (e >= n_here) {
        continue;
      }
      const long edge = edge0 + e;
      const acc_t u = u_cur[e * frow_p + f * row_w + o];
      const acc_t v = (u + z[e]) * alp[e * n_focus + f];
      x_out[(edge * n_focus + f) * (long)row_w + o] = (scalar_t)v;
      u_final[(long)f * n_edge * row_w + edge * row_w + o] = (scalar_t)u;
    }
  }
}

// ---------------------------------------------------------------------------
// Host launcher: rank and tile width switch inside the per-degree unit so
// the device code of each degree is compiled and launched within one
// translation unit (no relocatable device code required). Returns the status
// of the dynamic shared-memory request, or cudaErrorInvalidValue for a rank
// outside the compiled grid; errors of the launch itself surface through
// cudaGetLastError at the caller.
// ---------------------------------------------------------------------------
template <typename scalar_t, int L>
cudaError_t launch_so2_value_fwd(RotationRows<scalar_t> x,
                                 const scalar_t* wig,
                                 const scalar_t* kc,
                                 const scalar_t* cb,
                                 const scalar_t* w_fc,
                                 const scalar_t* fc_bias,
                                 const scalar_t* norm_scale,
                                 const scalar_t* w0_all,
                                 const scalar_t* w1_all,
                                 const scalar_t* gw_all,
                                 scalar_t* x_out,
                                 scalar_t* z_all,
                                 scalar_t* u_final,
                                 typename acc_type<scalar_t>::type* alpha_out,
                                 long n_edge,
                                 int cf,
                                 int n_focus,
                                 int n_gated,
                                 bool apply_alpha,
                                 bool has_bias,
                                 bool parity,
                                 typename acc_type<scalar_t>::type inv_tau,
                                 typename acc_type<scalar_t>::type label_smooth,
                                 typename acc_type<scalar_t>::type norm_eps,
                                 int rank,
                                 int te,
                                 long n_blocks,
                                 size_t smem_bytes,
                                 cudaStream_t stream) {
  auto run = [&](auto rc, auto tc) -> cudaError_t {
    auto kernel = so2_value_fwd_kernel<scalar_t, L, decltype(rc)::value,
                                       decltype(tc)::value>;
    if (smem_bytes > 48 * 1024) {
      const cudaError_t error = cudaFuncSetAttribute(
          kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
      if (error != cudaSuccess) {
        return error;
      }
    }
    kernel<<<n_blocks, kThreads, smem_bytes, stream>>>(
        x, wig, kc, cb, w_fc, fc_bias, norm_scale, w0_all, w1_all, gw_all,
        x_out, z_all, u_final, alpha_out, n_edge, cf, n_focus, n_gated,
        apply_alpha, has_bias, parity, inv_tau, label_smooth, norm_eps);
    return cudaSuccess;
  };
  auto by_te = [&](auto rc) -> cudaError_t {
    // Single and mixed precision use the composed path for smaller tiles.
    if constexpr (std::is_same_v<scalar_t, double>) {
      switch (te) {
        case 1:
          return run(rc, std::integral_constant<int, 1>{});
        case 2:
          return run(rc, std::integral_constant<int, 2>{});
        case 4:
          return run(rc, std::integral_constant<int, 4>{});
      }
    }
    return run(rc, std::integral_constant<int, 8>{});
  };
  switch (rank) {
#define DPA4_RANK(R) \
  case R:            \
    return by_te(std::integral_constant<int, R>{});
#include "dpa4/gpu/nv/ranks.def"
#undef DPA4_RANK
    default:
      return cudaErrorInvalidValue;
  }
}

}  // namespace dpa4_sezm_kernels
