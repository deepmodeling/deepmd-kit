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

#include "device/nv/dispatch/device_profile.h"
#include "device/nv/dpa4/rotate_mix/rows.cuh"
#include "device/nv/dpa4/rows/mixer_layout.cuh"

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
// Both layouts consume the same working-precision rotation values.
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
      logit += v * (acc_t)norm_scale[(int64_t)focus * cf + channel] *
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
__device__ __forceinline__ void normalize_competition(acc_t* logits,
                                                      int n_focus) {
  acc_t maximum = logits[0];
  for (int f = 1; f < n_focus; ++f) {
    maximum = max(maximum, logits[f]);
  }
  acc_t denominator = 0;
  for (int f = 0; f < n_focus; ++f) {
    logits[f] = exp_a(logits[f] - maximum);
    denominator += logits[f];
  }
  for (int f = 0; f < n_focus; ++f) {
    logits[f] /= denominator;
  }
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
  const bool order_zero = column < m0;
  const int width = order_zero ? m0 : m1;
  const int local = order_zero ? column : (column - m0) % m1;
  const int start = focus * row_w + column - local;
  const scalar_t* w = (order_zero ? w0 : w1) + (int64_t)focus * width * width;
#pragma unroll
  for (int e = 0; e < TE; ++e) {
    result[e] = 0;
  }
#pragma unroll 4
  for (int i = 0; i < width; ++i) {
    const acc_t weight = (acc_t)w[(int64_t)i * width + local];
#pragma unroll
    for (int e = 0; e < TE; ++e) {
      result[e] += u[e * stride + start + i] * weight;
    }
  }
  // The next projection and its pullback consume the same rounded values.
#pragma unroll
  for (int e = 0; e < TE; ++e) {
    result[e] = (scalar_t)result[e];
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
    scalar_t* __restrict__ u_all,
    typename acc_type<scalar_t>::type* __restrict__ probability,
    typename acc_type<scalar_t>::type* __restrict__ unscaled,
    int64_t n_edge,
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
  const int64_t edge0 = (int64_t)blockIdx.x * TE;
  if (edge0 >= n_edge) {
    return;
  }
  const int n_here = (int)min((int64_t)TE, n_edge - edge0);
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
    const int64_t edge = edge0 + e;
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
  // Each warp computes the complete set of logits for one edge.
  const int lane = threadIdx.x & 31;
  for (int e = threadIdx.x >> 5; e < n_here; e += blockDim.x >> 5) {
    acc_t logits[kMaxFocus];
    if (apply_alpha) {
      for (int f = 0; f < n_focus; ++f) {
        const acc_t* gate = u_a + e * frow_p + f * row_w;
        logits[f] = competition_logit(gate, w_fc, has_bias ? fc_bias : nullptr,
                                      norm_scale, f, n_focus, cf, lane,
                                      norm_eps, inv_tau);
      }
    }
    if (lane == 0) {
      if (apply_alpha) {
        normalize_competition(logits, n_focus);
      }
      for (int f = 0; f < n_focus; ++f) {
        const acc_t p = apply_alpha ? logits[f] : acc_t(1);
        alp[e * n_focus + f] =
            apply_alpha ? competition_weight(p, label_smooth, n_focus)
                        : acc_t(1);
        probability[(edge0 + e) * n_focus + f] = p;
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
    const scalar_t* w0 = w0_all + (int64_t)layer * n_focus * m0 * m0;
    const scalar_t* w1 = w1_all + (int64_t)layer * n_focus * m1 * m1;
    const scalar_t* gw = gw_all + (int64_t)layer * n_focus * cf * lg;
    scalar_t* z_l = z_all + (int64_t)layer * n_focus * n_edge * row_w;

    // Scalar block first: the gates need it.
    for (int col = threadIdx.x; col < n_focus * cf; col += blockDim.x) {
      const int f = col / cf;
      const int o = col % cf;
      acc_t acc[TE];
      mixing_column(u_cur, w0, w1, f, o, m0, m1, row_w, frow_p, acc);
#pragma unroll
      for (int e = 0; e < TE; ++e) {
        if (e < n_here) {
          z_l[(int64_t)f * n_edge * row_w + (edge0 + e) * row_w + o] =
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
      const scalar_t* gwf = gw + (int64_t)f * cf * lg;
      acc_t acc[TE];
#pragma unroll
      for (int e = 0; e < TE; ++e) {
        acc[e] = 0;
      }
#pragma unroll 4
      for (int i = 0; i < cf; ++i) {
        const acc_t w = (acc_t)gwf[(int64_t)i * lg + g];
#pragma unroll
        for (int e = 0; e < TE; ++e) {
          acc[e] += u_nxt[e * frow_p + f * row_w + i] * w;
        }
      }
#pragma unroll
      for (int e = 0; e < TE; ++e) {
        sig[e * slg_p + f * lg + g] = sigmoid_a((acc_t)(scalar_t)acc[e]);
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
          z_l[(int64_t)f * n_edge * row_w + (edge0 + e) * row_w + o] =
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
        const scalar_t next =
            (scalar_t)(u_cur[e * frow_p + f * row_w + o] + act);
        u_nxt[e * frow_p + f * row_w + o] = next;
        if (e < n_here) {
          const int64_t row =
              ((int64_t)layer * n_focus + f) * n_edge + edge0 + e;
          u_all[row * row_w + o] = next;
        }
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
    const scalar_t* w0 = w0_all + (int64_t)n_gated * n_focus * m0 * m0;
    const scalar_t* w1 = w1_all + (int64_t)n_gated * n_focus * m1 * m1;
    acc_t z[TE];
    mixing_column(u_cur, w0, w1, f, o, m0, m1, row_w, frow_p, z);
#pragma unroll
    for (int e = 0; e < TE; ++e) {
      if (e >= n_here) {
        continue;
      }
      const int64_t edge = edge0 + e;
      const acc_t u = u_cur[e * frow_p + f * row_w + o];
      const acc_t v = u + z[e];
      const int64_t index = (edge * n_focus + f) * row_w + o;
      if (apply_alpha) {
        unscaled[index] = v;
      }
      x_out[index] = (scalar_t)(v * alp[e * n_focus + f]);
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
                                 scalar_t* u_all,
                                 typename acc_type<scalar_t>::type* probability,
                                 typename acc_type<scalar_t>::type* unscaled,
                                 int64_t n_edge,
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
                                 int64_t n_blocks,
                                 size_t smem_bytes,
                                 cudaStream_t stream) {
  auto run = [&](auto rc, auto tc) -> cudaError_t {
    auto kernel = so2_value_fwd_kernel<scalar_t, L, decltype(rc)::value,
                                       decltype(tc)::value>;
    if (smem_bytes > 48 * 1024) {
      const cudaError_t error = deepmd::configure_kernel_smem(
          reinterpret_cast<const void*>(kernel), smem_bytes);
      if (error != cudaSuccess) {
        return error;
      }
    }
    kernel<<<n_blocks, kThreads, smem_bytes, stream>>>(
        x, wig, kc, cb, w_fc, fc_bias, norm_scale, w0_all, w1_all, gw_all,
        x_out, z_all, u_all, probability, unscaled, n_edge, cf, n_focus,
        n_gated, apply_alpha, has_bias, parity, inv_tau, label_smooth,
        norm_eps);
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
#include "device/nv/dpa4/rows/ranks.def"
#undef DPA4_RANK
    default:
      return cudaErrorInvalidValue;
  }
}

}  // namespace dpa4_sezm_kernels
