// SPDX-License-Identifier: LGPL-3.0-or-later
//
// SO(2) mixing stack for SeZM / DPA4 force-loss training.
//
// The stack applies ``n_gated`` gated layers followed by one identity layer
// to the focus-major activation ``u`` of shape (F, E, ROW) with
// ``ROW = (3 lmax + 1) Cf``:
//
//   z_l   = [ u_l[:, :m0] W0_l | u_l[:, m0:] W1_l ]      (block GEMMs)
//   u_l+1 = u_l + act(z_l)                               (gated activation)
//   out   = (u_n + [ u_n[:, :m0] W0_n | u_n[:, m0:] W1_n ]) * alpha
//
// where act applies SiLU to the scalar rows (l = 0) and gates every row of
// degree l >= 1 by the sigmoid of that degree's slice of the per-degree
// projection q = s G of the scalars. Expressed as graph operations the
// training-time backward of this stack materializes several surfaces per layer;
// this operator keeps the whole traversal inside one call. The forward saves
// only the stacked pre-activations ``z_all`` and the final gated activation
// ``u_final``: the backward walks the residual recursion in reverse and
// recovers intermediate inputs as ``u_l = u_{l+1} - act(z_l)`` only for
// the weight gradients. The first layer reads its original input.
//
// Block GEMMs and the whole-edge weight-gradient contractions run through
// cuBLASLt on strided views of the (F, E, ROW) buffers. The library writes the
// m0 / m1 column blocks with ROW as their leading dimension, avoiding the
// temporary-and-copy fallback used by a non-contiguous ATen output. The
// elementwise bodies run as the CUDA kernels below, one thread per
// (focus, edge, group, channel) site.

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <tuple>
#include <vector>

#include "dpa4/gpu/nv/launch_check.h"
#include "math/gpu/nv/linear/cublaslt_train.h"
#include "sezm_train_ops.cuh"

namespace {

constexpr int kThreads = 256;

using dpa4_sezm_kernels::sigmoid_a;

struct GateSite {
  bool scalar;
  long r0, rn, rp, logit;
};

__device__ __forceinline__ GateSite gate_site(long tid, int lmax, int cf) {
  const long row = tid / cf;
  const int slot = row % (lmax + 1);
  const long fe = row / (lmax + 1);
  const long r0 = (fe * (3 * lmax + 1) + slot) * cf + tid % cf;
  const long width = lmax * cf;
  return {slot == 0, r0, r0 + width, r0 + 2 * width,
          (fe * lmax + slot - 1) * cf + tid % cf};
}

template <typename acc_t>
__device__ __forceinline__ acc_t silu_grad_a(acc_t s, acc_t sig) {
  return sig * (acc_t(1) + s * (acc_t(1) - sig));
}

template <typename acc_t>
__device__ __forceinline__ acc_t silu_grad2_a(acc_t s, acc_t sig) {
  return sig * (acc_t(1) - sig) * (acc_t(2) + s * (acc_t(1) - acc_t(2) * sig));
}

// ---------------------------------------------------------------------------
// Forward gate: u_next = u + act(z). The gate projection arrives as logits;
// the consumer evaluates the sigmoid while the value is resident in a
// register, avoiding a separate gate-sized sigmoid surface. Thread site
// (f, e, slot, c); slot 0 covers the scalar rows, slot 1..L the gate groups
// (three rows each).
// ---------------------------------------------------------------------------
template <typename scalar_t>
__global__ void mixing_gate_fwd_kernel(const scalar_t* __restrict__ u,
                                       const scalar_t* __restrict__ z,
                                       const scalar_t* __restrict__ gate_logit,
                                       scalar_t* __restrict__ u_next,
                                       long total,
                                       int lmax,
                                       int cf) {
  using acc_t = typename acc_type<scalar_t>::type;
  const long tid = blockIdx.x * (long)blockDim.x + threadIdx.x;
  if (tid >= total) {
    return;
  }
  const auto [scalar, r0, rn, rp, q_idx] = gate_site(tid, lmax, cf);
  if (scalar) {
    const acc_t zs = (acc_t)z[r0];
    u_next[r0] = (scalar_t)((acc_t)u[r0] + zs * sigmoid_a(zs));
    return;
  }
  const acc_t sg = sigmoid_a((acc_t)gate_logit[q_idx]);
  u_next[r0] = (scalar_t)((acc_t)u[r0] + (acc_t)z[r0] * sg);
  u_next[rn] = (scalar_t)((acc_t)u[rn] + (acc_t)z[rn] * sg);
  u_next[rp] = (scalar_t)((acc_t)u[rp] + (acc_t)z[rp] * sg);
}

// ---------------------------------------------------------------------------
// Final identity layer: out[e, f, :] = (u + z_id) * alpha[e, f], streaming
// straight into the edge-major output layout.
// ---------------------------------------------------------------------------
template <typename scalar_t>
__global__ void mixing_final_kernel(
    const scalar_t* __restrict__ u,
    const scalar_t* __restrict__ z_id,
    const typename acc_type<scalar_t>::type* __restrict__ alpha,
    scalar_t* __restrict__ out,
    long total,
    long n_edge,
    int n_focus,
    int row_w,
    bool apply_alpha) {
  using acc_t = typename acc_type<scalar_t>::type;
  const long tid = blockIdx.x * (long)blockDim.x + threadIdx.x;
  if (tid >= total) {
    return;
  }
  const int r = tid % row_w;
  const long rest = tid / row_w;
  const long e = rest % n_edge;
  const int f = rest / n_edge;

  const long src = ((long)f * n_edge + e) * row_w + r;
  acc_t v = (acc_t)u[src] + (acc_t)z_id[src];
  if (apply_alpha) {
    v *= (acc_t)alpha[e * n_focus + f];
  }
  out[(e * n_focus + f) * (long)row_w + r] = (scalar_t)v;
}

// ---------------------------------------------------------------------------
// Backward gate: pre-activation gradient, gate-logit gradient and the
// recovered layer input, in one pass. The contraction of the logit gradient
// back onto the scalar rows is the caller's batched matmul. The recovered
// input u_prev = u_next - act(z) carries the forward's accumulated rounding;
// the bottom layer, whose exact input is the operator operand, does not
// consume it (see the host loop).
// ---------------------------------------------------------------------------
template <typename scalar_t, bool preserve_gate_logit>
__global__ void mixing_gate_bwd_kernel(scalar_t* __restrict__ g,
                                       const scalar_t* __restrict__ z,
                                       scalar_t* __restrict__ gate_logit,
                                       const scalar_t* __restrict__ u_next,
                                       const scalar_t* __restrict__ grad_u_up,
                                       const scalar_t* __restrict__ grad_z_up,
                                       scalar_t* __restrict__ gz,
                                       scalar_t* __restrict__ glogit,
                                       scalar_t* __restrict__ u_prev,
                                       long total,
                                       int lmax,
                                       int cf) {
  using acc_t = typename acc_type<scalar_t>::type;
  const long tid = blockIdx.x * (long)blockDim.x + threadIdx.x;
  if (tid >= total) {
    return;
  }
  const auto [scalar, r0, rn, rp, q_idx] = gate_site(tid, lmax, cf);
  if (scalar) {
    const acc_t zs = (acc_t)z[r0];
    acc_t gs = (acc_t)g[r0];
    if (grad_u_up != nullptr) {
      const scalar_t merged = (scalar_t)(gs + (acc_t)grad_u_up[r0]);
      g[r0] = merged;
      gs = (acc_t)merged;
    }
    const acc_t s0 = sigmoid_a(zs);
    scalar_t gzs = (scalar_t)(gs * silu_grad_a(zs, s0));
    if (grad_z_up != nullptr) {
      gzs = (scalar_t)((acc_t)gzs + (acc_t)grad_z_up[r0]);
    }
    gz[r0] = gzs;
    if (u_prev != nullptr) {
      u_prev[r0] = (scalar_t)((acc_t)u_next[r0] - zs * s0);
    }
    return;
  }
  const acc_t sg = sigmoid_a((acc_t)gate_logit[q_idx]);
  acc_t g0 = (acc_t)g[r0], gn = (acc_t)g[rn], gp = (acc_t)g[rp];
  if (grad_u_up != nullptr) {
    const scalar_t merged0 = (scalar_t)(g0 + (acc_t)grad_u_up[r0]);
    const scalar_t mergedn = (scalar_t)(gn + (acc_t)grad_u_up[rn]);
    const scalar_t mergedp = (scalar_t)(gp + (acc_t)grad_u_up[rp]);
    g[r0] = merged0;
    g[rn] = mergedn;
    g[rp] = mergedp;
    g0 = (acc_t)merged0;
    gn = (acc_t)mergedn;
    gp = (acc_t)mergedp;
  }
  const acc_t z0 = (acc_t)z[r0], zn = (acc_t)z[rn], zp = (acc_t)z[rp];
  scalar_t gz0 = (scalar_t)(g0 * sg);
  scalar_t gzn = (scalar_t)(gn * sg);
  scalar_t gzp = (scalar_t)(gp * sg);
  if (grad_z_up != nullptr) {
    gz0 = (scalar_t)((acc_t)gz0 + (acc_t)grad_z_up[r0]);
    gzn = (scalar_t)((acc_t)gzn + (acc_t)grad_z_up[rn]);
    gzp = (scalar_t)((acc_t)gzp + (acc_t)grad_z_up[rp]);
  }
  gz[r0] = gz0;
  gz[rn] = gzn;
  gz[rp] = gzp;
  if (u_prev != nullptr) {
    u_prev[r0] = (scalar_t)((acc_t)u_next[r0] - z0 * sg);
    u_prev[rn] = (scalar_t)((acc_t)u_next[rn] - zn * sg);
    u_prev[rp] = (scalar_t)((acc_t)u_next[rp] - zp * sg);
  }
  const acc_t grad_sig = g0 * z0 + gn * zn + gp * zp;
  // Stored in the working precision: both consumers are batched matmuls whose
  // inputs are in the working precision anyway.
  const scalar_t grad_logit = (scalar_t)(grad_sig * sg * (acc_t(1) - sg));
  if constexpr (preserve_gate_logit) {
    glogit[q_idx] = grad_logit;
  } else {
    gate_logit[q_idx] = grad_logit;
  }
}

// ---------------------------------------------------------------------------
// Second order of one gated layer, pointwise part. The layer's first-order
// backward is linear in the incoming gradient; this kernel evaluates the
// adjoint of that map at the replayed linearization point. The effective
// gate-logit cotangent already carries the scalar route (hq + hz_s G, a
// caller-side matmul), and the trailing contraction dz_s += dq G^T is
// likewise the caller's. The adjoint head update dg = J^T(hz) + h runs in
// place on the head buffer: one thread owns one element.
// ---------------------------------------------------------------------------
template <typename scalar_t>
__global__ void mixing_2nd_gate_kernel(const scalar_t* __restrict__ hz,
                                       scalar_t* __restrict__ hq_eff,
                                       const scalar_t* __restrict__ g,
                                       const scalar_t* __restrict__ z,
                                       const scalar_t* __restrict__ gate_logit,
                                       scalar_t* __restrict__ head,
                                       scalar_t* __restrict__ dz,
                                       scalar_t* __restrict__ dq,
                                       long total,
                                       int lmax,
                                       int cf) {
  using acc_t = typename acc_type<scalar_t>::type;
  const long tid = blockIdx.x * (long)blockDim.x + threadIdx.x;
  if (tid >= total) {
    return;
  }
  const auto [scalar, r0, rn, rp, q_idx] = gate_site(tid, lmax, cf);
  if (scalar) {
    const acc_t zs = (acc_t)z[r0];
    const acc_t gs = (acc_t)g[r0];
    const acc_t hzs = (acc_t)hz[r0];
    const acc_t s0 = sigmoid_a(zs);
    head[r0] = (scalar_t)((acc_t)head[r0] + hzs * silu_grad_a(zs, s0));
    dz[r0] = (scalar_t)(hzs * gs * silu_grad2_a(zs, s0));
    return;
  }
  const acc_t sg = sigmoid_a((acc_t)gate_logit[q_idx]);
  const acc_t d_sig = sg * (acc_t(1) - sg);
  const acc_t dd_sig = d_sig * (acc_t(1) - acc_t(2) * sg);
  const acc_t hq = (acc_t)hq_eff[q_idx];
  const acc_t w = hq * d_sig;

  const acc_t g0 = (acc_t)g[r0], gn = (acc_t)g[rn], gp = (acc_t)g[rp];
  const acc_t z0 = (acc_t)z[r0], zn = (acc_t)z[rn], zp = (acc_t)z[rp];
  const acc_t h0 = (acc_t)hz[r0], hn = (acc_t)hz[rn], hp = (acc_t)hz[rp];

  const acc_t sum_gz = g0 * z0 + gn * zn + gp * zp;
  const acc_t sum_hg = h0 * g0 + hn * gn + hp * gp;
  // The first-order logit gradient is reconstructed from its retained
  // linearization points. Retaining the logits instead of this derivative
  // lets the second order reuse the first traversal's projection without
  // increasing the saved-state footprint.
  hq_eff[q_idx] = (scalar_t)((sum_gz * sg) * (acc_t(1) - sg));
  dq[q_idx] = (scalar_t)(sum_hg * d_sig + hq * sum_gz * dd_sig);

  head[r0] = (scalar_t)((acc_t)head[r0] + h0 * sg + w * z0);
  head[rn] = (scalar_t)((acc_t)head[rn] + hn * sg + w * zn);
  head[rp] = (scalar_t)((acc_t)head[rp] + hp * sg + w * zp);
  dz[r0] = (scalar_t)(w * g0);
  dz[rn] = (scalar_t)(w * gn);
  dz[rp] = (scalar_t)(w * gp);
}

// All lanes participate. Only thread zero reads the block sum.
template <typename acc_t>
__device__ __forceinline__ acc_t competition_sum(acc_t acc) {
  __shared__ acc_t warp_sums[32];
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xffffffff, acc, off);
  }
  if ((threadIdx.x & 31) == 0) {
    warp_sums[threadIdx.x >> 5] = acc;
  }
  __syncthreads();
  if (threadIdx.x < 32) {
    acc = (threadIdx.x < (int)((blockDim.x + 31) >> 5)) ? warp_sums[threadIdx.x]
                                                        : acc_t(0);
    for (int off = 16; off > 0; off >>= 1) {
      acc += __shfl_down_sync(0xffffffff, acc, off);
    }
  }
  return acc;
}

// ---------------------------------------------------------------------------
// Head of the second-order adjoint at the final identity layer, fused: one
// block owns one (edge, focus) row, completes h_gbar = h + h W (the GEMM
// half arrives precomputed), stores the edge-major cotangent of the raw
// output gradient (scaled by the competition weight when it was applied),
// emits the head curvature on the stored output, and reduces the competition-
// weight cotangent sum_r h_gbar * grad_out in the same pass.
// ---------------------------------------------------------------------------
template <typename scalar_t>
__global__ void mixing_2nd_final_kernel(
    const scalar_t* __restrict__ h,
    scalar_t* __restrict__ final_buf,
    const scalar_t* __restrict__ grad_out,
    const scalar_t* __restrict__ x_local,
    const typename acc_type<scalar_t>::type* __restrict__ alpha,
    const scalar_t* __restrict__ gg_scale,
    scalar_t* __restrict__ grad_grad_out,
    scalar_t* __restrict__ grad_x_local_out,
    typename acc_type<scalar_t>::type* __restrict__ grad_alpha_in,
    long n_edge,
    int n_focus,
    int row_w,
    bool apply_alpha) {
  using acc_t = typename acc_type<scalar_t>::type;
  const long row = blockIdx.x;
  if (row >= n_edge * (long)n_focus) {
    return;
  }
  const long e = row / n_focus;
  const int f = row % n_focus;
  const long fm = ((long)f * n_edge + e) * row_w;
  const long em = row * (long)row_w;
  const acc_t a = apply_alpha ? (acc_t)alpha[row] : acc_t(1);
  acc_t acc = acc_t(0);
  for (int r = threadIdx.x; r < row_w; r += blockDim.x) {
    const acc_t hb = (acc_t)h[fm + r] + (acc_t)final_buf[fm + r];
    const acc_t go = (acc_t)grad_out[em + r];
    acc += hb * go;
    // The h_gbar_w surface dies after this load. Its storage becomes the
    // focus-major grad_final consumed by the following weight contractions.
    final_buf[fm + r] = (scalar_t)(go * a);
    // The competition head's curvature on the upstream gradient is a row
    // scale of x_local. The consumer evaluates it here so the wide initializer
    // surface never exists.
    const acc_t scale = gg_scale != nullptr ? (acc_t)gg_scale[row] : acc_t(0);
    const acc_t init = (acc_t)(scalar_t)(scale * (acc_t)x_local[em + r]);
    grad_grad_out[em + r] = (scalar_t)(hb * a + init);
    if (grad_x_local_out != nullptr) {
      grad_x_local_out[em + r] = (scalar_t)(scale * go);
    }
  }
  if (!apply_alpha) {
    return;
  }
  acc = competition_sum(acc);
  if (threadIdx.x == 0) {
    grad_alpha_in[row] = acc;
  }
}

// ---------------------------------------------------------------------------
// Entry-side gradient of the final store: g_edge = grad_out * alpha in the
// focus-major layout. One block owns one (edge, focus) row and simultaneously
// reduces grad_alpha = sum_r grad_out * x_local / alpha for nonzero alpha.
// The contraction uses the stored scaled output. Positive label smoothing
// supplies a lower bound of label_smoothing / n_focus.
// ---------------------------------------------------------------------------
template <typename scalar_t>
__global__ void mixing_entry_bwd_kernel(
    const scalar_t* __restrict__ grad_out,
    const scalar_t* __restrict__ x_local,
    const typename acc_type<scalar_t>::type* __restrict__ alpha,
    scalar_t* __restrict__ g_focus,
    typename acc_type<scalar_t>::type* __restrict__ grad_alpha,
    long n_edge,
    int n_focus,
    int row_w,
    bool apply_alpha) {
  using acc_t = typename acc_type<scalar_t>::type;
  const long row = blockIdx.x;
  if (row >= n_edge * (long)n_focus) {
    return;
  }
  const long e = row / n_focus;
  const int f = row % n_focus;
  const long em = row * (long)row_w;
  const long fm = ((long)f * n_edge + e) * row_w;
  const acc_t a = apply_alpha ? (acc_t)alpha[row] : acc_t(1);
  acc_t acc = acc_t(0);
  for (int r = threadIdx.x; r < row_w; r += blockDim.x) {
    const acc_t go = (acc_t)grad_out[em + r];
    g_focus[fm + r] = (scalar_t)(go * a);
    if (apply_alpha) {
      acc += go * (acc_t)x_local[em + r];
    }
  }
  if (!apply_alpha) {
    return;
  }
  acc = competition_sum(acc);
  if (threadIdx.x == 0) {
    grad_alpha[row] = acc / a;
  }
}

using deepmd::training::kLtWorkspaceBytes;

void lt_contract(const at::Tensor& a,
                 const at::Tensor& b,
                 const at::Tensor& c,
                 at::Tensor& d,
                 const at::Tensor& workspace,
                 cudaStream_t stream,
                 bool transpose_a,
                 bool accumulate) {
  using namespace deepmd::training::lt;
  const bool transpose_b = b.stride(2) != 1;
  const auto dtype =
      a.scalar_type() == at::kBFloat16 ? CUDA_R_16BF : CUDA_R_32F;
  const Product product{d.size(1),
                        d.size(2),
                        b.size(1),
                        d.size(0),
                        {a.stride(1), a.stride(0)},
                        {b.stride(transpose_b ? 2 : 1), b.stride(0)},
                        {c.stride(1), c.stride(0)},
                        {d.stride(1), d.stride(0)},
                        dtype,
                        dtype,
                        CUBLAS_COMPUTE_32F,
                        transpose_a,
                        transpose_b,
                        accumulate};
  multiply(deepmd::training::current_lt_handle(), a.get_device(), stream,
           workspace.data_ptr(), product, a.const_data_ptr(),
           b.const_data_ptr(), c.const_data_ptr(), d.data_ptr(),
           [&](auto trial) {
             auto temp = at::empty_strided(d.sizes(), d.strides(), d.options());
             trial(temp.data_ptr(), kLtWorkspaceBytes);
           });
}

// D = A B, or D = C + A B when C is defined. The logical matrices are
// row-major batches. A, C and D may be column blocks of a wider ROW buffer;
// their physical leading dimensions and batch strides are represented
// directly in the cuBLASLt layouts. B may be either row-major or its
// zero-copy transpose view.
void lt_block_bmm(const at::Tensor& A,
                  const at::Tensor& B,
                  const at::Tensor& C,
                  at::Tensor& D,
                  const at::Tensor& workspace,
                  cudaStream_t stream) {
  // Reflection-preserving order blocks share one weight between two
  // independent component stripes. Views retain the producer's row stride.
  if (A.size(2) == 2 * B.size(1)) {
    TORCH_INTERNAL_ASSERT(D.size(2) == 2 * B.size(2));
    for (int sign = 0; sign < 2; ++sign) {
      auto input = A.slice(2, sign * B.size(1), (sign + 1) * B.size(1));
      auto output = D.slice(2, sign * B.size(2), (sign + 1) * B.size(2));
      auto residual = C.defined()
                          ? C.slice(2, sign * B.size(2), (sign + 1) * B.size(2))
                          : at::Tensor();
      lt_block_bmm(input, B, residual, output, workspace, stream);
    }
    return;
  }
  const bool add = C.defined();
  if (A.scalar_type() == at::kDouble) {
    if (add) {
      at::baddbmm_out(D, C, A, B);
    } else {
      at::bmm_out(D, A, B);
    }
    return;
  }

  TORCH_INTERNAL_ASSERT(A.dim() == 3 && B.dim() == 3 && D.dim() == 3);
  TORCH_INTERNAL_ASSERT(A.stride(2) == 1 && D.stride(2) == 1);
  TORCH_INTERNAL_ASSERT(!add || C.stride(2) == 1);
  TORCH_INTERNAL_ASSERT(B.stride(2) == 1 || B.stride(1) == 1);
  lt_contract(A, B, add ? C : D, D, workspace, stream, false, add);
}

// The cuBLASLt path amortizes at the wide per-focus layouts. Narrow gate
// projections remain launch-bound and retain ATen's lower host overhead.
constexpr long kWideGateFocusDim = 96;

void gate_project(const at::Tensor& A,
                  const at::Tensor& B,
                  at::Tensor& D,
                  const at::Tensor& workspace,
                  cudaStream_t stream) {
  if (A.size(2) >= kWideGateFocusDim) {
    lt_block_bmm(A, B, at::Tensor(), D, workspace, stream);
  } else {
    at::bmm_out(D, A, B);
  }
}

void gate_accumulate(const at::Tensor& A,
                     const at::Tensor& B,
                     at::Tensor& D,
                     const at::Tensor& workspace,
                     cudaStream_t stream) {
  if (D.size(2) >= kWideGateFocusDim) {
    lt_block_bmm(A, B, D, D, workspace, stream);
  } else {
    D.baddbmm_(A, B);
  }
}

// C = A^T B with A viewed as (batch, K, m) and B as (batch, K, n), both with
// unit stride along the last axis; C is contiguous (batch, m, n). Strides and
// leading dimensions are taken from the tensors, so strided column blocks of
// a wider buffer are legal operands without repacking.
void lt_weight_grad(const at::Tensor& A,
                    const at::Tensor& B,
                    at::Tensor& C,
                    const at::Tensor& workspace,
                    cudaStream_t stream,
                    bool accumulate = false) {
  // Both order signs differentiate the same weight; their contractions add.
  if (A.size(2) == 2 * C.size(1)) {
    TORCH_INTERNAL_ASSERT(B.size(2) == 2 * C.size(2));
    lt_weight_grad(A.slice(2, 0, C.size(1)), B.slice(2, 0, C.size(2)), C,
                   workspace, stream, accumulate);
    lt_weight_grad(A.slice(2, C.size(1), A.size(2)),
                   B.slice(2, C.size(2), B.size(2)), C, workspace, stream,
                   true);
    return;
  }
  // The Lt path is a split-K accelerated fp32-compute contraction; the
  // double form (validation runs) keeps the exact dtype through ATen.
  if (A.scalar_type() == at::kDouble) {
    auto product = at::bmm(A.transpose(1, 2), B);
    if (accumulate) {
      C.add_(product);
    } else {
      C.copy_(product);
    }
    return;
  }

  lt_contract(A, B, C, C, workspace, stream, true, accumulate);
}

}  // namespace

// ---------------------------------------------------------------------------
// Host entries, composed by the fused SO(2) value-path operator.
// ---------------------------------------------------------------------------
namespace dpa4_sezm {

at::ScalarType alpha_dtype(at::ScalarType working) {
  return working == at::kDouble ? at::kDouble : at::kFloat;
}

// Forward: (out, z_all, u_final).
std::tuple<at::Tensor, at::Tensor, at::Tensor> mixing_fwd(
    at::Tensor u0,
    const at::Tensor& alpha,
    const at::Tensor& w0_all,
    const at::Tensor& w1_all,
    const at::Tensor& gw_all,
    int64_t lmax,
    int64_t focus_dim,
    bool apply_alpha) {
  const c10::cuda::CUDAGuard guard(u0.device());
  const long n_focus = u0.size(0);
  const long n_edge = u0.size(1);
  const long row_w = u0.size(2);
  const long n_gated = gw_all.size(0);
  const long m0 = (lmax + 1) * focus_dim;
  const long lg = lmax * focus_dim;

  auto z_all = at::empty({n_gated, n_focus, n_edge, row_w}, u0.options());
  auto x_local = at::empty({n_edge, n_focus, row_w}, u0.options());
  if (n_edge == 0) {
    return {x_local, z_all, u0};
  }
  auto gate_logit = at::empty({n_focus, n_edge, lg}, u0.options());
  auto activation_scratch = at::empty_like(u0);
  auto stream = at::cuda::getCurrentCUDAStream();
  auto lt_workspace = at::empty(
      {u0.scalar_type() == at::kDouble ? 0L : (long)kLtWorkspaceBytes},
      u0.options().dtype(at::kByte));
  const long gate_total = n_focus * n_edge * (lmax + 1) * focus_dim;
  const long gate_blocks = (gate_total + kThreads - 1) / kThreads;

  at::Tensor u = u0;
  for (long layer = 0; layer < n_gated; ++layer) {
    at::Tensor u_next = (layer % 2 == 0) ? activation_scratch : u0;
    auto z = z_all[layer];
    // Block GEMMs write straight into the saved pre-activation slices.
    auto z0 = z.slice(2, 0, m0);
    auto z1 = z.slice(2, m0, row_w);
    auto u0_block = u.slice(2, 0, m0);
    auto u1_block = u.slice(2, m0, row_w);
    lt_block_bmm(u0_block, w0_all[layer], at::Tensor(), z0, lt_workspace,
                 stream);
    lt_block_bmm(u1_block, w1_all[layer], at::Tensor(), z1, lt_workspace,
                 stream);
    // The gate kernel consumes the projection logits and evaluates sigmoid in
    // registers, so the projection writes its final temporary directly.
    gate_project(z.slice(2, 0, focus_dim), gw_all[layer], gate_logit,
                 lt_workspace, stream);
    DPA4_SEZM_DISPATCH_TYPES(u0.scalar_type(), "mixing_gate_fwd", [&] {
      mixing_gate_fwd_kernel<scalar_t><<<gate_blocks, kThreads, 0, stream>>>(
          u.data_ptr<scalar_t>(), z.data_ptr<scalar_t>(),
          gate_logit.data_ptr<scalar_t>(), u_next.data_ptr<scalar_t>(),
          gate_total, (int)lmax, (int)focus_dim);
    });
    dpa4::check_launch("sezm_mixing_fwd gate");
    u = u_next;
  }
  const at::Tensor u_final = u;

  // Final identity layer; its pre-activation is transient.
  // The inactive ping-pong buffer is the final identity-layer scratch.
  auto z_id = (n_gated % 2 == 0) ? activation_scratch : u0;
  {
    auto zi0 = z_id.slice(2, 0, m0);
    auto zi1 = z_id.slice(2, m0, row_w);
    auto uf0 = u_final.slice(2, 0, m0);
    auto uf1 = u_final.slice(2, m0, row_w);
    lt_block_bmm(uf0, w0_all[n_gated], at::Tensor(), zi0, lt_workspace, stream);
    lt_block_bmm(uf1, w1_all[n_gated], at::Tensor(), zi1, lt_workspace, stream);
  }
  const long fin_total = n_focus * n_edge * row_w;
  const long fin_blocks = (fin_total + kThreads - 1) / kThreads;
  DPA4_SEZM_DISPATCH_TYPES(u0.scalar_type(), "mixing_final", [&] {
    using acc_t = typename acc_type<scalar_t>::type;
    mixing_final_kernel<scalar_t><<<fin_blocks, kThreads, 0, stream>>>(
        u_final.data_ptr<scalar_t>(), z_id.data_ptr<scalar_t>(),
        alpha.data_ptr<acc_t>(), x_local.data_ptr<scalar_t>(), fin_total,
        n_edge, (int)n_focus, (int)row_w, apply_alpha);
  });
  dpa4::check_launch("sezm_mixing_fwd final");
  return {x_local, z_all, u_final};
}

// ---------------------------------------------------------------------------
// Upstream gradients of the saved forward surfaces enter the gated layers.
// Only parameter gradients require recovery of intermediate layer inputs.
// ---------------------------------------------------------------------------
MixingGradients mixing_bwd(const at::Tensor& grad_out_in,
                           const at::Tensor& x_local_in,
                           const at::Tensor& z_all_in,
                           const at::Tensor& u_final_in,
                           const at::Tensor& alpha_in,
                           const MixingWeights& weights,
                           const at::Tensor& u0,
                           const c10::optional<at::Tensor>& grad_z_up_in,
                           const c10::optional<at::Tensor>& grad_u_up_in,
                           int64_t lmax,
                           int64_t focus_dim,
                           bool apply_alpha,
                           bool with_weights,
                           bool keep_state) {
  // The elementwise kernels address flat contiguous rows; caller-side views
  // (a compiled graph may forward them) are materialized here.
  const at::Tensor grad_out = grad_out_in.contiguous();
  const at::Tensor x_local = x_local_in.contiguous();
  const at::Tensor z_all = z_all_in.contiguous();
  const at::Tensor u_final = u_final_in.contiguous();
  const at::Tensor alpha = alpha_in.contiguous();
  const auto& gw_all = weights.gw;
  const c10::optional<at::Tensor> grad_z_up =
      grad_z_up_in.has_value()
          ? c10::optional<at::Tensor>(grad_z_up_in->contiguous())
          : c10::nullopt;
  const c10::optional<at::Tensor> grad_u_up =
      grad_u_up_in.has_value()
          ? c10::optional<at::Tensor>(grad_u_up_in->contiguous())
          : c10::nullopt;
  const c10::cuda::CUDAGuard guard(u_final.device());
  const long n_focus = u_final.size(0);
  const long n_edge = u_final.size(1);
  const long row_w = u_final.size(2);
  const long n_gated = gw_all.size(0);
  const long m0 = (lmax + 1) * focus_dim;
  const long lg = lmax * focus_dim;

  auto grad_w0 = with_weights
                     ? at::empty(weights.w0.sizes(), weights.w0.options())
                     : at::empty({0}, weights.w0t.options());
  auto grad_w1 = with_weights
                     ? at::empty(weights.w1.sizes(), weights.w1.options())
                     : at::empty({0}, weights.w1t.options());
  auto grad_gw =
      with_weights ? at::empty_like(gw_all) : at::empty({0}, gw_all.options());
  // The stacked surfaces exist only for a following second order; the
  // recovered inputs are consumed in place, so the input surface stays a
  // rolling pair of buffers.
  const long n_keep = keep_state ? n_gated : 0;
  auto upstream_all =
      at::empty({n_keep, n_focus, n_edge, row_w}, u_final.options());
  auto grad_z_all =
      at::empty({keep_state ? n_gated : std::min<long>(n_gated, 1), n_focus,
                 n_edge, row_w},
                u_final.options());
  auto kept_gate_logit_all =
      at::empty({n_keep, n_focus, n_edge, lg}, u_final.options());
  // The competition-weight gradient feeds the head's closed form, whose
  // gate-slice term enters the input gradient; the entry traversal computes
  // it whenever the competition is active, independent of the weight
  // contractions.
  auto grad_alpha = at::empty(
      {apply_alpha ? n_edge : 0, n_focus},
      u_final.options().dtype(dpa4_sezm::alpha_dtype(u_final.scalar_type())));
  if (n_edge == 0) {
    if (with_weights) {
      grad_w0.zero_();
      grad_w1.zero_();
      grad_gw.zero_();
    }
    return {{at::empty_like(u_final), upstream_all, grad_z_all,
             kept_gate_logit_all},
            grad_alpha,
            grad_w0,
            grad_w1,
            grad_gw};
  }

  auto stream = at::cuda::getCurrentCUDAStream();
  auto lt_workspace = at::empty(
      {u_final.scalar_type() == at::kDouble ? 0L : (long)kLtWorkspaceBytes},
      u_final.options().dtype(at::kByte));
  auto gate_logit_scratch = at::empty(
      {keep_state ? 0L : std::min<long>(n_gated, 1), n_focus, n_edge, lg},
      u_final.options());
  auto grad_logit_scratch = at::empty(
      {keep_state ? std::min<long>(n_gated, 1) : 0L, n_focus, n_edge, lg},
      u_final.options());

  // === Entry: undo the competition scale and the edge-major store ===
  const bool direct = n_focus == 1 && !apply_alpha;
  at::Tensor g_focus;
  if (direct) {
    g_focus = grad_out.view({n_focus, n_edge, row_w});
  } else {
    g_focus = at::empty({n_focus, n_edge, row_w}, u_final.options());
    DPA4_SEZM_DISPATCH_TYPES(u_final.scalar_type(), "mixing_entry_bwd", [&] {
      using acc_t = typename acc_type<scalar_t>::type;
      mixing_entry_bwd_kernel<scalar_t>
          <<<n_edge * n_focus, kThreads, 0, stream>>>(
              grad_out.data_ptr<scalar_t>(), x_local.data_ptr<scalar_t>(),
              alpha.data_ptr<acc_t>(), g_focus.data_ptr<scalar_t>(),
              grad_alpha.data_ptr<acc_t>(), n_edge, (int)n_focus, (int)row_w,
              apply_alpha);
    });
    dpa4::check_launch("sezm_mixing_bwd entry");
  }

  // === Final identity layer: dgrad and its weight gradient ===
  // The layer heads write straight into their retention slots: the
  // out-of-place residual contraction produces the snapshot the second
  // order linearizes around, so no separate copy exists.
  at::Tensor g0 = g_focus.slice(2, 0, m0);
  at::Tensor g1 = g_focus.slice(2, m0, row_w);
  auto head_buf = at::empty({n_focus, n_edge, row_w}, u_final.options());
  at::Tensor g_cur =
      (keep_state && n_gated > 0) ? upstream_all[n_gated - 1] : head_buf;
  {
    auto gc0 = g_cur.slice(2, 0, m0);
    auto gc1 = g_cur.slice(2, m0, row_w);
    lt_block_bmm(g0, weights.w0t[n_gated], g0, gc0, lt_workspace, stream);
    lt_block_bmm(g1, weights.w1t[n_gated], g1, gc1, lt_workspace, stream);
  }
  // A gated layer consumes and retains the upstream cotangent in its pointwise
  // pass. The identity-only form has no such consumer.
  if (grad_u_up.has_value() && n_gated == 0) {
    g_cur.add_(grad_u_up.value());
  }
  if (with_weights) {
    auto gw0_last = grad_w0[n_gated];
    auto gw1_last = grad_w1[n_gated];
    lt_weight_grad(u_final.slice(2, 0, m0), g0, gw0_last, lt_workspace, stream);
    lt_weight_grad(u_final.slice(2, m0, row_w), g1, gw1_last, lt_workspace,
                   stream);
  }

  // === Gated layers in reverse ===
  // Two buffers alternate: the buffer written two layers ago is no longer
  // referenced once its layer's contractions are done, so the recovery
  // ping-pongs between them.
  at::Tensor u_ping, u_pong;
  const long n_recovered = with_weights && n_gated > 0 ? n_gated - 1 : 0;
  if (n_recovered > 0) {
    // Only a private focus-major conversion can serve as recovery
    // storage. The unscaled single-focus view belongs to the caller.
    u_ping = direct ? at::empty_like(g_focus) : g_focus;
  }
  if (n_recovered > 1) {
    u_pong = at::empty({n_focus, n_edge, row_w}, u_final.options());
  }
  const long gate_total = n_focus * n_edge * (lmax + 1) * focus_dim;
  const long gate_blocks = (gate_total + kThreads - 1) / kThreads;
  at::Tensor u_next = n_recovered > 0 ? u_final : at::Tensor();
  for (long layer = n_gated - 1; layer >= 0; --layer) {
    auto z = z_all[layer];
    auto gate_logit =
        keep_state ? kept_gate_logit_all[layer] : gate_logit_scratch[0];
    gate_project(z.slice(2, 0, focus_dim), gw_all[layer], gate_logit,
                 lt_workspace, stream);
    auto gz = grad_z_all[keep_state ? layer : 0];
    auto glogit = keep_state ? grad_logit_scratch[0] : gate_logit;
    // The bottom layer consumes the original rotation directly.
    const bool recover = with_weights && layer > 0;
    at::Tensor u_prev;
    if (recover) {
      u_prev = (n_gated - 1 - layer) % 2 == 0 ? u_ping : u_pong;
    }
    DPA4_SEZM_DISPATCH_TYPES(u_final.scalar_type(), "mixing_gate_bwd", [&] {
      const scalar_t* grad_u_up_ptr =
          grad_u_up.has_value() && layer == n_gated - 1
              ? grad_u_up.value().data_ptr<scalar_t>()
              : nullptr;
      const scalar_t* grad_z_up_ptr =
          grad_z_up.has_value() ? grad_z_up.value()[layer].data_ptr<scalar_t>()
                                : nullptr;
      const scalar_t* u_next_ptr =
          recover ? u_next.data_ptr<scalar_t>() : nullptr;
      scalar_t* u_prev_ptr = recover ? u_prev.data_ptr<scalar_t>() : nullptr;
      if (keep_state) {
        mixing_gate_bwd_kernel<scalar_t, true>
            <<<gate_blocks, kThreads, 0, stream>>>(
                g_cur.data_ptr<scalar_t>(), z.data_ptr<scalar_t>(),
                gate_logit.data_ptr<scalar_t>(), u_next_ptr, grad_u_up_ptr,
                grad_z_up_ptr, gz.data_ptr<scalar_t>(),
                glogit.data_ptr<scalar_t>(), u_prev_ptr, gate_total, (int)lmax,
                (int)focus_dim);
      } else {
        mixing_gate_bwd_kernel<scalar_t, false>
            <<<gate_blocks, kThreads, 0, stream>>>(
                g_cur.data_ptr<scalar_t>(), z.data_ptr<scalar_t>(),
                gate_logit.data_ptr<scalar_t>(), u_next_ptr, grad_u_up_ptr,
                grad_z_up_ptr, gz.data_ptr<scalar_t>(), nullptr, u_prev_ptr,
                gate_total, (int)lmax, (int)focus_dim);
      }
    });
    dpa4::check_launch("sezm_mixing_bwd gate");
    // Fold the gate-logit contraction back onto the scalar rows.
    {
      auto gz_s = gz.slice(2, 0, focus_dim);
      gate_accumulate(glogit, weights.gwt[layer], gz_s, lt_workspace, stream);
    }
    if (with_weights) {
      // Weight gradients contract the layer input against gz.
      const auto& u_in = layer == 0 ? u0 : u_prev;
      auto gw0_l = grad_w0[layer];
      auto gw1_l = grad_w1[layer];
      auto ggw_l = grad_gw[layer];
      lt_weight_grad(u_in.slice(2, 0, m0), gz.slice(2, 0, m0), gw0_l,
                     lt_workspace, stream);
      lt_weight_grad(u_in.slice(2, m0, row_w), gz.slice(2, m0, row_w), gw1_l,
                     lt_workspace, stream);
      lt_weight_grad(z.slice(2, 0, focus_dim), glogit, ggw_l, lt_workspace,
                     stream);
    }
    // Residual recursion: g_{l-1} = g_l + gz W^T, written out of place into
    // the next head's retention slot (or the rolling buffer), which is what
    // makes the per-layer snapshot free.
    {
      at::Tensor g_next =
          (keep_state && layer > 0) ? upstream_all[layer - 1] : head_buf;
      auto gn0 = g_next.slice(2, 0, m0);
      auto gn1 = g_next.slice(2, m0, row_w);
      auto gc0 = g_cur.slice(2, 0, m0);
      auto gc1 = g_cur.slice(2, m0, row_w);
      auto gz0 = gz.slice(2, 0, m0);
      auto gz1 = gz.slice(2, m0, row_w);
      lt_block_bmm(gz0, weights.w0t[layer], gc0, gn0, lt_workspace, stream);
      lt_block_bmm(gz1, weights.w1t[layer], gc1, gn1, lt_workspace, stream);
      g_cur = g_next;
    }
    if (recover) {
      u_next = u_prev;
    }
  }
  return {{g_cur, upstream_all, grad_z_all, kept_gate_logit_all},
          grad_alpha,
          grad_w0,
          grad_w1,
          grad_gw};
}

// The force loss supplies no cotangents for the weight gradients. Starting
// from the rotation cotangent, the adjoint walks the layers in forward order.
MixingCurvature mixing_bwd2(const at::Tensor& grad_out_in,
                            const at::Tensor& x_local_in,
                            const at::Tensor& z_all_in,
                            const at::Tensor& alpha_in,
                            const MixingWeights& weights,
                            const MixingState& state,
                            at::Tensor h,
                            const c10::optional<at::Tensor>& ggout_scale,
                            int64_t lmax,
                            int64_t focus_dim,
                            bool apply_alpha) {
  const auto grad_out = grad_out_in.contiguous();
  const auto z_all = z_all_in.contiguous();
  const auto x_local = x_local_in.contiguous();
  const auto alpha = alpha_in.contiguous();
  const auto& gw_all = weights.gw;
  const c10::cuda::CUDAGuard guard(h.device());
  const long n_focus = h.size(0);
  const long n_edge = h.size(1);
  const long row_w = h.size(2);
  const long n_gated = gw_all.size(0);
  const long m0 = (lmax + 1) * focus_dim;
  if (n_edge == 0) {
    auto grad_alpha = at::empty(
        {0, n_focus}, grad_out.options().dtype(alpha_dtype(h.scalar_type())));
    return {
        at::empty_like(grad_out),
        at::empty_like(z_all),
        grad_alpha,
        at::zeros_like(weights.w0),
        at::zeros_like(weights.w1),
        at::zeros_like(gw_all),
        ggout_scale ? at::empty_like(grad_out) : at::empty({0}, h.options())};
  }
  auto stream = at::cuda::getCurrentCUDAStream();
  auto grad_z_out = at::empty_like(z_all);
  auto grad_gw_out = at::empty_like(gw_all);
  // Weight curvatures are emitted in the forward parameter layout. The
  // backward consumes transposed weights, so swapping the two contraction
  // operands evaluates (A^T B)^T directly and avoids a full output transpose.
  auto grad_w0_out = at::empty(weights.w0.sizes(), weights.w0.options());
  auto grad_w1_out = at::empty(weights.w1.sizes(), weights.w1.options());
  auto hgz = at::empty({n_focus, n_edge, row_w}, h.options());
  auto dq = at::empty({n_focus, n_edge, lmax * focus_dim}, h.options());
  auto lt_workspace =
      at::empty({h.scalar_type() == at::kDouble ? 0L : (long)kLtWorkspaceBytes},
                h.options().dtype(at::kByte));
  const long gate_total = n_focus * n_edge * (lmax + 1) * focus_dim;
  const long gate_blocks = (gate_total + kThreads - 1) / kThreads;

  // === Adjoint traversal, first gated layer to last ===
  for (long layer = 0; layer < n_gated; ++layer) {
    auto z = z_all[layer];
    auto gz = state.grad_z[layer];
    auto gate_logit = state.gate_logit[layer];

    // Cotangent of the pre-activation gradient: the residual contraction.
    {
      auto hgz0 = hgz.slice(2, 0, m0);
      auto hgz1 = hgz.slice(2, m0, row_w);
      auto h0 = h.slice(2, 0, m0);
      auto h1 = h.slice(2, m0, row_w);
      auto w0 = weights.w0[layer];
      auto w1 = weights.w1[layer];
      lt_block_bmm(h0, w0, at::Tensor(), hgz0, lt_workspace, stream);
      lt_block_bmm(h1, w1, at::Tensor(), hgz1, lt_workspace, stream);
    }
    // Effective gate-logit cotangent: the scalar route of the first order's
    // external fold.
    auto hq_eff = at::empty({n_focus, n_edge, lmax * focus_dim}, h.options());
    gate_project(hgz.slice(2, 0, focus_dim), gw_all[layer], hq_eff,
                 lt_workspace, stream);

    // The residual contraction's weight route, against the pre-update head.
    {
      auto gw0_l = grad_w0_out[layer];
      auto gw1_l = grad_w1_out[layer];
      lt_weight_grad(h.slice(2, 0, m0), gz.slice(2, 0, m0), gw0_l, lt_workspace,
                     stream);
      lt_weight_grad(h.slice(2, m0, row_w), gz.slice(2, m0, row_w), gw1_l,
                     lt_workspace, stream);
    }

    // Pointwise second order; the head update runs in place.
    DPA4_SEZM_DISPATCH_TYPES(h.scalar_type(), "mixing_2nd_gate", [&] {
      mixing_2nd_gate_kernel<scalar_t><<<gate_blocks, kThreads, 0, stream>>>(
          hgz.data_ptr<scalar_t>(), hq_eff.data_ptr<scalar_t>(),
          state.upstream[layer].data_ptr<scalar_t>(), z.data_ptr<scalar_t>(),
          gate_logit.data_ptr<scalar_t>(), h.data_ptr<scalar_t>(),
          grad_z_out[layer].data_ptr<scalar_t>(), dq.data_ptr<scalar_t>(),
          gate_total, (int)lmax, (int)focus_dim);
    });
    dpa4::check_launch("sezm_mixing_bwd2 gate");

    // Trailing contractions of the pointwise second order.
    {
      auto dz_s = grad_z_out[layer].slice(2, 0, focus_dim);
      gate_accumulate(dq, weights.gwt[layer], dz_s, lt_workspace, stream);
      auto ggw_l = grad_gw_out[layer];
      lt_weight_grad(z.slice(2, 0, focus_dim), dq, ggw_l, lt_workspace, stream);
      // ``hq_eff`` is private and dead after the pointwise kernel, which
      // overwrites it with the reconstructed first-order logit gradient.
      lt_weight_grad(hgz.slice(2, 0, focus_dim), hq_eff, ggw_l, lt_workspace,
                     stream, /*accumulate=*/true);
    }
  }

  // === Final identity layer and the competition scale ===
  // The GEMM half of h_gbar = h + h W; the residual add, the edge-major
  // store and the competition-weight reduction fuse into one kernel below.
  // The gated-layer contraction scratch is dead after the traversal and has
  // the exact layout required by the final identity layer.
  auto final_buf = hgz;
  {
    auto hb0 = final_buf.slice(2, 0, m0);
    auto hb1 = final_buf.slice(2, m0, row_w);
    auto h0 = h.slice(2, 0, m0);
    auto h1 = h.slice(2, m0, row_w);
    auto w0 = weights.w0[n_gated];
    auto w1 = weights.w1[n_gated];
    lt_block_bmm(h0, w0, at::Tensor(), hb0, lt_workspace, stream);
    lt_block_bmm(h1, w1, at::Tensor(), hb1, lt_workspace, stream);
  }
  // The final kernel below consumes h_gbar_w from final_buf and leaves
  // grad_final = grad_out * alpha in the same focus-major storage.
  auto grad_grad_out = at::empty({n_edge, n_focus, row_w}, grad_out.options());
  auto grad_x_local_out = ggout_scale.has_value()
                              ? at::empty_like(grad_out)
                              : at::empty({0}, grad_out.options());
  auto grad_alpha_in = at::empty(
      {apply_alpha ? n_edge : 0, n_focus},
      grad_out.options().dtype(dpa4_sezm::alpha_dtype(grad_out.scalar_type())));
  {
    const at::Tensor gg_scale =
        ggout_scale.has_value() ? ggout_scale->contiguous() : at::Tensor();
    DPA4_SEZM_DISPATCH_TYPES(h.scalar_type(), "mixing_2nd_final", [&] {
      using acc_t = typename acc_type<scalar_t>::type;
      mixing_2nd_final_kernel<scalar_t>
          <<<n_edge * n_focus, kThreads, 0, stream>>>(
              h.data_ptr<scalar_t>(), final_buf.data_ptr<scalar_t>(),
              grad_out.data_ptr<scalar_t>(), x_local.data_ptr<scalar_t>(),
              alpha.data_ptr<acc_t>(),
              gg_scale.defined() ? gg_scale.data_ptr<scalar_t>() : nullptr,
              grad_grad_out.data_ptr<scalar_t>(),
              grad_x_local_out.numel() > 0
                  ? grad_x_local_out.data_ptr<scalar_t>()
                  : nullptr,
              grad_alpha_in.data_ptr<acc_t>(), n_edge, (int)n_focus, (int)row_w,
              apply_alpha);
    });
    dpa4::check_launch("sezm_mixing_bwd2 final");
  }
  {
    auto gw0_n = grad_w0_out[n_gated];
    auto gw1_n = grad_w1_out[n_gated];
    lt_weight_grad(h.slice(2, 0, m0), final_buf.slice(2, 0, m0), gw0_n,
                   lt_workspace, stream);
    lt_weight_grad(h.slice(2, m0, row_w), final_buf.slice(2, m0, row_w), gw1_n,
                   lt_workspace, stream);
  }

  return {grad_grad_out, grad_z_out,  grad_alpha_in,   grad_w0_out,
          grad_w1_out,   grad_gw_out, grad_x_local_out};
}

}  // namespace dpa4_sezm
