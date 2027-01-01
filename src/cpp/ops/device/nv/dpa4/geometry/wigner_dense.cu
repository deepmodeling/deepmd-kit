// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Fused dense Wigner-D build for SeZM / DPA4 inference.
//
// Every element of the packed block-diagonal Wigner matrix is a homogeneous
// polynomial of degree ``2 l`` in the unit quaternion (the ``l = 0`` block is
// the constant one, the ``l = 1`` block is the quadratic rotation matrix).
// The Python side packs the reference monomial coefficients by element.
//
//   D[e, row[j], col[j]] = sum_{k in elem_ptr[j]..elem_ptr[j+1]}
//                            coeff[k] * prod_i q[e, i] ^ exp(mono[k], i)
//
// A block evaluates sparse table entries against a shared power table
// and stages the matrix for coalesced writes of D and its transpose.
// Groups of te_cap lanes evaluate the same element on consecutive edges.
// A warp spans multiple elements when te_cap is below 32.
//
// The gradient with respect to the quaternion follows by exact exponent
// manipulation inside the same table walk. The polynomial is differentiated
// as written; the radial component of that gradient (the homogeneity
// direction) is projected out upstream by the quaternion normalization, so
// the extension ambiguity off the unit sphere is immaterial.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <torch/library.h>
#include <torch/types.h>

#include <algorithm>
#include <tuple>

#include "device/nv/dispatch/launch_check.h"
#include "device/nv/math/scalar/reduction.cuh"
#include "device/nv/registration/operators.h"

namespace {

constexpr int kThreads = 256;
constexpr int kMaxEdgesPerBlock = 32;
constexpr int kAdjointEdges = 4;
// Degrees above ten leave the dedicated monomial path of the reference
// calculator as well; the Python gate falls back there.
constexpr int kMaxLmax = 10;

// Each byte selects one exponent. Consecutive powers of a component
// are te_cap words apart, including the lower powers used by the VJP.
struct Monomial {
  int exponent[4];
  const float* power[4];

  __device__ Monomial(
      const float* pw, int mono, int n_pow, int te_cap, int te) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      exponent[i] = (mono >> (8 * i)) & 0xff;
      power[i] = pw + (i * n_pow + exponent[i]) * te_cap + te;
    }
  }

  __device__ __forceinline__ float value() const {
    return *power[0] * *power[1] * *power[2] * *power[3];
  }
};

/// Store the power table as (4, n_pow, TE) with contiguous edges.
__device__ __forceinline__ void build_power_table(
    const float* __restrict__ quat,
    float* __restrict__ pw,
    int64_t edge_base,
    int64_t n_edge,
    int n_pow,
    int te_cap) {
  for (int t = threadIdx.x; t < te_cap * 4; t += blockDim.x) {
    const int te = t & (te_cap - 1);
    const int comp = t / te_cap;
    const int64_t edge = edge_base + te;
    const float q = edge < n_edge ? quat[edge * 4 + comp] : 0.f;
    float p = 1.f;
    for (int k = 0; k < n_pow; ++k) {
      pw[(comp * n_pow + k) * te_cap + te] = p;
      p *= q;
    }
  }
}

/// One block assembles ``TE`` edges' Wigner pairs in shared memory.
///
/// Shared layout: the power table with shape (4, n_pow, TE)
/// followed by the block-diagonal staging frame (``TE * D^2`` floats). The
/// frame is zero-filled once, the table walk writes only the block-diagonal
/// elements, and both outputs stream out linearly.
__global__ __launch_bounds__(kThreads) void wigner_dense_fwd_kernel(
    const float* __restrict__ quat,         // (E, 4)
    const int* __restrict__ elem_ptr,       // (NB + 1,)
    const int* __restrict__ elem_pos,       // (NB,) packed r * D + c
    const float* __restrict__ entry_coeff,  // (K,)
    const int* __restrict__ entry_mono,     // (K,) packed exponents
    float* __restrict__ d_out,              // (E, D, D)
    float* __restrict__ dt_out,             // (E, D, D)
    int64_t n_edge,
    int n_elem,
    int dim,
    int n_pow,
    int te_cap) {
  extern __shared__ float smem[];
  float* pw = smem;                          // (4, n_pow, TE)
  float* frame = smem + 4 * n_pow * te_cap;  // (TE, D, D)

  const int64_t edge_base = static_cast<int64_t>(blockIdx.x) * te_cap;
  const int dd = dim * dim;

  build_power_table(quat, pw, edge_base, n_edge, n_pow, te_cap);
  for (int i = threadIdx.x; i < te_cap * dd; i += blockDim.x) {
    frame[i] = 0.f;
  }
  __syncthreads();

  // === Step 1. Evaluate the sparse table over the (edge, element) tasks ===
  const int n_task = te_cap * n_elem;
  for (int task = threadIdx.x; task < n_task; task += blockDim.x) {
    const int te = task % te_cap;
    const int j = task / te_cap;
    const int begin = __ldg(elem_ptr + j);
    const int end = __ldg(elem_ptr + j + 1);
    float acc = 0.f;
    for (int k = begin; k < end; ++k) {
      acc = fmaf(__ldg(entry_coeff + k),
                 Monomial(pw, __ldg(entry_mono + k), n_pow, te_cap, te).value(),
                 acc);
    }
    frame[te * dd + __ldg(elem_pos + j)] = acc;
  }
  __syncthreads();

  // === Step 2. Stream the pair out with coalesced writes ===
  for (int i = threadIdx.x; i < te_cap * dd; i += blockDim.x) {
    const int te = i / dd;
    const int64_t edge = edge_base + te;
    if (edge >= n_edge) {
      break;
    }
    const int rem = i - te * dd;
    const int r = rem / dim;
    const int c = rem - r * dim;
    d_out[edge * dd + rem] = frame[te * dd + rem];
    dt_out[edge * dd + rem] = frame[te * dd + c * dim + r];
  }
}

/// Differentiate only the block-diagonal entries read by the rotation.
/// Each element uses the cotangent g_D[r, c] + g_Dt[c, r].
__global__ __launch_bounds__(kThreads) void wigner_dense_bwd_kernel(
    const float* __restrict__ g_d,          // (E, D, D)
    const float* __restrict__ g_dt,         // (E, D, D)
    const float* __restrict__ quat,         // (E, 4)
    const int* __restrict__ elem_ptr,       // (NB + 1,)
    const int* __restrict__ elem_pos,       // (NB,)
    const float* __restrict__ entry_coeff,  // (K,)
    const int* __restrict__ entry_mono,     // (K,)
    float* __restrict__ g_quat,             // (E, 4)
    int64_t n_edge,
    int n_elem,
    int dim,
    int n_pow) {
  constexpr int te_cap = kAdjointEdges;
  extern __shared__ float smem[];
  float* pw = smem;  // (4, n_pow, TE)
  const int64_t edge_base = static_cast<int64_t>(blockIdx.x) * te_cap;
  const int dd = dim * dim;
  build_power_table(quat, pw, edge_base, n_edge, n_pow, te_cap);
  __syncthreads();

  // te_cap divides a warp, so a thread owns one edge throughout the walk.
  const int te = threadIdx.x & (te_cap - 1);
  const int64_t edge = edge_base + te;
  float sum[4] = {};
  for (int task = threadIdx.x; task < n_elem * te_cap; task += kThreads) {
    const int j = task / te_cap;
    const int slot = __ldg(elem_pos + j);
    const int transpose = (slot % dim) * dim + slot / dim;
    const float g = edge < n_edge
                        ? g_d[edge * dd + slot] + g_dt[edge * dd + transpose]
                        : 0.f;
    const int begin = __ldg(elem_ptr + j);
    const int end = __ldg(elem_ptr + j + 1);
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    for (int k = begin; k < end; ++k) {
      const float coeff = __ldg(entry_coeff + k);
      const int mono = __ldg(entry_mono + k);
      const Monomial term(pw, mono, n_pow, te_cap, te);
      const auto& [a, b, c, d] = term.exponent;
      const auto& [qa, qb, qc, qd] = term.power;
      const float pa = *qa, pb = *qb, pc = *qc, pd = *qd;
      if (a > 0) {
        acc0 = fmaf(coeff * a, qa[-te_cap] * pb * pc * pd, acc0);
      }
      if (b > 0) {
        acc1 = fmaf(coeff * b, pa * qb[-te_cap] * pc * pd, acc1);
      }
      if (c > 0) {
        acc2 = fmaf(coeff * c, pa * pb * qc[-te_cap] * pd, acc2);
      }
      if (d > 0) {
        acc3 = fmaf(coeff * d, pa * pb * pc * qd[-te_cap], acc3);
      }
    }
    sum[0] = fmaf(g, acc0, sum[0]);
    sum[1] = fmaf(g, acc1, sum[1]);
    sum[2] = fmaf(g, acc2, sum[2]);
    sum[3] = fmaf(g, acc3, sum[3]);
  }

  // Lanes congruent modulo te_cap contribute to the same edge.
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    sum[i] = deepmd::warp_reduce<32, te_cap>(sum[i]);
  }
  // The table walk must finish before the partials reuse its storage.
  __syncthreads();
  if (threadIdx.x % 32 < te_cap) {
    const int warp = threadIdx.x / 32;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      smem[(4 * warp + i) * te_cap + te] = sum[i];
    }
  }
  __syncthreads();
  const int component = threadIdx.x / te_cap;
  if (component < 4 && edge < n_edge) {
    float total = 0.f;
#pragma unroll
    for (int warp = 0; warp < kThreads / 32; ++warp) {
      total += smem[(4 * warp + component) * te_cap + te];
    }
    g_quat[edge * 4 + component] = total;
  }
}

void check_inputs(const torch::Tensor& quat,
                  const torch::Tensor& elem_ptr,
                  const torch::Tensor& elem_pos,
                  const torch::Tensor& entry_coeff,
                  const torch::Tensor& entry_mono,
                  int64_t lmax,
                  const char* what) {
  TORCH_CHECK(quat.is_cuda() && quat.scalar_type() == torch::kFloat, what,
              ": the quaternion must be cuda fp32");
  TORCH_CHECK(quat.dim() == 2 && quat.size(1) == 4, what,
              ": the quaternion must have shape (E, 4)");
  TORCH_CHECK(1 <= lmax && lmax <= kMaxLmax, what,
              ": degree out of the supported range");
  int n_elem = 0;
  for (int l = 0; l <= lmax; ++l) {
    n_elem += (2 * l + 1) * (2 * l + 1);
  }
  const auto dev = quat.device();
  TORCH_CHECK(elem_ptr.device() == dev && elem_pos.device() == dev &&
                  entry_coeff.device() == dev && entry_mono.device() == dev,
              what, ": tables must share the quaternion device");
  TORCH_CHECK(elem_ptr.scalar_type() == torch::kInt &&
                  elem_pos.scalar_type() == torch::kInt &&
                  entry_mono.scalar_type() == torch::kInt &&
                  entry_coeff.scalar_type() == torch::kFloat,
              what, ": table dtypes must be (int32, int32, fp32, int32)");
  TORCH_CHECK(elem_ptr.dim() == 1 && elem_ptr.size(0) == n_elem + 1 &&
                  elem_pos.dim() == 1 && elem_pos.size(0) == n_elem,
              what,
              ": the element table must be 1D and cover every block-diagonal "
              "element of degree ",
              lmax);
  TORCH_CHECK(entry_coeff.dim() == 1 && entry_mono.dim() == 1 &&
                  entry_coeff.size(0) == entry_mono.size(0),
              what, ": coefficients and exponents must be 1D of equal length");
}

constexpr int kSharedBudget = 48 * 1024;

struct WignerTile {
  int edges;
  int bytes;
};

// The forward stages a dense matrix for each edge of its tile.
WignerTile wigner_tile(int dim, int n_pow) {
  const int per_edge = (dim * dim + 4 * n_pow) * sizeof(float);
  int edges = kMaxEdgesPerBlock;
  while (edges > 1 && edges * per_edge > kSharedBudget) {
    edges >>= 1;
  }
  return {edges, edges * per_edge};
}

/// Raise the dynamic shared-memory ceiling when one edge exceeds the 48 KiB
/// default (the largest supported degree at a single staged edge).
template <typename Kernel>
void allow_large_smem(Kernel kernel, int smem, const char* what) {
  if (smem > kSharedBudget) {
    const cudaError_t error = cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    TORCH_CHECK(
        error == cudaSuccess, what, ": configuring ", smem,
        " bytes of dynamic shared memory failed: ", cudaGetErrorString(error));
  }
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> dpa4_wigner_dense(
    torch::Tensor quat,
    torch::Tensor elem_ptr,
    torch::Tensor elem_pos,
    torch::Tensor entry_coeff,
    torch::Tensor entry_mono,
    int64_t lmax) {
  const at::cuda::OptionalCUDAGuard device_guard(quat.device());
  check_inputs(quat, elem_ptr, elem_pos, entry_coeff, entry_mono, lmax,
               "dpa4_wigner_dense");

  const int64_t n_edge = quat.size(0);
  const int dim = static_cast<int>((lmax + 1) * (lmax + 1));
  const int n_elem = static_cast<int>(elem_pos.size(0));
  const int n_pow = 2 * static_cast<int>(lmax) + 1;
  auto d_out = torch::empty({n_edge, dim, dim}, quat.options());
  auto dt_out = torch::empty({n_edge, dim, dim}, quat.options());
  if (n_edge == 0) {
    return {d_out, dt_out};
  }

  quat = quat.contiguous();
  elem_ptr = elem_ptr.contiguous();
  elem_pos = elem_pos.contiguous();
  entry_coeff = entry_coeff.contiguous();
  entry_mono = entry_mono.contiguous();

  const auto [te, smem] = wigner_tile(dim, n_pow);
  const unsigned blocks = static_cast<unsigned>((n_edge + te - 1) / te);
  const auto stream = at::cuda::getCurrentCUDAStream();
  allow_large_smem(wigner_dense_fwd_kernel, smem, "dpa4_wigner_dense");
  wigner_dense_fwd_kernel<<<dim3(blocks), dim3(kThreads), smem, stream>>>(
      quat.data_ptr<float>(), elem_ptr.data_ptr<int>(),
      elem_pos.data_ptr<int>(), entry_coeff.data_ptr<float>(),
      entry_mono.data_ptr<int>(), d_out.data_ptr<float>(),
      dt_out.data_ptr<float>(), n_edge, n_elem, dim, n_pow, te);
  dpa4::check_launch("dpa4_wigner_dense");
  return {d_out, dt_out};
}

torch::Tensor dpa4_wigner_dense_backward(torch::Tensor g_d,
                                         torch::Tensor g_dt,
                                         torch::Tensor quat,
                                         torch::Tensor elem_ptr,
                                         torch::Tensor elem_pos,
                                         torch::Tensor entry_coeff,
                                         torch::Tensor entry_mono,
                                         int64_t lmax) {
  const at::cuda::OptionalCUDAGuard device_guard(quat.device());
  check_inputs(quat, elem_ptr, elem_pos, entry_coeff, entry_mono, lmax,
               "dpa4_wigner_dense_backward");
  const auto dev = quat.device();
  const int64_t dim_check = (lmax + 1) * (lmax + 1);
  TORCH_CHECK(g_d.device() == dev && g_dt.device() == dev &&
                  g_d.scalar_type() == torch::kFloat &&
                  g_dt.scalar_type() == torch::kFloat,
              "dpa4_wigner_dense_backward: cotangents must be cuda fp32 on the "
              "quaternion device");
  TORCH_CHECK(g_d.sizes() == g_dt.sizes() && g_d.dim() == 3 &&
                  g_d.size(0) == quat.size(0) && g_d.size(1) == dim_check &&
                  g_d.size(2) == dim_check,
              "dpa4_wigner_dense_backward: cotangents must have shape "
              "(E, D, D)");

  const int64_t n_edge = quat.size(0);
  const int dim = static_cast<int>((lmax + 1) * (lmax + 1));
  const int n_elem = static_cast<int>(elem_pos.size(0));
  const int n_pow = 2 * static_cast<int>(lmax) + 1;
  auto g_quat = torch::empty(quat.sizes(), quat.options());
  if (n_edge == 0) {
    return g_quat;
  }

  quat = quat.contiguous();
  g_d = g_d.contiguous();
  g_dt = g_dt.contiguous();
  elem_ptr = elem_ptr.contiguous();
  elem_pos = elem_pos.contiguous();
  entry_coeff = entry_coeff.contiguous();
  entry_mono = entry_mono.contiguous();

  // One shared array holds component powers, then one partial per warp.
  const int smem =
      4 * kAdjointEdges * std::max(n_pow, kThreads / 32) * sizeof(float);
  const unsigned blocks =
      static_cast<unsigned>((n_edge + kAdjointEdges - 1) / kAdjointEdges);
  const auto stream = at::cuda::getCurrentCUDAStream();
  wigner_dense_bwd_kernel<<<dim3(blocks), dim3(kThreads), smem, stream>>>(
      g_d.data_ptr<float>(), g_dt.data_ptr<float>(), quat.data_ptr<float>(),
      elem_ptr.data_ptr<int>(), elem_pos.data_ptr<int>(),
      entry_coeff.data_ptr<float>(), entry_mono.data_ptr<int>(),
      g_quat.data_ptr<float>(), n_edge, n_elem, dim, n_pow);
  dpa4::check_launch("dpa4_wigner_dense_backward");
  return g_quat;
}

void deepmd::register_cuda_wigner_dense(torch::Library& definitions,
                                        torch::Library& cuda) {
  definitions.def(
      "dpa4_wigner_dense(Tensor quat, Tensor elem_ptr, Tensor elem_pos, "
      "Tensor entry_coeff, Tensor entry_mono, int lmax) -> (Tensor, Tensor)");
  cuda.impl("dpa4_wigner_dense", &dpa4_wigner_dense);
  definitions.def(
      "dpa4_wigner_dense_backward(Tensor g_d, Tensor g_dt, Tensor quat, "
      "Tensor elem_ptr, Tensor elem_pos, Tensor entry_coeff, "
      "Tensor entry_mono, int lmax) -> Tensor");
  cuda.impl("dpa4_wigner_dense_backward", &dpa4_wigner_dense_backward);
}
