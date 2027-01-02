// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Packed degree-diagonal Wigner runs and the quaternion cotangent.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <torch/library.h>
#include <torch/types.h>

#include <algorithm>

#include "device/nv/dispatch/launch_check.h"
#include "device/nv/math/scalar/reduction.cuh"
#include "device/nv/registration/operators.h"

namespace {

__device__ __forceinline__ float monomial(const float* q,
                                          const signed char* powers) {
  float value = 1.f;
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const int e = powers[c];
    const float base = q[c];
    for (int p = 0; p < e; ++p) {
      value *= base;
    }
  }
  return value;
}

/// Evaluate a quaternion monomial basis over all edges.
///
/// Consecutive threads cover consecutive basis elements of one edge, so the
/// quaternion row broadcasts and the store coalesces. The powers are formed by
/// repeated multiplication; the exponents are at most twice the largest
/// instantiated degree.
__global__ __launch_bounds__(256) void monomial_kernel(
    const float* __restrict__ quat,
    const signed char* __restrict__ exps,
    float* __restrict__ mono,
    int64_t total,
    int64_t n_mono) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int64_t edge = idx / n_mono;
  const int64_t m = idx - edge * n_mono;
  const float* q = quat + edge * 4;
  mono[idx] = monomial(q, exps + m * 4);
}

/// Monomial matrix of every edge on the given basis, shape (E, M).
torch::Tensor monomial_matrix(const torch::Tensor& quat,
                              const torch::Tensor& exps,
                              cudaStream_t stream) {
  const int64_t n_edge = quat.size(0);
  const int64_t n_mono = exps.size(0);
  auto mono = torch::empty({n_edge, n_mono}, quat.options());
  const int64_t total = n_edge * n_mono;
  if (total > 0) {
    const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    monomial_kernel<<<dim3(blocks), dim3(256), 0, stream>>>(
        quat.data_ptr<float>(), exps.data_ptr<signed char>(),
        mono.data_ptr<float>(), total, n_mono);
    dpa4::check_launch("dpa4_wigner_runs: monomial basis");
  }
  return mono;
}

/// Build the packed runs of every edge: one monomial sweep and one product.
torch::Tensor build_runs(const torch::Tensor& quat,
                         const torch::Tensor& mono_coeff,
                         const torch::Tensor& mono_exp,
                         cudaStream_t stream) {
  auto mono = monomial_matrix(quat, mono_exp, stream);  // (E, M)
  // Explicit outputs keep both contractions in FP32 under autocast.
  auto runs = at::empty({quat.size(0), mono_coeff.size(0)}, quat.options());
  at::mm_out(runs, mono, mono_coeff.t());
  return runs;
}

// Each warp consumes all four derivative rows of one edge. The monomial
// is shared across components and its products stay in registers.
__global__ void contract_monomials(const float* __restrict__ quat,
                                   const signed char* __restrict__ exps,
                                   const float* __restrict__ partial,
                                   float* __restrict__ grad,
                                   int64_t edges,
                                   int64_t terms) {
  const int64_t edge =
      (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  if (edge >= edges) {
    return;
  }
  const int lane = threadIdx.x % 32;
  float acc[4] = {};
  for (int64_t m = lane; m < terms; m += 32) {
    const float value = monomial(quat + edge * 4, exps + m * 4);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      acc[c] += value * partial[(4 * edge + c) * terms + m];
    }
  }
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const float sum = deepmd::warp_reduce(acc[c]);
    if (!lane) {
      grad[edge * 4 + c] = sum;
    }
  }
}

/// Contract the packed-run cotangent onto the quaternions.
///
/// The run is a polynomial in the quaternion, so the cotangent folds through
/// the derivative tables: a product against the slot-major table and a
/// reduction over the derivative basis. The extension of the polynomial
/// off the unit sphere is immaterial, because the quaternion normalization
/// upstream projects the radial gradient component out.
torch::Tensor contract_quat_grad(const torch::Tensor& quat,
                                 const torch::Tensor& g_runs,
                                 const torch::Tensor& dmono_coeff,
                                 const torch::Tensor& dmono_exp,
                                 cudaStream_t stream) {
  const int64_t n_edge = quat.size(0);
  const int64_t n_dmono = dmono_coeff.size(2);
  auto grad = torch::empty_like(quat);
  // Edges are independent. Keep at most 64 MiB of derivative rows in
  // flight and reuse the same workspace in stream order, including replay.
  constexpr int64_t capacity = (64 << 20) / sizeof(float);
  const int64_t width = 4 * n_dmono;
  if (width == 0) {
    return grad.zero_();
  }
  const int64_t tile = std::min(n_edge, std::max<int64_t>(1, capacity / width));
  auto partial = at::empty({tile, width}, quat.options());
  const auto coeff = dmono_coeff.flatten(1);
  for (int64_t first = 0; first < n_edge; first += tile) {
    const int64_t count = std::min(tile, n_edge - first);
    auto rows = partial.narrow(0, 0, count);
    at::mm_out(rows, g_runs.narrow(0, first, count), coeff);
    contract_monomials<<<(count + 7) / 8, 256, 0, stream>>>(
        quat.data_ptr<float>() + first * 4, dmono_exp.data_ptr<signed char>(),
        rows.data_ptr<float>(), grad.data_ptr<float>() + first * 4, count,
        n_dmono);
    dpa4::check_launch("dpa4_wigner_runs_backward");
  }
  return grad;
}

torch::Tensor dpa4_wigner_runs(torch::Tensor quat,
                               torch::Tensor mono_coeff,
                               torch::Tensor mono_exp,
                               int64_t lmax) {
  const at::cuda::OptionalCUDAGuard device_guard(quat.device());
  TORCH_CHECK(quat.is_cuda() && quat.scalar_type() == torch::kFloat &&
                  quat.dim() == 2 && quat.size(1) == 4,
              "dpa4_wigner_runs: the quaternions must be cuda fp32 (E, 4)");
  TORCH_CHECK(lmax >= 0, "dpa4_wigner_runs: lmax must be non-negative");
  const auto dev = quat.device();
  const int64_t nw = 3L * (lmax + 1) * (lmax + 1) - 2;
  TORCH_CHECK(mono_coeff.device() == dev &&
                  mono_coeff.scalar_type() == torch::kFloat &&
                  mono_coeff.dim() == 2 && mono_coeff.size(0) == nw,
              "dpa4_wigner_runs: the run coefficients must be cuda fp32 "
              "(NW, M)");
  TORCH_CHECK(
      mono_exp.device() == dev && mono_exp.scalar_type() == torch::kChar &&
          mono_exp.dim() == 2 && mono_exp.size(0) == mono_coeff.size(1) &&
          mono_exp.size(1) == 4,
      "dpa4_wigner_runs: the monomial exponents must be cuda int8 "
      "(M, 4)");
  return build_runs(quat.contiguous(), mono_coeff.contiguous(),
                    mono_exp.contiguous(), at::cuda::getCurrentCUDAStream());
}

torch::Tensor dpa4_wigner_runs_backward(torch::Tensor grad_runs,
                                        torch::Tensor quat,
                                        torch::Tensor dmono_coeff,
                                        torch::Tensor dmono_exp) {
  const at::cuda::OptionalCUDAGuard device_guard(quat.device());
  TORCH_CHECK(quat.is_cuda() && quat.scalar_type() == torch::kFloat &&
                  quat.dim() == 2 && quat.size(1) == 4,
              "dpa4_wigner_runs_backward: the quaternions must be cuda fp32 "
              "(E, 4)");
  const auto dev = quat.device();
  TORCH_CHECK(grad_runs.device() == dev &&
                  grad_runs.scalar_type() == torch::kFloat &&
                  grad_runs.dim() == 2 && grad_runs.size(0) == quat.size(0),
              "dpa4_wigner_runs_backward: grad_runs must be cuda fp32 "
              "(E, NW)");
  TORCH_CHECK(dmono_coeff.device() == dev &&
                  dmono_coeff.scalar_type() == torch::kFloat &&
                  dmono_coeff.dim() == 3 && dmono_coeff.size(1) == 4 &&
                  dmono_coeff.size(0) == grad_runs.size(1),
              "dpa4_wigner_runs_backward: the derivative coefficients must be "
              "cuda fp32 (NW, 4, M')");
  TORCH_CHECK(
      dmono_exp.device() == dev && dmono_exp.scalar_type() == torch::kChar &&
          dmono_exp.dim() == 2 && dmono_exp.size(0) == dmono_coeff.size(2) &&
          dmono_exp.size(1) == 4,
      "dpa4_wigner_runs_backward: the derivative exponents must be "
      "cuda int8 (M', 4)");
  return contract_quat_grad(quat.contiguous(), grad_runs.contiguous(),
                            dmono_coeff.contiguous(), dmono_exp.contiguous(),
                            at::cuda::getCurrentCUDAStream());
}

}  // namespace

void deepmd::register_cuda_wigner_runs(torch::Library& definitions,
                                       torch::Library& cuda) {
  definitions.def(
      "dpa4_wigner_runs(Tensor quat, Tensor mono_coeff, Tensor mono_exp, "
      "int lmax) -> Tensor");
  cuda.impl("dpa4_wigner_runs", &dpa4_wigner_runs);
  definitions.def(
      "dpa4_wigner_runs_backward(Tensor grad_runs, Tensor quat, "
      "Tensor dmono_coeff, Tensor dmono_exp) -> Tensor");
  cuda.impl("dpa4_wigner_runs_backward", &dpa4_wigner_runs_backward);
}
