// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Fused cutoff envelope and radial basis for SeZM / DPA4 inference.
//
// Both quantities the edge cache derives from the pair distance are functions
// of that distance alone:
//
//   env[e]     = keep[e] * E_p1(r)
//   rbf[e, n]  = keep[e] * phi_n(r) * E_p2(r)
//
// An empty basis-envelope series selects the raw basis without E_p2.
//
// The C3 cutoff has the factored form
//
//   u = clamp((rcut - r) / rcut, 0, 1),  x = 1 - u,  E_p(r) = u^4 * S_p(x)
//
// where ``S_p`` is the Horner series of the positive binomial coefficients, and
// the basis either Bessel, ``phi_n(r) = sin(r f_n) / r``, or Gaussian,
// ``phi_n(r) = exp(k (r - c_n)^2)`` with ``k < 0``.
//
// One thread evaluates both envelopes for an edge and writes its basis.
// The backward contracts every cotangent back onto the distance analytically;
// the basis frequencies are inference-time constants and take no gradient.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <torch/library.h>
#include <torch/types.h>

#include <tuple>

#include "dpa4/gpu/nv/launch_check.h"

namespace {

constexpr int kThreads = 256;
constexpr int kMaxSeries = 16;

struct RadialTables {
  const float *env, *rbf, *freq;
};

constexpr int kFrequencyOffset = 2 * kMaxSeries;

constexpr int radial_bytes(int n_radial) {
  return (kFrequencyOffset + n_radial) * sizeof(float);
}

__device__ __forceinline__ RadialTables stage_radial(const float* env_series,
                                                     const float* rbf_series,
                                                     const float* freqs,
                                                     int env_order,
                                                     int rbf_order,
                                                     int n_radial) {
  extern __shared__ float shared[];
  float* s_env = shared;
  float* s_rbf = shared + kMaxSeries;
  float* s_freq = shared + kFrequencyOffset;
  for (int i = threadIdx.x; i < env_order; i += kThreads) {
    s_env[i] = env_series[i];
  }
  for (int i = threadIdx.x; i < rbf_order; i += kThreads) {
    s_rbf[i] = rbf_series[i];
  }
  for (int i = threadIdx.x; i < n_radial; i += kThreads) {
    s_freq[i] = freqs[i];
  }
  __syncthreads();
  return {s_env, s_rbf, s_freq};
}

/// Basis families with an implementation.
enum BasisType : int { kBessel = 0, kGaussian = 1 };

/// The optional C3 envelope and its derivative with respect to the distance.
///
/// An empty series denotes the identity factor with zero derivative.
/// ``u`` saturates outside the cutoff, where both the value and the derivative
/// are identically zero, which is what makes the potential energy surface C3
/// continuous at ``rcut``.
__device__ __forceinline__ void envelope_pair(float r,
                                              float inv_rcut,
                                              const float* series,
                                              int order,
                                              float& value,
                                              float& derivative) {
  if (order == 0) {
    value = 1.f;
    derivative = 0.f;
    return;
  }
  const float u = fminf(fmaxf((1.f - r * inv_rcut), 0.f), 1.f);
  const float x = 1.f - u;
  float s = series[order - 1];
  float ds = 0.f;
  for (int k = order - 2; k >= 0; --k) {
    ds = fmaf(x, ds, s);
    s = fmaf(x, s, series[k]);
  }
  const float u2 = u * u;
  const float u3 = u2 * u;
  value = u3 * u * s;
  // du/dr = -1/rcut and dx/dr = +1/rcut inside the cutoff, giving
  // d/dr [u^4 S] = u^3 (u S' - 4 S) / rcut. Outside, u is clamped and both the
  // value and the derivative vanish with it, which is the C3 contact.
  derivative = (u > 0.f) ? (u3 * fmaf(u, ds, -4.f * s)) * inv_rcut : 0.f;
}

/// For small t = r f the terms in (f cos(t) - phi) / r cancel.
/// Expand f sinc(t) and its derivative through t^6 and t^5, respectively.
/// At |t| = 1/4 the first omitted terms are below float32 rounding error.
template <bool Derivative>
__device__ __forceinline__ float bessel(float r,
                                        float inv_r,
                                        float f,
                                        float& derivative) {
  const float t = r * f;
  if (fabsf(t) < 0.25f) {
    const float t2 = t * t;
    if constexpr (Derivative) {
      derivative = f * f * t * (-1.f / 3.f + t2 * (1.f / 30.f - t2 / 840.f));
    }
    return f * (1.f - t2 * (1.f / 6.f - t2 * (1.f / 120.f - t2 / 5040.f)));
  }
  if constexpr (Derivative) {
    float sine, cosine;
    sincosf(t, &sine, &cosine);
    const float phi = sine * inv_r;
    derivative = fmaf(f, cosine, -phi) * inv_r;
    return phi;
  }
  return sinf(t) * inv_r;
}

__global__ __launch_bounds__(kThreads) void edge_radial_fwd_kernel(
    const float* __restrict__ edge_len,  // (E,)
    const float* __restrict__ keep,      // (E,)
    const float* __restrict__ freqs,     // (n_radial,)
    const float* __restrict__ env_series,
    const float* __restrict__ rbf_series,
    float* __restrict__ env,  // (E,)
    float* __restrict__ rbf,  // (E, n_radial)
    long n_edge,
    int n_radial,
    int env_order,
    int rbf_order,
    float inv_rcut,
    float gaussian_coeff,
    int basis) {
  const auto [s_env, s_rbf, s_freq] = stage_radial(
      env_series, rbf_series, freqs, env_order, rbf_order, n_radial);

  for (long e = blockIdx.x * static_cast<long>(kThreads) + threadIdx.x;
       e < n_edge; e += static_cast<long>(kThreads) * gridDim.x) {
    const float r = edge_len[e];
    const float mask = keep[e];
    float e1 = 0.f;
    float d1 = 0.f;
    envelope_pair(r, inv_rcut, s_env, env_order, e1, d1);
    env[e] = mask * e1;

    float e2 = 0.f;
    float d2 = 0.f;
    envelope_pair(r, inv_rcut, s_rbf, rbf_order, e2, d2);
    const float scale = mask * e2;
    float* row = rbf + e * static_cast<long>(n_radial);
    if (basis == kBessel) {
      // The sinc limit at zero distance is phi(0) = f.
      const float inv_r = r == 0.f ? 0.f : 1.f / r;
      for (int n = 0; n < n_radial; ++n) {
        float unused;
        row[n] = scale * bessel<false>(r, inv_r, s_freq[n], unused);
      }
    } else {
      for (int n = 0; n < n_radial; ++n) {
        const float dr = r - s_freq[n];
        row[n] = scale * expf(dr * dr * gaussian_coeff);
      }
    }
  }
}

__global__ __launch_bounds__(kThreads) void edge_radial_bwd_kernel(
    const float* __restrict__ grad_env,  // (E,)
    const float* __restrict__ grad_rbf,  // (E, n_radial)
    const float* __restrict__ edge_len,  // (E,)
    const float* __restrict__ keep,      // (E,)
    const float* __restrict__ freqs,     // (n_radial,)
    const float* __restrict__ env_series,
    const float* __restrict__ rbf_series,
    float* __restrict__ grad_len,  // (E,)
    long n_edge,
    int n_radial,
    int env_order,
    int rbf_order,
    float inv_rcut,
    float gaussian_coeff,
    int basis) {
  const auto [s_env, s_rbf, s_freq] = stage_radial(
      env_series, rbf_series, freqs, env_order, rbf_order, n_radial);

  for (long e = blockIdx.x * static_cast<long>(kThreads) + threadIdx.x;
       e < n_edge; e += static_cast<long>(kThreads) * gridDim.x) {
    const float r = edge_len[e];
    const float mask = keep[e];
    float e1 = 0.f;
    float d1 = 0.f;
    envelope_pair(r, inv_rcut, s_env, env_order, e1, d1);
    float total = grad_env[e] * mask * d1;

    float e2 = 0.f;
    float d2 = 0.f;
    envelope_pair(r, inv_rcut, s_rbf, rbf_order, e2, d2);
    const float* row = grad_rbf + e * static_cast<long>(n_radial);
    const float inv_r = r == 0.f ? 0.f : 1.f / r;
    for (int n = 0; n < n_radial; ++n) {
      float phi = 0.f;
      float dphi = 0.f;
      if (basis == kBessel) {
        phi = bessel<true>(r, inv_r, s_freq[n], dphi);
      } else {
        const float dr = r - s_freq[n];
        phi = expf(dr * dr * gaussian_coeff);
        dphi = phi * 2.f * dr * gaussian_coeff;
      }
      total = fmaf(row[n] * mask, fmaf(dphi, e2, phi * d2), total);
    }
    grad_len[e] = total;
  }
}

void check_inputs(const torch::Tensor& edge_len,
                  const torch::Tensor& keep,
                  const torch::Tensor& freqs,
                  const torch::Tensor& env_series,
                  const torch::Tensor& rbf_series,
                  double rcut,
                  int64_t basis,
                  const char* what) {
  TORCH_CHECK(edge_len.is_cuda() && edge_len.scalar_type() == torch::kFloat,
              what, ": the distance must be cuda fp32");
  TORCH_CHECK(
      edge_len.dim() == 1 || (edge_len.dim() == 2 && edge_len.size(1) == 1),
      what, ": the distance must have shape (E,) or (E, 1)");
  const auto dev = edge_len.device();
  const long n_edge = edge_len.size(0);
  TORCH_CHECK(
      keep.device() == dev && keep.scalar_type() == torch::kFloat &&
          ((keep.dim() == 1 && keep.size(0) == n_edge) ||
           (keep.dim() == 2 && keep.size(0) == n_edge && keep.size(1) == 1)),
      what, ": keep must be cuda fp32 with shape (E,) or (E, 1)");
  TORCH_CHECK(
      freqs.device() == dev && freqs.scalar_type() == torch::kFloat &&
          freqs.numel() > 0 &&
          (freqs.dim() == 1 || (freqs.dim() == 2 && freqs.size(0) == 1)),
      what,
      ": freqs must be non-empty cuda fp32 with shape (n_radial,) or "
      "(1, n_radial)");
  TORCH_CHECK(env_series.device() == dev &&
                  env_series.scalar_type() == torch::kFloat &&
                  env_series.dim() == 1 && 1 <= env_series.size(0) &&
                  env_series.size(0) <= kMaxSeries,
              what,
              ": expected 1D cuda fp32 edge-envelope series of length 1 "
              "to ",
              kMaxSeries);
  TORCH_CHECK(rbf_series.device() == dev &&
                  rbf_series.scalar_type() == torch::kFloat &&
                  rbf_series.dim() == 1 && rbf_series.size(0) <= kMaxSeries,
              what,
              ": expected 1D cuda fp32 basis-envelope series of length 0 "
              "to ",
              kMaxSeries);
  TORCH_CHECK(rcut > 0.0, what, ": rcut must be positive");
  TORCH_CHECK(basis == kBessel || basis == kGaussian, what,
              ": unsupported radial basis type ", basis);
}

unsigned block_count(long n_edge) {
  const long blocks = (n_edge + kThreads - 1) / kThreads;
  return static_cast<unsigned>(blocks > 65535 ? 65535 : blocks);
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> dpa4_edge_radial(
    torch::Tensor edge_len,
    torch::Tensor keep,
    torch::Tensor freqs,
    torch::Tensor env_series,
    torch::Tensor rbf_series,
    double rcut,
    double gaussian_coeff,
    int64_t basis) {
  const at::cuda::OptionalCUDAGuard device_guard(edge_len.device());
  check_inputs(edge_len, keep, freqs, env_series, rbf_series, rcut, basis,
               "dpa4_edge_radial");

  const long n_edge = edge_len.size(0);
  const int n_radial = static_cast<int>(freqs.numel());
  auto env = torch::empty({n_edge, 1}, edge_len.options());
  auto rbf = torch::empty({n_edge, n_radial}, edge_len.options());
  if (n_edge == 0) {
    return {env, rbf};
  }
  edge_len = edge_len.contiguous();
  keep = keep.contiguous();
  freqs = freqs.contiguous();
  env_series = env_series.contiguous();
  rbf_series = rbf_series.contiguous();
  const int rbf_order = static_cast<int>(rbf_series.size(0));
  const int shared = radial_bytes(n_radial);
  edge_radial_fwd_kernel<<<dim3(block_count(n_edge)), dim3(kThreads), shared,
                           at::cuda::getCurrentCUDAStream()>>>(
      edge_len.data_ptr<float>(), keep.data_ptr<float>(),
      freqs.data_ptr<float>(), env_series.data_ptr<float>(),
      rbf_order > 0 ? rbf_series.data_ptr<float>() : nullptr,
      env.data_ptr<float>(), rbf.data_ptr<float>(), n_edge, n_radial,
      static_cast<int>(env_series.size(0)), rbf_order,
      static_cast<float>(1.0 / rcut), static_cast<float>(gaussian_coeff),
      static_cast<int>(basis));
  dpa4::check_launch("dpa4_edge_radial");
  return {env, rbf};
}

torch::Tensor dpa4_edge_radial_backward(torch::Tensor grad_env,
                                        torch::Tensor grad_rbf,
                                        torch::Tensor edge_len,
                                        torch::Tensor keep,
                                        torch::Tensor freqs,
                                        torch::Tensor env_series,
                                        torch::Tensor rbf_series,
                                        double rcut,
                                        double gaussian_coeff,
                                        int64_t basis) {
  const at::cuda::OptionalCUDAGuard device_guard(edge_len.device());
  check_inputs(edge_len, keep, freqs, env_series, rbf_series, rcut, basis,
               "dpa4_edge_radial_backward");
  const auto dev = edge_len.device();
  const long n_edge = edge_len.size(0);
  const long n_radial_64 = freqs.numel();
  TORCH_CHECK(
      grad_env.device() == dev && grad_env.scalar_type() == torch::kFloat &&
          ((grad_env.dim() == 1 && grad_env.size(0) == n_edge) ||
           (grad_env.dim() == 2 && grad_env.size(0) == n_edge &&
            grad_env.size(1) == 1)),
      "dpa4_edge_radial_backward: grad_env must be cuda fp32 (E,) or (E, 1)");
  TORCH_CHECK(grad_rbf.device() == dev &&
                  grad_rbf.scalar_type() == torch::kFloat &&
                  grad_rbf.dim() == 2 && grad_rbf.size(0) == n_edge &&
                  grad_rbf.size(1) == n_radial_64,
              "dpa4_edge_radial_backward: grad_rbf must be cuda fp32 "
              "(E, n_radial)");

  const int n_radial = static_cast<int>(n_radial_64);
  auto grad_len = torch::empty({n_edge, 1}, edge_len.options());
  if (n_edge == 0) {
    return grad_len;
  }
  grad_env = grad_env.contiguous();
  grad_rbf = grad_rbf.contiguous();
  edge_len = edge_len.contiguous();
  keep = keep.contiguous();
  freqs = freqs.contiguous();
  env_series = env_series.contiguous();
  rbf_series = rbf_series.contiguous();
  const int rbf_order = static_cast<int>(rbf_series.size(0));
  const int shared = radial_bytes(n_radial);
  edge_radial_bwd_kernel<<<dim3(block_count(n_edge)), dim3(kThreads), shared,
                           at::cuda::getCurrentCUDAStream()>>>(
      grad_env.data_ptr<float>(), grad_rbf.data_ptr<float>(),
      edge_len.data_ptr<float>(), keep.data_ptr<float>(),
      freqs.data_ptr<float>(), env_series.data_ptr<float>(),
      rbf_order > 0 ? rbf_series.data_ptr<float>() : nullptr,
      grad_len.data_ptr<float>(), n_edge, n_radial,
      static_cast<int>(env_series.size(0)), rbf_order,
      static_cast<float>(1.0 / rcut), static_cast<float>(gaussian_coeff),
      static_cast<int>(basis));
  dpa4::check_launch("dpa4_edge_radial_backward");
  return grad_len;
}

TORCH_LIBRARY_FRAGMENT(deepmd, m) {
  m.def(
      "dpa4_edge_radial(Tensor edge_len, Tensor keep, Tensor freqs, "
      "Tensor env_series, Tensor rbf_series, float rcut, "
      "float gaussian_coeff, int basis) -> (Tensor env, Tensor rbf)");
  m.impl("dpa4_edge_radial", torch::kCUDA, &dpa4_edge_radial);
  m.def(
      "dpa4_edge_radial_backward(Tensor grad_env, Tensor grad_rbf, "
      "Tensor edge_len, Tensor keep, Tensor freqs, Tensor env_series, "
      "Tensor rbf_series, float rcut, float gaussian_coeff, int basis) "
      "-> Tensor");
  m.impl("dpa4_edge_radial_backward", torch::kCUDA, &dpa4_edge_radial_backward);
}
