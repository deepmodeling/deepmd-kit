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

#include <ATen/Dispatch.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <torch/library.h>
#include <torch/types.h>

#include <tuple>

#include "device/nv/dispatch/launch_check.h"
#include "device/nv/registration/operators.h"

namespace {

constexpr int kThreads = 256;
constexpr int kMaxSeries = 16;

// The two polynomial orders are bounded. The frequency table is
// unrestricted and broadcasts one read-only element per warp at a time.
struct RadialSeries {
  float env[kMaxSeries], rbf[kMaxSeries];
};

__device__ __forceinline__ const RadialSeries& stage_series(const float* env,
                                                            const float* rbf,
                                                            int env_order,
                                                            int rbf_order) {
  __shared__ RadialSeries series;
  if (threadIdx.x < env_order) {
    series.env[threadIdx.x] = env[threadIdx.x];
  }
  if (threadIdx.x < rbf_order) {
    series.rbf[threadIdx.x] = rbf[threadIdx.x];
  }
  __syncthreads();
  return series;
}

/// Basis families with an implementation.
enum BasisType : int { kBessel = 0, kGaussian = 1 };

/// The optional C3 envelope and its derivative with respect to the distance.
///
/// An empty series denotes the identity factor with zero derivative.
/// ``u`` saturates outside the cutoff, where both the value and the derivative
/// are identically zero, which is what makes the potential energy surface C3
/// continuous at ``rcut``.
template <typename T>
__device__ __forceinline__ void envelope_pair(T r,
                                              T rcut,
                                              T inv_rcut,
                                              const float* series,
                                              int order,
                                              T& value,
                                              T& derivative) {
  if (order == 0) {
    value = 1;
    derivative = 0;
    return;
  }
  const T u = fmin(fmax((rcut - r) * inv_rcut, T(0)), T(1));
  const T x = 1 - u;
  T s = series[order - 1];
  T ds = 0;
  for (int k = order - 2; k >= 0; --k) {
    ds = fma(x, ds, s);
    s = fma(x, s, T(series[k]));
  }
  const T u3 = u * u * u;
  value = u3 * u * s;
  // du/dr = -1/rcut and dx/dr = +1/rcut inside the cutoff.
  derivative = (u3 * fma(u, ds, -4 * s)) * inv_rcut;
}

/// Near contact the direct derivative (f cos(t) - phi) / r loses precision.
/// Use the same even series and transition points as RadialBasis.
template <bool Derivative, typename T>
__device__ __forceinline__ T bessel(T r, T inv_r, T f, T& derivative) {
  const T t = r * f;
  constexpr T threshold = sizeof(T) == sizeof(double) ? 0.03125 : 0.25;
  if (fabs(t) < threshold) {
    const T t2 = t * t;
    if constexpr (Derivative) {
      derivative =
          f * f * t *
          (-T(1) / 3 + t2 * (T(1) / 30 - t2 * (T(1) / 840 - t2 / 45360)));
    }
    return f * (1 - t2 * (T(1) / 6 - t2 * (T(1) / 120 -
                                           t2 * (T(1) / 5040 - t2 / 362880))));
  }
  if constexpr (Derivative) {
    T sine, cosine;
    sincos(t, &sine, &cosine);
    const T phi = sine * inv_r;
    derivative = fma(f, cosine, -phi) * inv_r;
    return phi;
  }
  return sin(t) * inv_r;
}

// T follows the physical distance. Only completed features are rounded to
// the network precision. Their cotangents return in the same network dtype.
template <typename T>
__global__ __launch_bounds__(kThreads) void edge_radial_fwd_kernel(
    const T* __restrict__ edge_len,   // (E,)
    const float* __restrict__ keep,   // (E,)
    const float* __restrict__ freqs,  // (n_radial,)
    const float* __restrict__ env_series,
    const float* __restrict__ rbf_series,
    float* __restrict__ env,  // (E,)
    float* __restrict__ rbf,  // (E, n_radial)
    int64_t n_edge,
    int64_t n_radial,
    int env_order,
    int rbf_order,
    T rcut,
    T inv_rcut,
    T gaussian_coeff,
    int basis) {
  const auto& series =
      stage_series(env_series, rbf_series, env_order, rbf_order);

  for (int64_t e = blockIdx.x * static_cast<int64_t>(kThreads) + threadIdx.x;
       e < n_edge; e += static_cast<int64_t>(kThreads) * gridDim.x) {
    const T r = edge_len[e];
    const T mask = keep[e];
    T e1 = 0;
    T d1 = 0;
    envelope_pair(r, rcut, inv_rcut, series.env, env_order, e1, d1);
    env[e] = mask * e1;

    T e2 = 0;
    T d2 = 0;
    envelope_pair(r, rcut, inv_rcut, series.rbf, rbf_order, e2, d2);
    const T scale = mask * e2;
    float* row = rbf + e * n_radial;
    if (basis == kBessel) {
      // The sinc limit at zero distance is phi(0) = f.
      const T inv_r = r == 0 ? 0 : T(1) / r;
      for (int64_t n = 0; n < n_radial; ++n) {
        T unused;
        row[n] = scale * bessel<false>(r, inv_r, T(freqs[n]), unused);
      }
    } else {
      for (int64_t n = 0; n < n_radial; ++n) {
        const T dr = r - freqs[n];
        row[n] = scale * exp(dr * dr * gaussian_coeff);
      }
    }
  }
}

template <typename T>
__global__ __launch_bounds__(kThreads) void edge_radial_bwd_kernel(
    const float* __restrict__ grad_env,  // (E,)
    const float* __restrict__ grad_rbf,  // (E, n_radial)
    const T* __restrict__ edge_len,      // (E,)
    const float* __restrict__ keep,      // (E,)
    const float* __restrict__ freqs,     // (n_radial,)
    const float* __restrict__ env_series,
    const float* __restrict__ rbf_series,
    T* __restrict__ grad_len,  // (E,)
    int64_t n_edge,
    int64_t n_radial,
    int env_order,
    int rbf_order,
    T rcut,
    T inv_rcut,
    T gaussian_coeff,
    int basis) {
  const auto& series =
      stage_series(env_series, rbf_series, env_order, rbf_order);

  for (int64_t e = blockIdx.x * static_cast<int64_t>(kThreads) + threadIdx.x;
       e < n_edge; e += static_cast<int64_t>(kThreads) * gridDim.x) {
    const T r = edge_len[e];
    const T mask = keep[e];
    T e1 = 0;
    T d1 = 0;
    envelope_pair(r, rcut, inv_rcut, series.env, env_order, e1, d1);
    T total = grad_env[e] * mask * d1;

    T e2 = 0;
    T d2 = 0;
    envelope_pair(r, rcut, inv_rcut, series.rbf, rbf_order, e2, d2);
    const float* row = grad_rbf + e * n_radial;
    const T inv_r = r == 0 ? 0 : T(1) / r;
    for (int64_t n = 0; n < n_radial; ++n) {
      T phi = 0;
      T dphi = 0;
      if (basis == kBessel) {
        phi = bessel<true>(r, inv_r, T(freqs[n]), dphi);
      } else {
        const T dr = r - freqs[n];
        phi = exp(dr * dr * gaussian_coeff);
        dphi = phi * 2 * dr * gaussian_coeff;
      }
      total = fma(row[n] * mask, fma(dphi, e2, phi * d2), total);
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
  TORCH_CHECK(edge_len.is_cuda() && (edge_len.scalar_type() == torch::kFloat ||
                                     edge_len.scalar_type() == torch::kDouble),
              what, ": the distance must be cuda fp32 or fp64");
  TORCH_CHECK(
      edge_len.dim() == 1 || (edge_len.dim() == 2 && edge_len.size(1) == 1),
      what, ": the distance must have shape (E,) or (E, 1)");
  const auto dev = edge_len.device();
  const int64_t n_edge = edge_len.size(0);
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

unsigned block_count(int64_t n_edge) {
  const int64_t blocks = (n_edge + kThreads - 1) / kThreads;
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

  const int64_t n_edge = edge_len.size(0);
  const int64_t n_radial = freqs.numel();
  auto env = torch::empty({n_edge, 1}, keep.options());
  auto rbf = torch::empty({n_edge, n_radial}, keep.options());
  if (n_edge == 0) {
    return {env, rbf};
  }
  edge_len = edge_len.contiguous();
  keep = keep.contiguous();
  freqs = freqs.contiguous();
  env_series = env_series.contiguous();
  rbf_series = rbf_series.contiguous();
  const int rbf_order = static_cast<int>(rbf_series.size(0));
  AT_DISPATCH_FLOATING_TYPES(edge_len.scalar_type(), "dpa4_edge_radial", [&] {
    edge_radial_fwd_kernel<scalar_t><<<block_count(n_edge), kThreads, 0,
                                       at::cuda::getCurrentCUDAStream()>>>(
        edge_len.data_ptr<scalar_t>(), keep.data_ptr<float>(),
        freqs.data_ptr<float>(), env_series.data_ptr<float>(),
        rbf_order > 0 ? rbf_series.data_ptr<float>() : nullptr,
        env.data_ptr<float>(), rbf.data_ptr<float>(), n_edge, n_radial,
        static_cast<int>(env_series.size(0)), rbf_order, rcut, 1.0 / rcut,
        gaussian_coeff, static_cast<int>(basis));
  });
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
  const int64_t n_edge = edge_len.size(0);
  const int64_t n_radial = freqs.numel();
  TORCH_CHECK(
      grad_env.device() == dev && grad_env.scalar_type() == torch::kFloat &&
          ((grad_env.dim() == 1 && grad_env.size(0) == n_edge) ||
           (grad_env.dim() == 2 && grad_env.size(0) == n_edge &&
            grad_env.size(1) == 1)),
      "dpa4_edge_radial_backward: grad_env must be cuda fp32 (E,) or (E, 1)");
  TORCH_CHECK(grad_rbf.device() == dev &&
                  grad_rbf.scalar_type() == torch::kFloat &&
                  grad_rbf.dim() == 2 && grad_rbf.size(0) == n_edge &&
                  grad_rbf.size(1) == n_radial,
              "dpa4_edge_radial_backward: grad_rbf must be cuda fp32 "
              "(E, n_radial)");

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
  AT_DISPATCH_FLOATING_TYPES(
      edge_len.scalar_type(), "dpa4_edge_radial_backward", [&] {
        edge_radial_bwd_kernel<scalar_t><<<block_count(n_edge), kThreads, 0,
                                           at::cuda::getCurrentCUDAStream()>>>(
            grad_env.data_ptr<float>(), grad_rbf.data_ptr<float>(),
            edge_len.data_ptr<scalar_t>(), keep.data_ptr<float>(),
            freqs.data_ptr<float>(), env_series.data_ptr<float>(),
            rbf_order > 0 ? rbf_series.data_ptr<float>() : nullptr,
            grad_len.data_ptr<scalar_t>(), n_edge, n_radial,
            static_cast<int>(env_series.size(0)), rbf_order, rcut, 1.0 / rcut,
            gaussian_coeff, static_cast<int>(basis));
      });
  dpa4::check_launch("dpa4_edge_radial_backward");
  return grad_len;
}

void deepmd::register_cuda_edge_radial(torch::Library& definitions,
                                       torch::Library& cuda) {
  definitions.def(
      "dpa4_edge_radial(Tensor edge_len, Tensor keep, Tensor freqs, "
      "Tensor env_series, Tensor rbf_series, float rcut, "
      "float gaussian_coeff, int basis) -> (Tensor env, Tensor rbf)");
  cuda.impl("dpa4_edge_radial", &dpa4_edge_radial);
  definitions.def(
      "dpa4_edge_radial_backward(Tensor grad_env, Tensor grad_rbf, "
      "Tensor edge_len, Tensor keep, Tensor freqs, Tensor env_series, "
      "Tensor rbf_series, float rcut, float gaussian_coeff, int basis) "
      "-> Tensor");
  cuda.impl("dpa4_edge_radial_backward", &dpa4_edge_radial_backward);
}
