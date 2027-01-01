// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cuda_runtime.h>

#include <type_traits>

#include "coefficients.h"
#include "device/nv/math/scalar/reduction.cuh"

namespace deepmd::long_range {

constexpr int kWarp = 32;
constexpr double kPi = 3.14159265358979323846;

// The terms of the transform of the kernel in the precision of the
// transforms: 1 / (4 alpha^2) of the les kernel, or, for every Gaussian of the
// sog kernel, its weight a_g (2 pi)^(3/2) sigma_g^3 and half its squared
// width, from ``coefficient``, which holds alpha, or the amplitudes and then
// the rates c_g = log2(e) / (2 sigma_g^2).
template <typename Real>
struct KernelTerms {
  Real inv_four_alpha_sq;
  Real weight[kMaxGaussians];
  Real half_width_sq[kMaxGaussians];
};

template <typename Real>
__device__ void load_kernel_terms(int kernel,
                                  const double* __restrict__ coefficient,
                                  int gaussians,
                                  KernelTerms<Real>& terms) {
  if (threadIdx.x == 0) {
    const double alpha = coefficient[0];
    terms.inv_four_alpha_sq =
        kernel == kLes ? static_cast<Real>(0.25 / (alpha * alpha)) : Real(0);
  }
  // (2 pi)^{3/2}
  constexpr double kGaussianNorm = 15.749609945722419;
  for (int g = threadIdx.x; g < gaussians; g += blockDim.x) {
    // sigma^2 = log2(e) / (2 c) = 1 / (2 c ln 2)
    const double width_sq = 0.72134752044448170 / coefficient[gaussians + g];
    terms.weight[g] = static_cast<Real>(coefficient[g] * kGaussianNorm *
                                        width_sq * sqrt(width_sq));
    terms.half_width_sq[g] = static_cast<Real>(0.5 * width_sq);
  }
}

// The transform of the kernel at k^2 and its derivative with respect to k^2.
template <typename Real>
__device__ __forceinline__ void kernel_transform(int kernel,
                                                 const KernelTerms<Real>& terms,
                                                 int gaussians,
                                                 Real k_sq,
                                                 Real& value,
                                                 Real& slope) {
  if (kernel == kLes) {
    value = 4.f * static_cast<Real>(kPi) *
            ::exp(-k_sq * terms.inv_four_alpha_sq) / k_sq;
    slope = value * (-terms.inv_four_alpha_sq - 1.f / k_sq);
    return;
  }
  value = 0.f;
  slope = 0.f;
  for (int g = 0; g < gaussians; ++g) {
    // The virial reuses the rounded product in the slope. Preserve this
    // rounding when only the value survives dead-code elimination.
    const Real factor = ::exp(-terms.half_width_sq[g] * k_sq);
    Real term;
    if constexpr (std::is_same_v<Real, float>) {
      term = __fmul_rn(terms.weight[g], factor);
    } else {
      term = terms.weight[g] * factor;
    }
    value += term;
    slope -= terms.half_width_sq[g] * term;
  }
}

// The contact value K(0) of the kernel.
__device__ inline double contact_value(int kernel,
                                       const double* __restrict__ coefficient,
                                       int gaussians) {
  if (kernel == kLes) {
    return 1.1283791670955126 * coefficient[0];
  }
  double value = 0.0;
  for (int g = 0; g < gaussians; ++g) {
    value += coefficient[g];
  }
  return value;
}

// The contact correction has diagonal (K(0), D, D, D), with D the
// negative radial slope K'(r)/r at contact.
__device__ inline double dipole_contact(int kernel,
                                        const double* coefficient,
                                        int gaussians) {
  if (kernel == kLes) {
    const double alpha = coefficient[0];
    return (4.0 / (3.0 * sqrt(kPi))) * alpha * alpha * alpha;
  }
  double value = 0.0;
  for (int g = 0; g < gaussians; ++g) {
    value += coefficient[g] * coefficient[gaussians + g];
  }
  return (2.0 * log(2.0)) * value;
}

}  // namespace deepmd::long_range
