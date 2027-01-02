// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cooperative_groups/reduce.h>

#include "device/nv/long_range/field/fourier.cuh"
#include "jet.cuh"

namespace deepmd::long_range::training {

// The explicit lattice and the mesh differ in their geometric factors, but
// both act on each mode through Khat(u), u = |k|^2, and its derivative.
// The gradient arguments exclude the self interaction from the mode sum.
struct Spectrum {
  const double* coefficient;
  const double* strain_seed;
  double* grad;
  int kernel, gaussians;

  explicit Spectrum(const FieldBatch& batch)
      : coefficient(batch.coefficient.data_ptr<double>()),
        strain_seed(batch.virial_seed.defined()
                        ? batch.virial_seed.data_ptr<double>()
                        : nullptr),
        grad(batch.coefficient_grad.defined()
                 ? batch.coefficient_grad.data_ptr<double>()
                 : nullptr),
        kernel(batch.kernel),
        gaussians(batch.gaussians) {}

  // Every thread of the block participates before any masked modes exit.
  __device__ void load(KernelTerms<double>& terms) const {
    load_kernel_terms(kernel, coefficient, gaussians, terms);
    __syncthreads();
  }

  __device__ double2 weight(const KernelTerms<double>& terms, double u) const {
    double2 result;
    kernel_transform(kernel, terms, gaussians, u, result.x, result.y);
    return result;
  }

  // A virial seed E contracts the negative strain derivative: k' = k E
  // and (1/V)' = tr(E)/V. Phases in fractional coordinates stay constant.
  __device__ double strain(int64_t frame, const double* k, double* dk) const {
    const auto* e = strain_seed ? strain_seed + 9 * frame : nullptr;
#pragma unroll
    for (int b = 0; b < 3; ++b) {
      dk[b] = e ? k[0] * e[b] + k[1] * e[3 + b] + k[2] * e[6 + b] : 0.;
    }
    return e ? e[0] + e[4] + e[8] : 0.;
  }

  // A mode contributes scale * power * Khat(u). In the tangent plane the
  // three factors vary as scale * trace, d_power and Khat'(u) * du.
  template <bool Tangent>
  __device__ void add_weight_grad(const KernelTerms<double>& terms,
                                  double u,
                                  double scale,
                                  double power,
                                  double trace,
                                  double du,
                                  double d_power) const {
    if (!grad) {
      return;
    }
    const double value = scale * (Tangent ? d_power + trace * power : power);
    const double slope = Tangent ? scale * du * power : 0.;
    if (kernel == kLes) {
      // The derivative of Khat with respect to alpha has no Coulomb pole.
      const double t = terms.inv_four_alpha_sq;
      const double derivative = 8. * kPi * t * ::exp(-t * u) / coefficient[0];
      add(grad, derivative * (value - t * slope));
      return;
    }
    // For a rate c = log2(e)/(2 sigma^2), t = sigma^2/2 varies as
    // -t/c. Differentiate (4 pi t)^(3/2) exp(-tu) before applying the
    // amplitude so that a zero-amplitude Gaussian retains its gradient.
    for (int g = 0; g < gaussians; ++g) {
      const double t = terms.half_width_sq[g];
      const double norm = 4. * kPi * t;
      const double basis = norm * sqrt(norm) * ::exp(-t * u);
      const double adjoint = value - t * slope;
      add(grad + g, basis * adjoint);
      add(grad + gaussians + g, coefficient[g] * basis /
                                    coefficient[gaussians + g] *
                                    ((t * u - 1.5) * adjoint + t * slope));
    }
  }

  // The free-space diagonal is (K(0), D, D, D), with D = -K''(0).
  __device__ double2 contact() const {
    return {contact_value(kernel, coefficient, gaussians),
            dipole_contact(kernel, coefficient, gaussians)};
  }

  // Subtract one charge or dipole diagonal from the field and its
  // tangent. The same subtraction sets the sign of the kernel adjoint.
  __device__ void subtract_contact(double2 diagonal,
                                   int component,
                                   int64_t index,
                                   JetView<double> x,
                                   JetView<double> primal,
                                   double& value,
                                   double* tangent,
                                   double& charge,
                                   double& dipole) const {
    const double self = component ? diagonal.y : diagonal.x;
    value -= self * x.v[index];
    if (tangent) {
      *tangent -= self * x.d[index];
    }
    if (primal.v && grad) {
      const double weight =
          tangent ? x.d[index] * primal.v[index] + x.v[index] * primal.d[index]
                  : x.v[index] * primal.v[index];
      (component ? dipole : charge) -= weight;
    }
  }

  // The caller supplies signed adjoints, including the self subtraction.
  __device__ void add_contact_grad(double charge, double dipole) const {
    if (!grad) {
      return;
    }
    if (kernel == kLes) {
      add(grad, (2. / sqrt(kPi)) *
                    (charge + 2. * coefficient[0] * coefficient[0] * dipole));
      return;
    }
    const double slope = (2. * log(2.)) * dipole;
    for (int g = 0; g < gaussians; ++g) {
      add(grad + g, charge + slope * coefficient[gaussians + g]);
      add(grad + gaussians + g, slope * coefficient[g]);
    }
  }

  // Cutoffs and padded slots can leave an arbitrary subset of a warp.
  __device__ static void add(double* target, double contribution) {
    namespace cg = cooperative_groups;
    const auto group = cg::coalesced_threads();
    const double sum = cg::reduce(group, contribution, cg::plus<double>());
    if (group.thread_rank() == 0) {
      atomicAdd(target, sum);
    }
  }
};

}  // namespace deepmd::long_range::training
