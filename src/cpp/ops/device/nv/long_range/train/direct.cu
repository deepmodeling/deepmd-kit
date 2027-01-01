// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Each row of the pair graph is an unordered pair. Its two responses share
// one radial expansion across all applications on the same geometry.

#include <c10/cuda/CUDAException.h>

#include <utility>

#include "device/nv/long_range/direct/multipole_direct.cuh"
#include "device/nv/long_range/response.h"
#include "jet.cuh"

namespace deepmd::long_range::training {
namespace {

constexpr int kThreads = 128;
constexpr unsigned kFullWarp = 0xffffffffu;

struct Pairs {
  int64_t count;
  const int64_t *index, *frame;
  const double *vector, *coefficient;
  const bool *mask, *nodes;
  int gaussians;

  __device__ bool endpoints(int64_t row, int64_t& i, int64_t& j) const {
    if (row >= count || !mask[row]) {
      return false;
    }
    i = index[row];
    j = index[count + row];
    return nodes[i] && nodes[j];
  }
};

__device__ double norm2(const double* r) {
  return r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
}

template <int Kernel>
__global__ void prepare(Pairs pairs, Radial* radial) {
  __shared__ Gaussian terms[Kernel == kSog ? kMaxGaussians : 1];
  const double alpha =
      stage_kernel<Kernel>(pairs.coefficient, pairs.gaussians, terms);
  const int64_t row = int64_t{blockIdx.x} * blockDim.x + threadIdx.x;
  int64_t i, j;
  if (pairs.endpoints(row, i, j)) {
    const double r2 = norm2(pairs.vector + 3 * row);
    radial[row] = evaluate<Kernel>(r2, alpha, terms, pairs.gaussians);
  }
}

struct Moments {
  const Source *v, *d;
};

struct Gradients {
  const double *force_seed, *virial_seed;
  double *force, *virial, *coefficient;
};

struct Direction {
  double dr[3];
  double dot;
};

// Force and virial are the negative coordinate and strain derivatives.
// The directional derivative of the m-th radial coefficient is therefore
// (r.dr) times the next coefficient in the expansion.
__device__ Direction direction(
    const Gradients& g, int64_t i, int64_t j, int64_t frame, const double* r) {
  Direction t{};
#pragma unroll
  for (int a = 0; a < 3; ++a) {
    if (g.force_seed) {
      t.dr[a] = g.force_seed[3 * j + a] - g.force_seed[3 * i + a];
    }
    if (g.virial_seed) {
#pragma unroll
      for (int b = 0; b < 3; ++b) {
        t.dr[a] -= g.virial_seed[9 * frame + 3 * a + b] * r[b];
      }
    }
    t.dot += t.dr[a] * r[a];
  }
  return t;
}

// Consecutive graph rows often have a common first endpoint or frame.
// Reduce in registers whenever the full warp targets a single address.
__device__ bool uniform(int64_t index) {
  const auto first = __shfl_sync(kFullWarp, index, 0);
  return __all_sync(kFullWarp, first == index);
}

__device__ void accumulate(double* out, double value, bool reduce) {
  if (reduce) {
#pragma unroll
    for (int delta = 16; delta; delta /= 2) {
      value += __shfl_down_sync(kFullWarp, value, delta);
    }
    if (threadIdx.x % 32 != 0) {
      return;
    }
  }
  atomicAdd(out, value);
}

__device__ void scatter(double* out, const Source& x, bool reduce) {
  accumulate(out, x.q, reduce);
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    accumulate(out + 1 + k, x.p[k], reduce);
  }
}

template <int Sign, bool Tangent>
__device__ void response(const Moments& x,
                         int64_t sender,
                         int64_t receiver,
                         const Radial& h,
                         const double* r,
                         const Direction& t,
                         double* out,
                         double* dout,
                         bool reduce) {
  const Source v = x.v[sender];
  const Projection<Sign> y(v, h, r);
  Source field{};
  y.accumulate(v, h, r, field.q, field.p);
  scatter(out + 4 * receiver, field, reduce);
  if constexpr (Tangent) {
    const Source d = x.d[sender];
    const double dv = d.project(r) + v.project(t.dr);
    const double dw =
        Sign * h.a * d.q - h.c * dv + t.dot * (Sign * h.c * v.q - h.b * y.v);
    Source dy;
    dy.q = h.k * d.q - Sign * h.a * dv + Sign * t.dot * y.weight;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      dy.p[k] =
          dw * r[k] + y.weight * t.dr[k] - h.a * d.p[k] - t.dot * h.c * v.p[k];
    }
    scatter(dout + 4 * receiver, dy, reduce);
  }
}

// For an oriented bilinear term x_i.A_ij.y_j, weights are derivatives
// with respect to (K, a, c, b). In the tangent plane, differentiating
// the radial factors shifts their weights by one slot.
template <bool Tangent>
__device__ void contract(Moments x,
                         Moments y,
                         int64_t i,
                         int64_t j,
                         const double* r,
                         const Direction& t,
                         Radial& weights) {
  const Source left = x.v[i];
  const Source right = y.v[j];
  const double u = left.project(r);
  const double v = right.project(r);
  const double k = left.q * right.q;
  const double a = right.q * u - left.q * v - left.project(right.p);
  const double c = -u * v;
  if constexpr (Tangent) {
    const Source dl = x.d[i];
    const Source dr = y.d[j];
    const double du = dl.project(r) + left.project(t.dr);
    const double dv = dr.project(r) + right.project(t.dr);
    weights.k += dl.q * right.q + left.q * dr.q;
    weights.a += dr.q * u + right.q * du - dl.q * v - left.q * dv -
                 dl.project(right.p) - left.project(dr.p) + t.dot * k;
    weights.c += -du * v - u * dv + t.dot * a;
    weights.b += t.dot * c;
  } else {
    weights.k += k;
    weights.a += a;
    weights.c += c;
  }
}

// The alpha derivative of erf(alpha r)/r and each SOG basis function
// are Gaussians. For exp(f r^2/2), the radial factors are successive
// powers of f times the Gaussian. Differentiating the polynomial also
// accounts for the dependence of the dipole terms on the SOG rate.
__device__ void coefficients(
    const Pairs& pairs, double r2, const Radial& w, double* grad, bool full) {
  const auto polynomial = [&](double f) {
    return w.k + f * (w.a + f * (w.c + f * w.b));
  };
  const double* coeff = pairs.coefficient;
  if (!pairs.gaussians) {
    const double alpha2 = coeff[0] * coeff[0];
    const double f = -2.0 * alpha2;
    const double p = polynomial(f);
    accumulate(grad, kTwoOverSqrtPi * ::exp(-alpha2 * r2) * p, full);
    return;
  }
  for (int k = 0; k < pairs.gaussians; ++k) {
    const double rate = coeff[pairs.gaussians + k];
    const double f = -2.0 * log(2.0) * rate;
    const double g = gaussian_power(-rate * r2);
    const double p = polynomial(f);
    const double dp = w.a + f * (2.0 * w.c + 3.0 * f * w.b);
    accumulate(grad + k, g * p, full);
    accumulate(grad + pairs.gaussians + k,
               -log(2.0) * coeff[k] * g * (r2 * p + 2.0 * dp), full);
  }
}

template <bool Tangent, bool Reverse>
__global__ void apply_pairs(Pairs pairs,
                            const Radial* radial,
                            Moments x,
                            Moments primal,
                            Gradients g,
                            double* out,
                            double* dout) {
  const int64_t row = int64_t{blockIdx.x} * blockDim.x + threadIdx.x;
  int64_t i, j;
  const bool valid = pairs.endpoints(row, i, j);
  const bool full = __all_sync(kFullWarp, valid);
  if (!valid) {
    return;
  }
  const bool same_i = full && uniform(i);
  const double* r = pairs.vector + 3 * row;
  const Radial h = radial[row];
  Direction t{};
  if constexpr (Tangent) {
    t = direction(g, i, j, pairs.frame[i], r);
  }
  response<1, Tangent>(x, j, i, h, r, t, out, dout, same_i);
  response<-1, Tangent>(x, i, j, h, r, t, out, dout, false);
  if constexpr (Reverse) {
    // A_ji = A_ij^T. Swap the operands in the second term so both
    // contractions differentiate the same displacement r_i - r_j.
    if (g.force || g.virial) {
      double radial_grad = 0.0;
      double gradient[3] = {};
      const Source right = primal.v[j];
      const Projection<1> p(right, h, r), q(x.v[j], h, r);
      derivative(x.v[i], right, h, r, p, radial_grad, gradient);
      derivative(primal.v[i], x.v[j], h, r, q, radial_grad, gradient);
      const int64_t frame = pairs.frame[i];
      const bool same_frame = g.virial && full && uniform(frame);
#pragma unroll
      for (int a = 0; a < 3; ++a) {
        const double f = -gradient[a] - radial_grad * r[a];
        if (g.force) {
          accumulate(g.force + 3 * i + a, f, same_i);
          atomicAdd(g.force + 3 * j + a, -f);
        }
        if (g.virial) {
#pragma unroll
          for (int b = 0; b < 3; ++b) {
            accumulate(g.virial + 9 * frame + 3 * a + b, f * r[b], same_frame);
          }
        }
      }
    }
    if (g.coefficient) {
      Radial weights{};
      contract<Tangent>(x, primal, i, j, r, t, weights);
      contract<Tangent>(primal, x, i, j, r, t, weights);
      coefficients(pairs, norm2(r), weights, g.coefficient, full);
    }
  }
}

Moments moments(JetView<double> x) {
  return {reinterpret_cast<const Source*>(x.v),
          reinterpret_cast<const Source*>(x.d)};
}

class DirectField final : public Field {
 public:
  DirectField(const FieldBatch& b, std::unique_ptr<Field> lattice)
      : batch_(b),
        lattice_(std::move(lattice)),
        pairs_{b.pair_mask.numel(),         b.pair_index.data_ptr<int64_t>(),
               b.frame.data_ptr<int64_t>(), output_data(b.pair_vector),
               output_data(b.coefficient),  b.pair_mask.data_ptr<bool>(),
               b.mask.data_ptr<bool>(),     b.gaussians},
        blocks_((pairs_.count + kThreads - 1) / kThreads) {
    if (!blocks_) {
      return;
    }
    radial_ = at::empty({pairs_.count, 4}, b.coefficient.options());
    auto* table = reinterpret_cast<Radial*>(output_data(radial_));
    if (b.kernel == kLes) {
      prepare<kLes><<<blocks_, kThreads, 0, b.stream>>>(pairs_, table);
    } else {
      prepare<kSog><<<blocks_, kThreads, 0, b.stream>>>(pairs_, table);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  Jet apply(const Jet& x, const Jet* primal) override {
    // A lattice solve initializes every response row. Direct pairs add
    // both endpoint contributions to that same buffer on the field stream.
    if (!lattice_) {
      batch_.check_sources(x, primal);
    }
    auto y = lattice_ ? lattice_->apply(x, primal) : zeros_like(x);
    if (blocks_) {
      if (x.d.defined()) {
        launch<true>(x, primal, y);
      } else {
        launch<false>(x, primal, y);
      }
    }
    return y;
  }

 private:
  template <bool Tangent>
  void launch(const Jet& x, const Jet* primal, JetView<double> y) const {
    const Gradients g{output_data(batch_.force_seed),
                      output_data(batch_.virial_seed),
                      output_data(batch_.force), output_data(batch_.virial),
                      output_data(batch_.coefficient_grad)};
    const auto* table = reinterpret_cast<const Radial*>(output_data(radial_));
    if (primal && (g.force || g.virial || g.coefficient)) {
      apply_pairs<Tangent, true><<<blocks_, kThreads, 0, batch_.stream>>>(
          pairs_, table, moments(x), moments(*primal), g, y.v, y.d);
    } else {
      apply_pairs<Tangent, false><<<blocks_, kThreads, 0, batch_.stream>>>(
          pairs_, table, moments(x), {}, g, y.v, y.d);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  const FieldBatch& batch_;
  std::unique_ptr<Field> lattice_;
  Pairs pairs_;
  int64_t blocks_;
  at::Tensor radial_;
};

}  // namespace

std::unique_ptr<Field> direct_field(const FieldBatch& batch,
                                    std::unique_ptr<Field> lattice) {
  return std::make_unique<DirectField>(batch, std::move(lattice));
}

}  // namespace deepmd::long_range::training
