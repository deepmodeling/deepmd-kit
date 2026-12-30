// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Explicit reciprocal lattice sums for Cartesian charges and dipoles.
// The two transforms stream the phases in opposite orders. Each pass
// uses a single phase for all operands and their directional derivatives.

#include <c10/cuda/CUDAException.h>

#include <algorithm>
#include <cstdint>
#include <memory>

#include "jet.cuh"
#include "long_range/gpu/nv/multipole.cuh"
#include "spectrum.cuh"

namespace deepmd::long_range::training {
namespace {

constexpr int kThreads = 128;
constexpr int kWarps = kThreads / pme::kWarp;

struct Lattice {
  const double* coord;
  const double* wave;
  const double* volume;
  const double* force_seed;
  const int64_t* slot;
  const bool* mask;
  const bool* wave_mask;
  int64_t nodes, slots, modes, frames;

  explicit Lattice(const FieldBatch& b)
      : coord(output_data(b.coord)),
        wave(output_data(b.wave)),
        volume(output_data(b.volume)),
        force_seed(output_data(b.force_seed)),
        slot(b.slot.data_ptr<int64_t>()),
        mask(b.mask.data_ptr<bool>()),
        wave_mask(b.wave_mask.data_ptr<bool>()),
        nodes(b.mask.numel()),
        slots(b.slot.size(1)),
        modes(b.wave.size(1) * b.wave.size(2)),
        frames(b.slot.size(0)) {}

  __device__ int64_t node(int64_t i) const {
    const int64_t n = slot[i];
    return n >= 0 && n < nodes && mask[n] ? n : -1;
  }
};

__device__ double dot(const double* a, const double* b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

__device__ double product(double2 a, double2 b) {
  return a.x * b.x + a.y * b.y;
}

// The contact diagonal follows the mode weights. It remains present for a
// periodic frame with every wave vector masked by the cutoff.
__global__ void prepare(Lattice grid, Spectrum spec, double2* weights) {
  __shared__ pme::KernelTerms<double> terms;
  spec.load(terms);
  const int64_t m = int64_t{blockIdx.x} * blockDim.x + threadIdx.x;
  const int64_t count = grid.modes * grid.frames;
  if (m == count) {
    weights[m] = spec.contact();
  } else if (m < count && grid.wave_mask[m]) {
    const auto* k = grid.wave + 3 * m;
    const double2 w = spec.weight(terms, dot(k, k));
    const double scale = 1. / grid.volume[m / grid.modes];
    weights[m] = {scale * w.x, scale * w.y};
  }
}

// An operand occupies one or two planes of the structure factor. On a
// reverse pass the primal occupies the next planes in the same order.
struct Operand : JetView<double> {
  using JetView<double>::JetView;

  // rho = sum_n (q + i k.p) exp(i phi). The tangent differentiates the
  // Cartesian projection as well as the phase and both source components.
  template <bool Dual>
  __device__ void deposit(int64_t n,
                          const double* k,
                          const double* dk,
                          double c,
                          double s,
                          double dphi,
                          double2* rho) const {
    const double* x = v + 4 * n;
    const double kp = dot(k, x + 1);
    const double re = c * x[0] - s * kp;
    const double im = s * x[0] + c * kp;
    rho[0].x += re;
    rho[0].y += im;
    if constexpr (Dual) {
      const double* dx = d + 4 * n;
      const double dkp = dot(k, dx + 1) + dot(dk, x + 1);
      rho[1].x += c * dx[0] - s * dkp - dphi * im;
      rho[1].y += s * dx[0] + c * dkp + dphi * re;
    }
  }
};

// One warp reduces the nodes in the slot row of one mode. Both a fixed
// grid with holes and a ragged grid can have padded modes anywhere.
template <bool Dual, bool Reverse>
__global__ void structure_factors(
    Lattice grid, Spectrum spec, Operand x, Operand primal, double2* density) {
  const int64_t m = int64_t{blockIdx.x} * kWarps + threadIdx.x / pme::kWarp;
  const int lane = threadIdx.x % pme::kWarp;
  const int64_t count = grid.modes * grid.frames;
  if (m >= count || !grid.wave_mask[m]) {
    return;
  }
  const int64_t f = m / grid.modes;
  const double* k = grid.wave + 3 * m;
  double dk[3];
  if constexpr (Dual) {
    spec.strain(f, k, dk);
  }
  constexpr int planes = Dual ? 2 : 1;
  double2 rho[Reverse ? 2 * planes : planes] = {};
  for (int64_t i = lane; i < grid.slots; i += pme::kWarp) {
    const int64_t n = grid.node(f * grid.slots + i);
    if (n < 0) {
      continue;
    }
    double s, c;
    sincos(dot(k, grid.coord + 3 * n), &s, &c);
    const double dphi =
        Dual && grid.force_seed ? -dot(k, grid.force_seed + 3 * n) : 0.;
    x.deposit<Dual>(n, k, dk, c, s, dphi, rho);
    if constexpr (Reverse) {
      primal.deposit<Dual>(n, k, dk, c, s, dphi, rho + planes);
    }
  }
#pragma unroll
  for (int j = 0; j < (Reverse ? 2 * planes : planes); ++j) {
    const double2 sum = {pme::warp_sum(rho[j].x), pme::warp_sum(rho[j].y)};
    if (lane == 0) {
      density[m + count * j] = sum;
    }
  }
}

// A block belongs to one frame so that all active lanes share the same
// virial destination. The stress of the Cartesian projections is accounted
// for at the nodes, using the fields before self subtraction.
template <bool Dual, bool Reverse>
__global__ void propagate(Lattice grid,
                          Spectrum spec,
                          const double2* weights,
                          double2* density,
                          double* virial) {
  __shared__ pme::KernelTerms<double> terms;
  if (Reverse && spec.grad) {
    spec.load(terms);
  }
  const int64_t f = blockIdx.x % grid.frames;
  const int64_t i = (blockIdx.x / grid.frames) * blockDim.x + threadIdx.x;
  const int64_t m = f * grid.modes + i;
  if (i >= grid.modes || !grid.wave_mask[m]) {
    return;
  }
  const int64_t count = grid.modes * grid.frames;
  const auto* k = grid.wave + 3 * m;
  const auto w = weights[m];
  const auto rho = density[m];
  double du = 0., trace = 0.;
  if constexpr (Dual) {
    double dk[3];
    trace = spec.strain(f, k, dk);
    du = 2. * dot(k, dk);
  }
  if constexpr (Reverse) {
    constexpr int planes = Dual ? 2 : 1;
    auto* other = density + m + planes * count;
    const double power = product(rho, *other);
    if (virial) {
#pragma unroll
      for (int a = 0; a < 3; ++a) {
#pragma unroll
        for (int b = 0; b < 3; ++b) {
          const double dw = (a == b ? w.x : 0.) + 2. * w.y * k[a] * k[b];
          Spectrum::add(virial + 9 * f + 3 * a + b, power * dw);
        }
      }
    }
    if (spec.grad) {
      double d_power = 0.;
      if constexpr (Dual) {
        d_power =
            product(density[m + count], *other) + product(rho, other[count]);
      }
      spec.add_weight_grad<Dual>(terms, dot(k, k), 1. / grid.volume[f], power,
                                 trace, du, d_power);
    }
    *other = {w.x * other->x, w.x * other->y};
  }
  if constexpr (Dual) {
    auto& d = density[m + count];
    const double dw = trace * w.x + du * w.y;
    d = {w.x * d.x + dw * rho.x, w.x * d.y + dw * rho.y};
  }
  density[m] = {w.x * rho.x, w.x * rho.y};
}

__device__ double2 reconstruct(double2 z, double c, double s) {
  return {c * z.x + s * z.y, c * z.y - s * z.x};
}

// A warp sums a slice of the modes for one node. Only the response of x
// needs a tangent. The primal response supplies the other side of the
// bilinear force and the dipole projection part of the virial.
template <bool Dual, bool Geometry>
struct Response {
  static constexpr int primal = Dual ? 8 : 4;
  static constexpr int force = primal + 3;
  static constexpr int width = Geometry ? force + 3 : primal;
  double values[width];
};

template <bool Dual, bool Geometry>
__global__ void interpolate(Lattice grid,
                            Spectrum spec,
                            Operand x,
                            Operand primal,
                            const double2* density,
                            Response<Dual, Geometry>* partial) {
  using Row = Response<Dual, Geometry>;
  const int64_t i = int64_t{blockIdx.x} * kWarps + threadIdx.x / pme::kWarp;
  const int lane = threadIdx.x % pme::kWarp;
  if (i >= grid.frames * grid.slots) {
    return;
  }
  const int64_t n = grid.node(i);
  if (n < 0) {
    return;
  }
  const int64_t f = i / grid.slots;
  const int64_t count = grid.frames * grid.modes;
  Row row{};
  for (int64_t j = blockIdx.y * pme::kWarp + lane; j < grid.modes;
       j += gridDim.y * pme::kWarp) {
    const int64_t m = f * grid.modes + j;
    if (!grid.wave_mask[m]) {
      continue;
    }
    const double* k = grid.wave + 3 * m;
    double c, s;
    sincos(dot(k, grid.coord + 3 * n), &s, &c);
    const auto z = reconstruct(density[m], c, s);
    row.values[0] += z.x;
#pragma unroll
    for (int a = 0; a < 3; ++a) {
      row.values[1 + a] += k[a] * z.y;
    }
    if constexpr (Dual) {
      double dk[3];
      spec.strain(f, k, dk);
      const double dphi =
          grid.force_seed ? -dot(k, grid.force_seed + 3 * n) : 0.;
      const auto dz = reconstruct(density[m + count], c, s);
      row.values[4] += dz.x + dphi * z.y;
#pragma unroll
      for (int a = 0; a < 3; ++a) {
        row.values[5 + a] += k[a] * (dz.y - dphi * z.x) + dk[a] * z.y;
      }
    }
    if constexpr (Geometry) {
      const double* left = x.v + 4 * n;
      const double* right = primal.v + 4 * n;
      const auto p = reconstruct(density[m + (Dual ? 2 : 1) * count], c, s);
      // The phase derivative of q Re(z) + (k.p) Im(z) with
      // z = exp(-i phi) V is q Im(z) - (k.p) Re(z).
      const double force = dot(k, left + 1) * p.x - left[0] * p.y +
                           dot(k, right + 1) * z.x - right[0] * z.y;
#pragma unroll
      for (int a = 0; a < 3; ++a) {
        row.values[Row::primal + a] += k[a] * p.y;
        row.values[Row::force + a] += k[a] * force;
      }
    }
  }
#pragma unroll
  for (int a = 0; a < Row::width; ++a) {
    row.values[a] = pme::warp_sum(row.values[a]);
  }
  if (lane == 0) {
    partial[n * gridDim.y + blockIdx.y] = row;
  }
}

template <bool Dual, bool Geometry>
__global__ void collect(Lattice grid,
                        Spectrum spec,
                        Operand x,
                        Operand primal,
                        const double2* weights,
                        const Response<Dual, Geometry>* partial,
                        int slices,
                        double* result,
                        double* tangent,
                        double* force,
                        double* virial) {
  using Row = Response<Dual, Geometry>;
  const int64_t i = int64_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i >= grid.frames * grid.slots) {
    return;
  }
  const int64_t n = grid.node(i);
  if (n < 0) {
    return;
  }
  Row row{};
  for (int s = 0; s < slices; ++s) {
#pragma unroll
    for (int a = 0; a < Row::width; ++a) {
      row.values[a] += partial[n * slices + s].values[a];
    }
  }
  const int64_t base = 4 * n;
  if constexpr (Geometry) {
    const int64_t f = i / grid.slots;
#pragma unroll
    for (int a = 0; a < 3; ++a) {
      if (force) {
        force[3 * n + a] += row.values[Row::force + a];
      }
      if (virial) {
#pragma unroll
        for (int b = 0; b < 3; ++b) {
          atomicAdd(virial + 9 * f + 3 * a + b,
                    row.values[1 + a] * primal.v[base + 1 + b] +
                        row.values[Row::primal + a] * x.v[base + 1 + b]);
        }
      }
    }
  }
  const double2 contact = weights[grid.frames * grid.modes];
  double charge = 0., dipole = 0.;
#pragma unroll
  for (int a = 0; a < 4; ++a) {
    const int64_t j = base + a;
    const double diag = a == 0 ? contact.x : contact.y;
    result[j] = row.values[a] - diag * x.v[j];
    if constexpr (Dual) {
      tangent[j] = row.values[4 + a] - diag * x.d[j];
    }
    if (primal.v && spec.grad) {
      const double term = Dual ? x.d[j] * primal.v[j] + x.v[j] * primal.d[j]
                               : x.v[j] * primal.v[j];
      (a == 0 ? charge : dipole) -= term;
    }
  }
  if (primal.v) {
    spec.add_contact_grad(charge, dipole);
  }
}

class ReciprocalField final : public Field {
 public:
  explicit ReciprocalField(const FieldBatch& batch)
      : batch_(batch),
        grid_(batch),
        spec_(batch),
        count_(grid_.frames * grid_.modes),
        weights_(at::empty({count_ + 1, 2}, batch.wave.options())) {
    prepare<<<count_ / kThreads + 1, kThreads, 0, batch.stream>>>(grid_, spec_,
                                                                  weights());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  Jet apply(const Jet& x, const Jet* primal) override {
    auto result = zeros_like(x);
    if (!x.v.numel() || !grid_.slots || !grid_.frames) {
      return result;
    }
    const bool reverse = primal && (batch_.force.defined() ||
                                    batch_.virial.defined() || spec_.grad);
    if (x.d.defined()) {
      if (reverse) {
        evaluate<true, true>(x, primal, result);
      } else {
        evaluate<true, false>(x, nullptr, result);
      }
    } else if (reverse) {
      evaluate<false, true>(x, primal, result);
    } else {
      evaluate<false, false>(x, nullptr, result);
    }
    return result;
  }

 private:
  double2* weights() const {
    return reinterpret_cast<double2*>(output_data(weights_));
  }

  template <bool Dual, bool Reverse>
  void evaluate(const Jet& x, const Jet* primal, Jet& result) const {
    constexpr int planes = (Dual ? 2 : 1) * (Reverse ? 2 : 1);
    auto buffer = at::empty({planes, count_, 2}, x.v.options());
    auto* density = reinterpret_cast<double2*>(output_data(buffer));
    const auto stream = batch_.stream;
    const Operand left(x), right(primal);
    if (count_) {
      structure_factors<Dual, Reverse>
          <<<(count_ + kWarps - 1) / kWarps, kThreads, 0, stream>>>(
              grid_, spec_, left, right, density);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      const auto blocks = (grid_.modes + kThreads - 1) / kThreads;
      propagate<Dual, Reverse><<<blocks * grid_.frames, kThreads, 0, stream>>>(
          grid_, spec_, weights(), density, output_data(batch_.virial));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    if (Reverse && (batch_.force.defined() || batch_.virial.defined())) {
      reconstruct_nodes<Dual, true>(left, right, density, result);
    } else {
      reconstruct_nodes<Dual, false>(left, right, density, result);
    }
  }

  template <bool Dual, bool Geometry>
  void reconstruct_nodes(Operand x,
                         Operand primal,
                         const double2* density,
                         Jet& result) const {
    using Row = Response<Dual, Geometry>;
    // Split long sums over a small number of nodes to expose independent
    // warps. Storage stays bounded by the larger of N and the warp budget.
    const int64_t nodes = result.v.size(0);
    const int64_t slots = grid_.frames * grid_.slots;
    constexpr int64_t max_slices = 64;
    const int slices = std::max<int64_t>(
        1, std::min({max_slices, (grid_.modes + 63) / 64, 2048 / nodes}));
    auto buffer = at::empty({nodes, slices, Row::width}, result.v.options());
    auto* partial = reinterpret_cast<Row*>(output_data(buffer));
    const dim3 blocks((slots + kWarps - 1) / kWarps, slices);
    interpolate<Dual, Geometry><<<blocks, kThreads, 0, batch_.stream>>>(
        grid_, spec_, x, primal, density, partial);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    collect<Dual, Geometry>
        <<<(slots + kThreads - 1) / kThreads, kThreads, 0, batch_.stream>>>(
            grid_, spec_, x, primal, weights(), partial, slices,
            output_data(result.v), output_data(result.d),
            output_data(batch_.force), output_data(batch_.virial));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  const FieldBatch& batch_;
  const Lattice grid_;
  const Spectrum spec_;
  const int64_t count_;
  at::Tensor weights_;
};

}  // namespace

std::unique_ptr<Field> reciprocal_field(const FieldBatch& batch) {
  return std::make_unique<ReciprocalField>(batch);
}

}  // namespace deepmd::long_range::training
