// SPDX-License-Identifier: LGPL-3.0-or-later
#include <ATen/ops/zeros.h>
#include <c10/cuda/CUDAException.h>

#include "jet.cuh"
#include "long_range/gpu/nv/readout/vectors.cuh"
#include "sites.h"

namespace deepmd::long_range::training {
namespace {

constexpr int kThreads = 256;

inline int64_t blocks(int64_t n) { return (n + kThreads - 1) / kThreads; }

// Cartesian training features are contiguous (atom, axis, channel) planes.
struct Vectors {
  int channels;
  FeatureTile<const float> value, tangent;

  explicit Vectors(const Jet& x) : channels(x.v.size(2)) {
    const int64_t c = channels;
    value = {0, x.v.size(0),           nullptr,
             0, x.v.data_ptr<float>(), {3 * c, {0, c, 2 * c}, {1.f, 1.f, 1.f}}};
    tangent = value;
    tangent.vectors = x.d.defined() ? x.d.data_ptr<float>() : nullptr;
  }
};

__global__ void project(SiteRows rows,
                        const float* bias,
                        JetView<float> charge,
                        Vectors vectors,
                        JetView<float> weights,
                        JetView<double> state) {
  const int64_t i = (int64_t{blockIdx.x} * blockDim.x + threadIdx.x) / 32;
  if (i >= rows.count) {
    return;
  }
  const int lane = threadIdx.x % 32;
  const int64_t first = 4 * i;
  if (!rows.active(i)) {
    if (lane < 4) {
      state.store(first + lane, {});
    }
    return;
  }
  if (!lane) {
    // The type offset belongs to the single-precision charge readout.
    state.store(
        first, {charge.v[i] + bias[rows.type[i]], charge.d ? charge.d[i] : 0.});
  }
  const int c = vectors.channels;
  const int64_t offset = rows.weighted ? i * c : 0;
  contract_vectors(vectors.value, i, c, weights.v + offset,
                   state.v + first + 1);
  if (state.d) {
    auto* dp = state.d + first + 1;
    contract_vectors(vectors.tangent, i, c, weights.v + offset, dp);
    if (weights.d) {
      double extra[3];
      contract_vectors(vectors.value, i, c, weights.d + offset, extra);
      if (!lane) {
#pragma unroll
        for (int axis = 0; axis < 3; ++axis) {
          dp[axis] += extra[axis];
        }
      }
    }
  }
}

__global__ void project_backward(SiteRows rows,
                                 JetView<double> adjoint,
                                 Vectors vectors,
                                 JetView<float> weights,
                                 JetView<float> charge_grad,
                                 JetView<float> vector_grad,
                                 JetView<float> weight_grad,
                                 double* shared_grad) {
  const int64_t k = int64_t{blockIdx.x} * blockDim.x + threadIdx.x;
  const int c = vectors.channels;
  if (k >= rows.count * c) {
    return;
  }
  const int64_t i = k / c;
  const int j = k % c;
  const bool live = rows.active(i);
  const int64_t first = 4 * i;
  if (!j) {
    charge_grad.store(i, live ? adjoint.load(first) : Dual<double>{});
  }
  const auto w = live ? weights.load(rows.weighted ? k : j) : Dual<double>{};
#pragma unroll
  for (int axis = 0; axis < 3; ++axis) {
    const auto dx = live ? adjoint.load(first + 1 + axis) * w : Dual<double>{};
    vector_grad.store(vectors.value.layout.index(i, axis, j), dx);
  }

  // Only the linear readout shares a coefficient across atoms. Its gradient
  // is unnecessary when the sweep requests only geometry derivatives.
  if (!rows.weighted && !shared_grad) {
    return;
  }
  Dual<double> dw{};
  if (live) {
    const auto* g = adjoint.v + first + 1;
    dw.v = vector_coefficient_gradient(vectors.value, i, j, g);
    if (adjoint.d) {
      dw.d = vector_coefficient_gradient(vectors.tangent, i, j, g) +
             vector_coefficient_gradient(vectors.value, i, j,
                                         adjoint.d + first + 1);
    }
  }
  if (rows.weighted) {
    weight_grad.store(k, dw);
  } else if (live) {
    atomicAdd(shared_grad + j, dw.v);
    if (adjoint.d) {
      atomicAdd(shared_grad + c + j, dw.d);
    }
  }
}

}  // namespace

Jet initial_state(const SourceProjection& sites,
                  const Jet& charge,
                  const Jet& vectors,
                  const Jet& dipole) {
  const SiteRows rows(sites);
  auto state = empty_jet({rows.count, 4}, charge.v.options().dtype(at::kDouble),
                         charge.d.defined());
  if (rows.count) {
    project<<<blocks(rows.count * 32), kThreads, 0, sites.field.stream>>>(
        rows, sites.bias.data_ptr<float>(), charge, Vectors(vectors), dipole,
        state);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return state;
}

void initial_backward(const SourceProjection& sites,
                      const Jet& adjoint,
                      const Jet& vectors,
                      const Jet& dipole,
                      Jet& charge_grad,
                      Jet& vector_grad,
                      Jet& dipole_grad) {
  const SiteRows rows(sites);
  const Vectors input(vectors);
  const bool tangent = adjoint.d.defined();
  charge_grad = empty_jet({rows.count, 1}, vectors.v.options(), tangent);
  vector_grad = empty_like(vectors);
  at::Tensor sum;
  if (sites.weighted) {
    dipole_grad = empty_like(dipole);
  } else if (sites.parameters) {
    sum = at::zeros({tangent ? 2 : 1, input.channels, 1}, adjoint.v.options());
  }
  if (rows.count) {
    project_backward<<<blocks(rows.count * input.channels), kThreads, 0,
                       sites.field.stream>>>(rows, adjoint, input, dipole,
                                             charge_grad, vector_grad,
                                             dipole_grad, output_data(sum));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  if (sum.defined()) {
    const auto grad = sum.to(at::kFloat);
    dipole_grad = {grad[0], tangent ? grad[1] : at::Tensor{}};
  }
}

}  // namespace deepmd::long_range::training
