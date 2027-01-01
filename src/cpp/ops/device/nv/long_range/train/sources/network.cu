// SPDX-License-Identifier: LGPL-3.0-or-later
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>

#include "device/nv/long_range/train/electrostatics/jet.cuh"
#include "network.h"

namespace deepmd::long_range::training {
namespace {

using View = JetView<float, float>;
constexpr int kThreads = 256;

// Each thread owns one output and both branches of its gate. The affine
// product becomes the activation tape in place, including the tangent.
template <bool Gated>
__global__ void activate_kernel(int64_t count,
                                int width,
                                int skip,
                                const float* bias,
                                const float* timestep,
                                View residual,
                                View affine,
                                View output) {
  const int64_t i = int64_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i >= count) {
    return;
  }
  const int c = i % width;
  const int64_t j = Gated ? 2 * i - c : i;
  const int offset = Gated ? width : 0;
  const auto gate =
      tanh(affine.load(j + offset) + (bias ? bias[c + offset] : 0.f));
  affine.store(j + offset, gate);
  auto y = gate;
  if constexpr (Gated) {
    const auto value = affine.load(j) + (bias ? bias[c] : 0.f);
    affine.store(j, value);
    y *= value;
  } else {
    if (output.v == affine.v) {
      return;
    }
    if (timestep) {
      y *= timestep[c];
    }
    if (skip == width) {
      y += residual.load(i);
    } else if (skip) {
      y += residual.load((i - c) / 2 + (c < skip ? c : c - skip));
    }
  }
  output.store(i, y);
}

template <bool Gated>
__global__ void backward_kernel(int64_t count,
                                int width,
                                const float* timestep,
                                View affine,
                                View adjoint,
                                View delta,
                                View folded,
                                View projection,
                                float* scale_grad) {
  const int64_t i = int64_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i >= count) {
    return;
  }
  const int c = i % width;
  const int64_t j = Gated ? 2 * i - c : i;
  const int offset = Gated ? width : 0;
  const auto gate = affine.load(j + offset);
  auto g = adjoint.load(i);
  if constexpr (Gated) {
    const auto value_grad = g * gate;
    delta.store(j, value_grad);
    if (projection.v) {
      projection.add(j, value_grad);
    }
    g *= affine.load(j);
  } else {
    // A doubled residual maps both output halves to the same input row.
    if (folded.v && c < width / 2) {
      folded.store((i + c) / 2, g + adjoint.load(i + width / 2));
    }
    if (scale_grad) {
      const auto scale = g * gate;
      scale_grad[i] = adjoint.d ? scale.d : scale.v;
    }
    if (timestep) {
      g *= timestep[c];
    }
  }
  const auto gate_grad = g * (1.f - gate * gate);
  delta.store(j + offset, gate_grad);
  if (projection.v) {
    projection.add(j + offset, gate_grad);
  }
}

const float* data(const at::Tensor& x) {
  return x.defined() ? x.data_ptr<float>() : nullptr;
}

}  // namespace

void Network::activate(const at::Tensor& bias,
                       const at::Tensor& timestep,
                       const Jet& residual,
                       Jet& affine,
                       Jet& output) const {
  const auto count = output.v.numel();
  if (count) {
    const auto kernel = gated ? activate_kernel<true> : activate_kernel<false>;
    kernel<<<(count + kThreads - 1) / kThreads, kThreads, 0,
             c10::cuda::getCurrentCUDAStream()>>>(
        count, output.v.size(1), residual.v.defined() ? residual.v.size(1) : 0,
        data(bias), data(timestep), residual, affine, output);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

void Network::activate_backward(const at::Tensor& timestep,
                                const Jet& affine,
                                const Jet& adjoint,
                                Jet& delta,
                                Jet& folded,
                                at::Tensor& scale_grad,
                                Jet* projection_adjoint) const {
  const auto count = adjoint.v.numel();
  if (count) {
    const auto kernel = gated ? backward_kernel<true> : backward_kernel<false>;
    kernel<<<(count + kThreads - 1) / kThreads, kThreads, 0,
             c10::cuda::getCurrentCUDAStream()>>>(
        count, adjoint.v.size(1), data(timestep), affine, adjoint, delta,
        folded, projection_adjoint ? *projection_adjoint : Jet{},
        scale_grad.defined() ? scale_grad.data_ptr<float>() : nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  // The first step transfers ownership of its derivative buffer. Later
  // steps add their contributions while producing the current derivative.
  if (projection_adjoint && !projection_adjoint->v.defined()) {
    *projection_adjoint = delta;
  }
}

}  // namespace deepmd::long_range::training
