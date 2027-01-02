// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <vector>

#include "device/nv/long_range/train/electrostatics/field.h"

namespace deepmd::long_range::training {

// Weights follow the fitting network's row-major parameter order.
struct Layer {
  at::Tensor weight, bias, timestep;
  bool residual = false;
};

// A gated hidden layer computes value * tanh(gate) without a residual
// connection or a timestep.
struct Network {
  std::vector<Layer> layers;
  bool gated;
  std::vector<Layer> gradients;
  bool tf32 = false;

  void append_gradients(std::vector<at::Tensor>& out) const;

  // A conditioned first layer reuses its static projection at each step.
  Jet project(const Jet& features) const;
  Jet project_backward(const Jet& features, const Jet& adjoint);

  struct Tape {
    // The forward call determines the dynamic input and the first-layer
    // weight block, independently of which adjoints the caller requests.
    int64_t rows, width;
    bool tangent, conditioned;
    std::vector<Jet> hidden;
    // The affine buffer retains the activated gate and, for a GLU, the
    // value branch. Their directional derivatives suffice for the pullback.
    std::vector<Jet> affine;
  };
  Jet forward(const Jet& input, Tape& tape, const Jet& projection = {}) const;
  Jet backward(const Jet& input,
               const Jet& adjoint,
               const Tape& tape,
               Jet* projection_adjoint = nullptr);

 private:
  void activate(const at::Tensor& bias,
                const at::Tensor& timestep,
                const Jet& residual,
                Jet& affine,
                Jet& output) const;
  void activate_backward(const at::Tensor& timestep,
                         const Jet& affine,
                         const Jet& adjoint,
                         Jet& delta,
                         Jet& folded,
                         at::Tensor& scale_grad,
                         Jet* projection_adjoint) const;
};

// Read the live layer tensors in the same order as the returned gradients.
class NetworkReader {
 public:
  NetworkReader(at::TensorList values,
                at::Device device,
                bool gradients,
                bool tf32)
      : values_(values), device_(device), gradients_(gradients), tf32_(tf32) {}

  at::Tensor take();
  Network read(int64_t input,
               int64_t output,
               int64_t depth,
               bool gated,
               bool bias,
               at::IntArrayRef timesteps = {});
  void finish() const;

 private:
  at::TensorList values_;
  at::Device device_;
  bool gradients_, tf32_;
};

}  // namespace deepmd::long_range::training
