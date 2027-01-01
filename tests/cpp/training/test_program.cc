// SPDX-License-Identifier: LGPL-3.0-or-later
#include <ATen/ATen.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <c10/cuda/CUDAFunctions.h>
#include <torch/library.h>

#include "device/nv/train/traversal/program.cuh"
#include "device/nv/train/traversal/registration.h"

namespace {
using deepmd::training::Program;
using Tensors = std::vector<at::Tensor>;

// One directed edge per destination gives E = 2 w (x1 - x0)^2.
void build(Program& program) {
  auto x = program.slice(program.edge, 0, 1);
  program.output = program.mul(program.mul(x, x), program.weight());
}

void call(const char* name, std::vector<c10::IValue>& stack) {
  c10::Dispatcher::singleton().findSchemaOrThrow(name, "").callBoxed(&stack);
}
}  // namespace

int main() {
  if (!c10::cuda::device_count()) {
    return 77;
  }
  torch::Library library(torch::Library::DEF, "deepmd_train", std::nullopt,
                         __FILE__, __LINE__);
  deepmd::training::register_model(library, build);
  const auto options = at::TensorOptions().device(at::kCUDA);
  const auto indices = options.dtype(at::kLong);
  const auto real = options.dtype(at::kDouble);
  auto vector = at::zeros({2, 3}, real);
  vector[0][0].fill_(2);
  vector[1][0].fill_(-2);
  const auto weight = at::ones({1, 1}, options);
  Tensors data{at::zeros({2}, indices),
               at::zeros({2}, indices),
               at::full({1}, 2, indices),
               vector,
               at::ones({2}, options),
               at::empty({0}, options),
               at::tensor({1, 0, 0, 1}, indices).view({2, 2}),
               at::ones({2}, options.dtype(at::kBool))};
  const std::vector<int64_t> config{1, 1, 0, 0, 0, 0, 1, 0};
  const std::vector<double> constants{4., 0.};
  auto forward = [&](double expected) {
    std::vector<c10::IValue> stack{
        data, Tensors{weight}, Tensors{}, config, constants, true, false};
    call("deepmd_train::energy_force_fwd", stack);
    TORCH_CHECK(stack[0].toTensor().sum().item<double>() == expected);
    TORCH_CHECK(at::equal(stack[1].toTensor(), vector * (expected / 2)));
    return stack;
  };
  auto output = forward(8.);
  auto seed = at::zeros_like(vector);
  seed[1][0].fill_(1);
  // L = E/2 + F1,x has dL/dw = 4 - 8 for this geometry.
  std::vector<c10::IValue> pullback{Tensors(data.begin(), data.begin() + 6),
                                    Tensors{weight},
                                    Tensors{},
                                    config,
                                    constants,
                                    false,
                                    std::vector<int64_t>{1},
                                    output[4],
                                    output[5],
                                    at::full({2, 1}, 0.5, options),
                                    seed,
                                    {},
                                    {}};
  call("deepmd_train::energy_force_bwd", pullback);
  const auto gradient = pullback[0].toTensorVector().at(0);
  TORCH_CHECK(gradient.item<float>() == -4.f);
  weight.add_(gradient, -0.125);
  forward(12.);
}
