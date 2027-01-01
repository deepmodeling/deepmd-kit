// SPDX-License-Identifier: LGPL-3.0-or-later
#include "network.h"

#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>

#include <limits>
#include <utility>

#include "device/nv/math/linear/cublaslt_train.h"

namespace deepmd::long_range::training {
namespace {

using at::Tensor;

using deepmd::training::lt::Product;

// Stack forward planes as [x; dx] and reverse planes as [dg; g]. Both the
// input pullback and the mixed weight gradient are then single products:
// [dg; g] W^T and [x; dx]^T [dg; g]. External planes can be independent.
Jet matrix(const Jet& x, int64_t width, bool reverse) {
  const auto rows = x.v.size(0);
  if (!x.d.defined()) {
    return {at::empty({rows, width}, x.v.options()), {}};
  }
  auto both = at::empty({2 * rows, width}, x.v.options());
  return {both.narrow(0, reverse ? rows : 0, rows),
          both.narrow(0, reverse ? 0 : rows, rows)};
}

Tensor stacked(const Jet& x, bool reverse) {
  if (!x.d.defined()) {
    return x.v;
  }
  const auto& first = reverse ? x.d : x.v;
  const auto& second = reverse ? x.v : x.d;
  if (!first.is_alias_of(second) ||
      first.storage_offset() + first.numel() != second.storage_offset()) {
    return {};
  }
  const auto width = first.size(1);
  return first.as_strided({2 * first.size(0), width}, {width, 1});
}

void accumulate(Tensor& grad, const Tensor& rows, const Tensor& parameter) {
  auto sum = rows.sum(at::IntArrayRef{0}).view_as(parameter);
  if (grad.defined()) {
    grad.add_(sum);
  } else {
    grad = std::move(sum);
  }
}

// All contractions use the training plan cache. The first lookup selects a
// heuristic without timing or synchronizing the caller's CUDA stream.
class Products {
 public:
  explicit Products(const Jet& input, bool tf32)
      : compute_(tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F),
        workspace_(at::empty({1 << 20}, input.v.options().dtype(at::kByte))) {}

  Jet linear(const Jet& x,
             const Tensor& w,
             bool reverse,
             const Jet& add = {}) const {
    TORCH_INTERNAL_ASSERT(x.v.size(1) == w.size(reverse ? 1 : 0));
    auto y = matrix(x, w.size(reverse ? 0 : 1), reverse);
    const auto rows = stacked(x, reverse);
    const auto offset = stacked(add, reverse);
    if (rows.defined() && (!add.v.defined() || offset.defined())) {
      multiply(rows, w, stacked(y, reverse), offset, false, reverse);
    } else {
      multiply(x.v, w, y.v, add.v, false, reverse);
      multiply(x.d, w, y.d, add.d, false, reverse);
    }
    return y;
  }

  void parameters(const Jet& x,
                  const Jet& delta,
                  const Layer& layer,
                  Layer& grad,
                  int64_t first,
                  bool bias) const {
    if (bias && layer.bias.defined()) {
      accumulate(grad.bias, delta.d.defined() ? delta.d : delta.v, layer.bias);
    }
    const auto width = x.v.size(1);
    const bool initialized = grad.weight.defined();
    if (!initialized) {
      grad.weight = at::empty_like(layer.weight);
      // The static and dynamic blocks can arrive in either order.
      if (width != layer.weight.size(0) || !x.v.size(0)) {
        grad.weight.zero_();
      }
    }
    if (!x.v.size(0)) {
      return;
    }
    auto dw = grad.weight.narrow(0, first, width);
    const auto existing = initialized ? dw : Tensor{};
    const auto rows = stacked(x, false);
    const auto adjoint = stacked(delta, true);
    if (rows.defined() && adjoint.defined()) {
      multiply(rows, adjoint, dw, existing, true, false);
    } else {
      multiply(x.v, delta.d, dw, existing, true, false);
      multiply(x.d, delta.v, dw, dw, true, false);
    }
  }

 private:
  void multiply(const Tensor& a,
                const Tensor& b,
                const Tensor& out,
                const Tensor& add,
                bool ta,
                bool tb) const {
    const auto n = out.size(1);
    const Product product{out.size(0),
                          n,
                          a.size(ta ? 0 : 1),
                          1,
                          {a.size(1), 0},
                          {b.size(1), 0},
                          {n, 0},
                          {n, 0},
                          CUDA_R_32F,
                          CUDA_R_32F,
                          compute_,
                          ta,
                          tb,
                          add.defined(),
                          {},
                          static_cast<size_t>(workspace_.numel())};
    deepmd::training::lt::multiply(
        handle_, a.get_device(), stream_, workspace_.data_ptr(), product,
        a.data_ptr<float>(), b.data_ptr<float>(),
        add.defined() ? add.data_ptr<float>() : nullptr, out.data_ptr<float>(),
        [](auto) {}, false);
  }

  cublasComputeType_t compute_;
  Tensor workspace_;
  cublasLtHandle_t handle_ = deepmd::training::current_lt_handle();
  cudaStream_t stream_ = c10::cuda::getCurrentCUDAStream();
};

Jet affine(const Products& products,
           const Jet& x,
           const Tensor& weight,
           const Tensor& bias,
           const Jet& projection = {}) {
  auto y = products.linear(x, weight, false, projection);
  if (bias.defined()) {
    y.v.add_(bias.view({-1}));
  }
  return y;
}

// A linear layer borrows its caller's adjoint, which cannot serve as an
// accumulation buffer for a shared projection.
void add_linear(Tensor& grad, const Tensor& adjoint) {
  if (grad.defined()) {
    grad.add_(adjoint);
  } else {
    grad = adjoint.clone();
  }
}

bool residual(const Layer& layer, int64_t width, bool conditioned) {
  const auto input = layer.weight.size(0);
  const bool skip = layer.residual && (width == input || width == 2 * input);
  TORCH_CHECK(!skip || !conditioned,
              "A residual readout requires the full first-layer input. "
              "A static projection cannot supply its skip connection.");
  return skip;
}

}  // namespace

at::Tensor NetworkReader::take() {
  TORCH_CHECK(!values_.empty(), "Incomplete readout parameters");
  Tensor t = values_.front();
  values_ = values_.slice(1);
  TORCH_CHECK(t.device() == device_ && t.scalar_type() == at::kFloat &&
                  t.is_contiguous(),
              "Expected a contiguous FP32 readout parameter on ", device_,
              ", got shape ", t.sizes(), " of type ", t.scalar_type(), " on ",
              t.device());
  return t;
}

Network NetworkReader::read(int64_t input,
                            int64_t output,
                            int64_t depth,
                            bool gated,
                            bool bias,
                            at::IntArrayRef timesteps) {
  TORCH_CHECK(depth >= 0 && (gated || int64_t(timesteps.size()) == depth),
              "Expected a nonnegative readout depth and one timestep flag "
              "per ungated hidden layer, got depth ",
              depth, " and ", timesteps.size(), " flags");
  Network net{{}, gated, {}, tf32_};
  for (int64_t i = 0; i <= depth; ++i) {
    Layer layer;
    layer.weight = take();
    TORCH_CHECK(layer.weight.dim() == 2 && layer.weight.size(0) == input,
                "Readout layer ", i, " expects a weight matrix with ", input,
                " input rows, got shape ", layer.weight.sizes());
    const auto cols = layer.weight.size(1);
    const bool hidden = i < depth;
    const int branches = hidden && gated ? 2 : 1;
    TORCH_CHECK(cols > 0 && cols % branches == 0 &&
                    cols <= std::numeric_limits<int>::max(),
                "Readout layer ", i,
                " expects a positive output width "
                "divisible by ",
                branches, " and no greater than ",
                std::numeric_limits<int>::max(), ", got ", cols);
    TORCH_CHECK(hidden || cols == output, "Readout layer ", i, " expects ",
                output, " output columns, got ", cols);
    input = cols / branches;
    const auto take_vector = [&](const char* field) {
      auto value = take();
      TORCH_CHECK(value.numel() == cols, "Readout layer ", i, " expects ", cols,
                  " ", field, " elements, got ", value.numel());
      return value;
    };
    if (hidden || bias) {
      layer.bias = take_vector("bias");
    }
    layer.residual = hidden && !gated;
    if (layer.residual && timesteps[i]) {
      layer.timestep = take_vector("timestep");
    }
    net.layers.push_back(std::move(layer));
  }
  if (gradients_) {
    net.gradients.resize(net.layers.size());
  }
  return net;
}

void NetworkReader::finish() const {
  TORCH_CHECK(values_.empty(), "Unexpected trailing readout parameters");
}

void Network::append_gradients(std::vector<Tensor>& out) const {
  for (size_t i = 0; i < gradients.size(); ++i) {
    const auto& layer = layers[i];
    const auto& g = gradients[i];
    out.push_back(g.weight);
    if (layer.bias.defined()) {
      out.push_back(g.bias);
    }
    if (layer.timestep.defined()) {
      out.push_back(g.timestep);
    }
  }
}

Jet Network::project(const Jet& features) const {
  const auto& first = layers.front();
  features.check(first.weight, {features.v.size(0), features.v.size(1)},
                 features.d.defined(), "projection input");
  const auto w = first.weight.narrow(0, 0, features.v.size(1));
  return affine(Products(features, tf32), features, w, first.bias);
}

Jet Network::project_backward(const Jet& features, const Jet& adjoint) {
  const auto& first = layers.front();
  features.check(first.weight, {features.v.size(0), features.v.size(1)},
                 features.d.defined(), "projection input");
  adjoint.check(first.weight, {features.v.size(0), first.weight.size(1)},
                features.d.defined(), "projection adjoint");
  Products products(features, tf32);
  if (!gradients.empty()) {
    products.parameters(features, adjoint, first, gradients.front(), 0, true);
  }
  const auto w = first.weight.narrow(0, 0, features.v.size(1));
  return products.linear(adjoint, w, true);
}

Jet Network::forward(const Jet& input,
                     Tape& tape,
                     const Jet& projection) const {
  const auto& weight = layers.front().weight;
  tape.rows = input.v.size(0);
  tape.width = input.v.size(1);
  tape.tangent = input.d.defined();
  tape.conditioned = projection.v.defined();
  input.check(weight, {tape.rows, tape.width}, tape.tangent, "readout input");
  if (tape.conditioned) {
    projection.check(weight, {tape.rows, weight.size(1)}, tape.tangent,
                     "readout projection");
  }
  Products products(input, tf32);
  const auto last = layers.size() - 1;
  tape.hidden.resize(last);
  tape.affine.resize(last);
  Jet x = input;
  for (size_t i = 0; i < layers.size(); ++i) {
    const auto& layer = layers[i];
    const bool conditioned = !i && tape.conditioned;
    const auto offset = conditioned ? projection : Jet{};
    const auto bias = conditioned ? Tensor{} : layer.bias;
    auto w = layer.weight;
    if (conditioned) {
      w = w.narrow(0, w.size(0) - x.v.size(1), x.v.size(1));
    }
    if (i == last) {
      x = affine(products, x, w, bias, offset);
      break;
    }
    auto& a = tape.affine[i];
    a = products.linear(x, w, false, offset);
    const auto width = w.size(1) / (gated ? 2 : 1);
    const bool skip = residual(layer, width, conditioned);
    auto& y = tape.hidden[i];
    y = gated || skip || layer.timestep.defined() ? matrix(x, width, false) : a;
    activate(bias, layer.timestep, skip ? x : Jet{}, a, y);
    x = y;
  }
  return x;
}

Jet Network::backward(const Jet& input,
                      const Jet& adjoint,
                      const Tape& tape,
                      Jet* projection_adjoint) {
  const auto& first_weight = layers.front().weight;
  input.check(first_weight, {tape.rows, tape.width}, tape.tangent,
              "readout input");
  adjoint.check(first_weight, {tape.rows, layers.back().weight.size(1)},
                tape.tangent, "readout adjoint");
  TORCH_CHECK(!projection_adjoint || tape.conditioned,
              "A projection adjoint requires a projected forward pass");
  if (projection_adjoint && projection_adjoint->v.defined()) {
    projection_adjoint->check(first_weight, {tape.rows, first_weight.size(1)},
                              tape.tangent, "projection adjoint");
  }
  Products products(input, tf32);
  Jet g = adjoint;
  for (size_t i = layers.size(); i-- > 0;) {
    const auto& x = i ? tape.hidden[i - 1] : input;
    const auto& layer = layers[i];
    const auto& w = layer.weight;
    const bool conditioned = !i && tape.conditioned;
    const auto first = conditioned ? w.size(0) - tape.width : 0;
    Jet delta = g, skip;
    if (i < tape.hidden.size()) {
      delta = matrix(g, w.size(1), true);
      Jet folded;
      if (residual(layer, g.v.size(1), conditioned)) {
        if (x.v.size(1) != g.v.size(1)) {
          folded = matrix(x, x.v.size(1), true);
        }
        skip = folded.v.defined() ? folded : g;
      }
      Tensor scale_grad;
      if (!gradients.empty() && layer.timestep.defined()) {
        scale_grad = at::empty_like(g.v);
      }
      activate_backward(layer.timestep, tape.affine[i], g, delta, folded,
                        scale_grad, conditioned ? projection_adjoint : nullptr);
      if (scale_grad.defined()) {
        accumulate(gradients[i].timestep, scale_grad, layer.timestep);
      }
    } else if (conditioned && projection_adjoint) {
      add_linear(projection_adjoint->v, delta.v);
      if (delta.d.defined()) {
        add_linear(projection_adjoint->d, delta.d);
      }
    }
    if (!gradients.empty()) {
      products.parameters(x, delta, layer, gradients[i], first, !conditioned);
    }
    const auto weight = conditioned ? w.narrow(0, first, x.v.size(1)) : w;
    g = products.linear(delta, weight, true, skip);
  }
  return g;
}

}  // namespace deepmd::long_range::training
