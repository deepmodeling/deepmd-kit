// SPDX-License-Identifier: LGPL-3.0-or-later
#include "device/nv/math/scalar/reduction.cuh"
#include "fitting.cuh"

namespace deepmd::training {
namespace {

enum class Activation { SiLU, SwiGLU, Tanh };

__global__ void repeat_case(Field code, Field rows) {
  for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < rows.size();
       i += Index(gridDim.x) * blockDim.x) {
    rows.v[i] = code.v[i % code.width];
  }
}

// Eight adjacent channels share each memory sector. A fixed reduction
// tree covers every row without inter-block atomics.
constexpr int channel_tile = 8;
constexpr int reduction_threads = 512;
__global__ void reduce_affine(const float* partial,
                              Index rows,
                              Index scales,
                              Index width,
                              float* scale,
                              float* bias) {
  const Index i = Index(blockIdx.x) * channel_tile + threadIdx.x % channel_tile;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  __shared__ float tile[reduction_threads / 32][channel_tile];
  float sum = 0.f;
  if (i < width) {
    for (Index j = threadIdx.x / channel_tile; j < rows;
         j += reduction_threads / channel_tile) {
      sum += partial[j * width + i];
    }
  }
#pragma unroll
  for (int offset = 16; offset >= channel_tile; offset >>= 1) {
    sum += __shfl_down_sync(0xffffffff, sum, offset);
  }
  if (lane < channel_tile) {
    tile[warp][lane] = sum;
  }
  __syncthreads();
  if (threadIdx.x >= channel_tile || i >= width) {
    return;
  }
#pragma unroll
  for (int j = 1; j < reduction_threads / 32; ++j) {
    sum += tile[j][lane];
  }
  if (i < scales) {
    if (scale) {
      scale[i] += sum;
    }
  } else if (bias) {
    bias[i - scales] += sum;
  }
}

// Each lane owns one channel of the projection. The activation VJP supplies
// both the matrix cotangent and one row tile of the bias reduction.
template <class S, bool Reverse, Activation Mode>
__global__ void activate(
    Field projection, Field bias, Field skip, Field y, float* partial) {
  constexpr bool Gated = Mode == Activation::SwiGLU;
  constexpr int halves = Gated ? 2 : 1;
  const int width = y.width;
  const int c = blockIdx.x * 32 + threadIdx.x;
  float sums[halves]{};
  for (Index row = Index(blockIdx.y) * 8 + threadIdx.y;
       row < y.rows && c < width; row += Index(gridDim.y) * 8) {
    const Index i = row * width + c, j = row * projection.width + c;
    const S x = projection.get<S>(j) + bias.v[c];
    const S gate = Gated ? projection.get<S>(j + width) + bias.v[c + width] : x;
    constexpr bool hyperbolic = Mode == Activation::Tanh;
    const S sig = hyperbolic ? tanh_s(gate) : sigmoid_s(gate);
    const S output = hyperbolic ? sig : gate * sig;
    if constexpr (Reverse) {
      const S grad = y.grad<S>(i);
      const S dg = hyperbolic ? grad * (1.f - sig * sig)
                              : grad * sig * (1.f + gate * (1.f - sig));
      const S derivatives[] = {Gated ? grad * output : dg, dg * x};
#pragma unroll
      for (int h = 0; h < halves; ++h) {
        projection.set_grad(j + h * width, derivatives[h]);
        if constexpr (std::is_same_v<S, D>) {
          sums[h] += derivatives[h].d;
        } else {
          sums[h] += derivatives[h];
        }
      }
      if (skip.v) {
        skip.add(i, grad);
      }
    } else {
      S v = Gated ? x * output : output;
      if (skip.v) {
        v += skip.get<S>(i);
      }
      y.put(i, v);
    }
  }
  if constexpr (Reverse) {
    if (!partial) {
      return;
    }
    __shared__ float tile[halves][8][32];
#pragma unroll
    for (int h = 0; h < halves; ++h) {
      tile[h][threadIdx.y][threadIdx.x] = sums[h];
    }
    __syncthreads();
    if (!threadIdx.y && c < width) {
#pragma unroll
      for (int h = 0; h < halves; ++h) {
#pragma unroll
        for (int k = 1; k < 8; ++k) {
          sums[h] += tile[h][k][threadIdx.x];
        }
        partial[Index(blockIdx.y) * projection.width + h * width + c] = sums[h];
      }
    }
  }
}

Var fitting_activation(
    Program& p, Var x, Var bias, Activation activation, Var skip) {
  const int halves = activation == Activation::SwiGLU ? 2 : 1;
  require(x->width % halves == 0 && bias->size() == x->width &&
              (!skip ||
               (skip->width == x->width / halves && skip->rows == x->rows)),
          "Inconsistent fitting activation dimensions");
  Var y = p.node(x->rows, x->width / halves);
  p.exclusive(x);
  const Index rows = std::min<Index>(65535, (x->rows + 31) / 32);
  if (p.pass != Pass::Forward) {
    p.scratch(rows * x->width);
  }
  p.step(y, [=](Run run) {
    dispatch(run, [&](auto value, auto backward) {
      const bool reduce = backward.value && (run.dual() ? bias->h : bias->g);
      const auto launch = [&](auto kernel) {
        kernel<<<dim3((y->width + 31) / 32, rows), dim3(32, 8), 0,
                 run.stream>>>(*x, *bias, skip ? *skip : Field{}, *y,
                               reduce ? run.scratch : nullptr);
      };
      if (activation == Activation::SwiGLU) {
        launch(activate<decltype(value), backward.value, Activation::SwiGLU>);
      } else if (activation == Activation::Tanh) {
        launch(activate<decltype(value), backward.value, Activation::Tanh>);
      } else {
        launch(activate<decltype(value), backward.value, Activation::SiLU>);
      }
      if (reduce) {
        reduce_channels(run, rows, *bias);
      }
    });
  });
  return y;
}

// One warp per strength handles the two feature-wise factors. A case code
// and its factors are shared by the physical nodes and the vacuum rows.
template <class S, bool Backward>
__global__ void film_factors(
    Field raw, Field scale, Field shift, int index, Field factors) {
  Field log_strength = blockIdx.x == 0 ? scale : shift;
  S strength = exp_s(log_strength.get<S>(index));
  const int width = raw.width / 2;
  const Index base = Index(blockIdx.x) * width;
  S grad{};
  for (int j = threadIdx.x; j < width; j += blockDim.x) {
    Index k = base + j;
    S value = tanh_s(raw.get<S>(k));
    if constexpr (Backward) {
      S g = factors.grad<S>(k);
      raw.add(k, (g * strength) * (1.f - value * value));
      grad += g * value;
    } else {
      factors.put(k, strength * value);
    }
  }
  if constexpr (Backward) {
    grad = warp_reduce(grad);
    if (!threadIdx.x) {
      log_strength.add(index, grad * strength);
    }
  }
}

struct CaseFilm {
  Var code{}, scale{}, shift{};

  Var apply(Program& p, Var x, int index) const {
    if (!code) {
      return x;
    }
    Var raw = p.mm(code, p.weight());
    const int width = x->width;
    require(raw->rows == 1 && raw->width == 2 * width &&
                index < scale->size() && index < shift->size(),
            "Invalid CaseFiLM projection dimensions");
    Var factors = p.node(1, 2 * width);
    p.step(factors, [=, film = *this](Run run) {
      dispatch(run, [&](auto value, auto backward) {
        film_factors<decltype(value), backward.value><<<2, 32, 0, run.stream>>>(
            *raw, *film.scale, *film.shift, index, *factors);
      });
    });
    Var gamma = p.slice(factors, 0, width);
    Var beta = p.slice(factors, width, width);
    return p.add(p.add(x, p.mul(x, gamma)), beta);
  }
};

// A residual carries the entire input, including the repeated case
// vector. Only the first affine map can fold those columns into a bias.
Var residual_input(Program& p, Var x, Var code) {
  if (!code) {
    return x;
  }
  Var rows;
  {
    auto constants = p.parameters();
    rows = p.temp(x->rows, code->width);
    p.step(rows, [=](Run run) {
      if (!run.reverse()) {
        repeat_case<<<std::min<Index>(65535, (rows->size() + 255) / 256), 256,
                      0, run.stream>>>(*code, *rows);
      }
    });
  }
  return p.cat({x, rows});
}

Var case_offset(Program& p, int features, Var code, Var& weight) {
  require(weight->rows == features + code->width,
          "Invalid case embedding width");
  Var tail = p.weight_rows(weight, features, code->width);
  Var offset = p.mm(code, tail);
  weight = p.weight_rows(weight, 0, features);
  return offset;
}

}  // namespace

void reduce_channels(Run run, Index rows, Field first, Field second) {
  const Index width = first.size() + second.size();
  const Index blocks = (width + channel_tile - 1) / channel_tile;
  reduce_affine<<<blocks, reduction_threads, 0, run.stream>>>(
      run.scratch, rows, first.size(), width, run.dual() ? first.h : first.g,
      run.dual() ? second.h : second.g);
}

Var invariant_fitting(Program& p, Var x, bool gated) {
  if (p.cfg.head == Head::Descriptor) {
    return x;
  }
  const int depth = p.integer();
  const int case_dim = p.integer();
  require(depth >= 0 && case_dim >= 0, "Invalid invariant fitting dimensions");
  const auto activation = gated         ? Activation::SwiGLU
                          : p.integer() ? Activation::Tanh
                                        : Activation::SiLU;
  Var embedding = case_dim ? p.weight() : nullptr;
  require(!embedding || (embedding->rows == 1 && embedding->width == case_dim),
          "Invalid invariant case embedding");
  CaseFilm film;
  if (gated && embedding && p.integer()) {
    Var hidden = p.silu(p.mm(embedding, p.weight()));
    film.code = p.mm(hidden, p.weight());
    film.scale = p.weight();
    film.shift = p.weight();
  }
  const bool output_bias = !gated || p.integer();
  Var code = film.code ? nullptr : embedding;
  for (int i = 0; i < depth; ++i) {
    x = film.apply(p, x, i);
    Var w = p.weight();
    Var bias = p.weight();
    const auto input = w->rows;
    const bool residual =
        !gated && (input == w->width || 2 * input == w->width);
    Var skip = residual ? residual_input(p, x, code) : nullptr;
    if (code) {
      auto constants = p.parameters();
      Var offset = case_offset(p, x->width, code, w);
      bias = p.add(bias, offset);
      code = nullptr;
    }
    if (skip && 2 * input == w->width) {
      skip = p.cat({skip, skip});
    }
    // SwiGLU retains the FP32 projection for its two coupled derivatives.
    // The residual MLP replays its projection in the selected precision.
    Var projection;
    if (gated) {
      projection = p.mm(x, w);
    } else {
      auto scope = p.temporary();
      projection = p.consume(p.mm(x, w, p.cfg.precision));
    }
    x = fitting_activation(p, projection, bias, activation, skip);
  }

  x = film.apply(p, x, depth);
  Var w = p.weight();
  Var bias = output_bias ? p.weight() : nullptr;
  {
    auto constants = p.parameters();
    // With no hidden layers, the output projection consumes the case code.
    Var offset = code ? case_offset(p, x->width, code, w) : nullptr;
    if (p.graph.real != p.graph.nodes) {
      // Reference subtraction cancels the output bias. A linear gated
      // head includes the case projection in the value before subtraction.
      bias = gated ? offset : nullptr;
    } else if (offset) {
      bias = bias ? p.add(bias, offset) : offset;
    }
  }
  Var value = p.mm(x, w);
  return bias ? p.add(value, bias) : value;
}

}  // namespace deepmd::training
