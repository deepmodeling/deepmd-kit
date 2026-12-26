// SPDX-License-Identifier: LGPL-3.0-or-later
#include "../cuda_reduction.cuh"
#include "fitting.cuh"

namespace deepmd::training {
namespace {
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
}  // namespace

void reduce_channels(Run run, Index rows, Field first, Field second) {
  const Index width = first.size() + second.size();
  const Index blocks = (width + channel_tile - 1) / channel_tile;
  reduce_affine<<<blocks, reduction_threads, 0, run.stream>>>(
      run.scratch, rows, first.size(), width, run.dual() ? first.h : first.g,
      run.dual() ? second.h : second.g);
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

void fold_case_embedding(
    Program& p, int features, Var code, Var& weight, Var& bias) {
  require(code->rows == 1 && weight->rows == features + code->width,
          "Invalid case embedding width");
  auto scope = p.parameters();
  Var tail = p.weight_rows(weight, features, code->width);
  Var offset = p.mm(code, tail);
  bias = bias ? p.add(bias, offset) : offset;
  weight = p.weight_rows(weight, 0, features);
}

Var invariant_fitting(Program& p, Var x) {
  if (p.cfg.head == Head::Descriptor) {
    return x;
  }
  const int depth = p.integer();
  const int case_dim = p.integer();
  const auto activation = p.integer() ? Activation::Tanh : Activation::SiLU;
  require(depth >= 0 && case_dim >= 0, "Invalid invariant fitting dimensions");
  Var code = case_dim ? p.weight() : nullptr;
  for (int i = 0; i <= depth; ++i) {
    Var w = p.weight(), bias = p.weight();
    const auto input = w->rows;
    const bool residual =
        i < depth && (input == w->width || 2 * input == w->width);
    Var skip = residual ? x : nullptr;
    if (!i && code) {
      require(code->width == case_dim, "Invalid invariant case embedding");
      if (residual) {
        // A residual may carry the task code itself. Only that case needs
        // the expanded input rows.
        Var rows;
        {
          auto constants = p.parameters();
          rows = p.temp(x->rows, code->width);
          p.step(rows, [=](Run run) {
            if (!run.reverse()) {
              repeat_case<<<std::min<Index>(65535, (rows->size() + 255) / 256),
                            256, 0, run.stream>>>(*code, *rows);
            }
          });
        }
        skip = p.cat({x, rows});
      }
      fold_case_embedding(p, x->width, code, w, bias);
    }
    if (skip && 2 * input == w->width) {
      skip = p.cat({skip, skip});
    }
    if (i == depth) {
      Var value = p.mm(x, w);
      // A constant energy offset cancels exactly against its reference.
      return p.graph.nodes == p.graph.real ? p.add(value, bias) : value;
    }
    auto scope = p.temporary();
    Var value = p.consume(p.mm(x, w, p.cfg.precision));
    x = fitting_activation(p, value, bias, activation, skip);
  }
  return x;
}

}  // namespace deepmd::training
