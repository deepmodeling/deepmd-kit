// SPDX-License-Identifier: LGPL-3.0-or-later
#include "device/nv/math/channels.cuh"
#include "device/nv/math/reduction.cuh"
#include "device/nv/train/program.cuh"

namespace deepmd::training {
namespace {

constexpr int threads = 256;

int grid(Index size) {
  return std::min<Index>((size + threads - 1) / threads, 65535);
}

template <class S, bool Reverse>
__global__ void columns(Field x, Field y, int src, int dst, int width) {
  for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x;
       i < x.rows * width; i += Index(gridDim.x) * blockDim.x) {
    const auto a = i / width * x.width + src + i % width;
    const auto b = i / width * y.width + dst + i % width;
    if constexpr (Reverse) {
      x.add(a, y.grad<S>(b));
    } else {
      y.put(b, x.get<S>(a));
    }
  }
}

enum class Op {
  Add,
  Multiply,
  Scale,
  Sigmoid,
  Tanh,
  Silu,
  LeftGate,
  RightGate
};

template <class S, bool Reverse, Op Function>
__global__ void pointwise(Field x, Field y, Field z, float factor) {
  for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < z.size();
       i += Index(gridDim.x) * blockDim.x) {
    constexpr bool right_gate = Function == Op::RightGate;
    constexpr bool gated = right_gate || Function == Op::LeftGate;
    const Index row = i / z.width, c = i % z.width;
    const Index a = gated ? row * x.width + c + (right_gate ? z.width : 0) : i;
    const Index b =
        gated ? row * x.width + c + (right_gate ? 0 : z.width)
              : (y.rows == 1 ? 0 : row * y.width) + (y.width == 1 ? 0 : c);
    S u = x.get<S>(a);
    if constexpr (Reverse) {
      S adj = z.grad<S>(i);
      if constexpr (Function == Op::Add || Function == Op::Multiply) {
        const S du = Function == Op::Add ? adj : adj * y.get<S>(b);
        const S dv = Function == Op::Add ? adj : adj * u;
        x.contribute(a, du);
        if (y.size() == z.size()) {
          y.contribute(b, dv);
        }
      } else if constexpr (Function == Op::Scale) {
        x.contribute(a, adj * factor);
      } else if constexpr (Function == Op::Sigmoid) {
        S t = z.get<S>(i);
        x.contribute(a, adj * (1.f - t) * t);
      } else if constexpr (Function == Op::Tanh) {
        S t = z.get<S>(i);
        x.contribute(a, adj * (1.f - t * t));
      } else {
        if constexpr (gated) {
          // A consumed projection shares storage with its cotangent.
          const S value = x.get<S>(b);
          x.contribute(b, adj * silu_s(u));
          adj *= value;
        }
        S t = sigmoid_s(u);
        const S value = adj * t * (1.f + u * (1.f - t));
        x.contribute(a, value);
      }
    } else {
      if constexpr (Function == Op::Add) {
        z.put(i, u + y.get<S>(b));
      }
      if constexpr (Function == Op::Multiply) {
        z.put(i, u * y.get<S>(b));
      }
      if constexpr (Function == Op::Scale) {
        z.put(i, u * factor);
      }
      if constexpr (Function == Op::Sigmoid) {
        z.put(i, sigmoid_s(u));
      }
      if constexpr (Function == Op::Tanh) {
        z.put(i, tanh_s(u));
      }
      if constexpr (Function == Op::Silu) {
        z.put(i, silu_s(u));
      }
      if constexpr (gated) {
        z.put(i, silu_s(u) * x.get<S>(b));
      }
    }
  }
}

// The scalar FFN produces two adjacent channel panels. The SwiGLU
// derivative is their sole consumer, so both panels use vector stores.
template <class S, bool Reverse, class T>
__global__ void gated_channels(Field x, Field y) {
  constexpr int width = 16 / sizeof(T);
  using Packet = Channels<S, width>;
  const int cols = y.width / width;
  for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x;
       i < y.size() / width; i += Index(gridDim.x) * blockDim.x) {
    const Index j = i + (i / cols) * cols;
    auto left = Packet::template load<T>(x.v, x.d, j);
    auto right = Packet::template load<T>(x.v, x.d, j + cols);
    Packet out{};
    if constexpr (Reverse) {
      out = Packet::template load<T>(y.g, y.h, i);
    }
#pragma unroll
    for (int c = 0; c < width; ++c) {
      S u = left.values[c], v = right.values[c];
      S sig = sigmoid_s(u);
      if constexpr (Reverse) {
        left.values[c] = out.values[c] * v * sig * (1.f + u * (1.f - sig));
        right.values[c] = out.values[c] * u * sig;
      } else {
        out.values[c] = u * sig * v;
      }
    }
    if constexpr (Reverse) {
      left.template store<T>(x.g, x.h, j);
      right.template store<T>(x.g, x.h, j + cols);
    } else {
      out.template store<T>(y.v, y.d, i);
    }
  }
}

template <class S, Op Function>
__global__ void broadcast_gradient(Field x, Field y, Field z) {
  const Index row = blockIdx.x;
  if (row >= y.size()) {
    return;
  }
  const Index stride = y.width == 1 ? 1 : x.width;
  const Index first = y.rows == 1 ? row : row * x.width;
  const Index end = y.rows == 1 ? x.size() : first + x.width;
  S sum{};
  for (Index i = first + threadIdx.x * stride; i < end;
       i += blockDim.x * stride) {
    S grad = z.grad<S>(i);
    if constexpr (Function == Op::Multiply) {
      grad *= x.get<S>(i);
    }
    sum += grad;
  }
  sum = block_sum(sum);
  if (threadIdx.x == 0) {
    y.contribute(row, sum);
  }
}

template <Op Function>
Var point(Program& p, Var x, Var y = nullptr, float factor = 0.f) {
  require(!y || ((y->rows == 1 || y->rows == x->rows) &&
                 (y->width == 1 || x->width == y->width)),
          "Invalid elementwise broadcast");
  constexpr bool gated = Function == Op::LeftGate || Function == Op::RightGate;
  auto z = p.result(x->rows, gated ? x->width / 2 : x->width);
  p.step(z, [=](Run r) {
    dispatch(r, [&](auto scalar, auto backward) {
      if constexpr (Function == Op::LeftGate) {
        // Packet stores write one plane. A replayed intermediate also
        // needs its primal or coordinate adjoint for the next projection.
        const bool reconstruct =
            r.dual() && (backward.value ? x : z)->reconstruct;
        if (!reconstruct && x->exclusive && z->width % 8 == 0 &&
            x->precision == z->precision) {
          require(!x->full_adjoint && !z->full_adjoint,
                  "Inconsistent gated channel precision");
          dispatch_precision(x->precision, [&](auto type) {
            using T = StorageType<type.value>;
            constexpr int width = 16 / sizeof(T);
            gated_channels<decltype(scalar), backward.value, T>
                <<<grid(z->size() / width), threads, 0, r.stream>>>(*x, *z);
          });
          return;
        }
      }
      // A broadcast product contracts the primal x into the gradient
      // of y before the pointwise pullback can overwrite a consumed x.
      if constexpr (backward.value &&
                    (Function == Op::Add || Function == Op::Multiply)) {
        if (y->size() != z->size() && (r.dual() ? y->h : y->g)) {
          const int lanes = y->width == 1 && x->width <= 64 ? 32 : threads;
          broadcast_gradient<decltype(scalar), Function>
              <<<y->size(), lanes, 0, r.stream>>>(*x, *y, *z);
        }
      }
      pointwise<decltype(scalar), backward.value, Function>
          <<<grid(z->size()), threads, 0, r.stream>>>(*x, y ? *y : Field{}, *z,
                                                      factor);
    });
  });
  return z;
}

template <class S, bool Reverse>
__global__ void rows(Field x, Field y, const Index* index) {
  for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < y.size();
       i += Index(gridDim.x) * blockDim.x) {
    const Index j = index[i / y.width] * y.width + i % y.width;
    if constexpr (Reverse) {
      x.atomic_add(j, y.grad<S>(i));
    } else {
      y.put(i, x.get<S>(j));
    }
  }
}

}  // namespace

Var Program::slice(Var x, int first, int width) {
  require(first >= 0 && first + width <= x->width, "Invalid column range");
  if (width == x->width) {
    return x;
  }
  auto y = result(x->rows, width);
  step(y, [=](Run r) {
    dispatch(r, [&](auto scalar, auto backward) {
      columns<decltype(scalar), backward.value>
          <<<grid(y->size()), threads, 0, r.stream>>>(*x, *y, first, 0, width);
    });
  });
  return y;
}

Var Program::cat(const std::vector<Var>& xs) {
  require(!xs.empty(), "CUDA concatenation requires an input");
  int width = 0;
  for (Var x : xs) {
    require(x->rows == xs.front()->rows, "Inconsistent node axis");
    width += x->width;
  }
  auto y = result(xs.front()->rows, width);
  int first = 0;
  for (Var x : xs) {
    step(y, [=](Run r) {
      dispatch(r, [&](auto scalar, auto backward) {
        columns<decltype(scalar), backward.value>
            <<<grid(x->size()), threads, 0, r.stream>>>(*x, *y, 0, first,
                                                        x->width);
      });
    });
    first += x->width;
  }
  return y;
}

Var Program::gather(Var x, const Index* index, Index count) {
  require(!x->packed_grad(), "CUDA atomic gradients require FP32 storage");
  auto y = result(count, x->width);
  step(y, [=](Run r) {
    dispatch(r, [&](auto scalar, auto backward) {
      rows<decltype(scalar), backward.value>
          <<<grid(y->size()), threads, 0, r.stream>>>(*x, *y, index);
    });
  });
  return y;
}

Var Program::sigmoid(Var x) { return point<Op::Sigmoid>(*this, x); }
Var Program::tanh(Var x) { return point<Op::Tanh>(*this, x); }
Var Program::silu(Var x) { return point<Op::Silu>(*this, x); }
Var Program::swiglu(Var x, bool right_gate) {
  require(x->width % 2 == 0, "SwiGLU requires two equal channel panels");
  return right_gate ? point<Op::RightGate>(*this, x)
                    : point<Op::LeftGate>(*this, x);
}
Var Program::scale(Var x, float factor) {
  return point<Op::Scale>(*this, x, nullptr, factor);
}
Var Program::mul(Var x, Var y) { return point<Op::Multiply>(*this, x, y); }
// The affine map leaves the input cotangent unchanged. Its consumer
// determines whether the biased value can share storage with that cotangent.
Var Program::add_bias(Var x, Var bias) {
  require(x->storage == Storage::Temporary && bias->rows == 1 &&
              bias->width == x->width,
          "Expected a temporary projection and a matching row bias");
  step(x, [=](Run r) {
    dispatch(r, [&](auto value, auto reverse) {
      using S = decltype(value);
      if constexpr (reverse.value) {
        if (r.dual() ? bias->h : bias->g) {
          broadcast_gradient<S, Op::Add>
              <<<bias->size(), threads, 0, r.stream>>>(*x, *bias, *x);
        }
      } else {
        pointwise<S, false, Op::Add>
            <<<grid(x->size()), threads, 0, r.stream>>>(*x, *bias, *x, 0.f);
      }
    });
  });
  return x;
}

Var Program::add(Var x, Var y) { return point<Op::Add>(*this, x, y); }

}  // namespace deepmd::training
