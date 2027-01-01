// SPDX-License-Identifier: LGPL-3.0-or-later
#include "device/nv/train/traversal/program.cuh"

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

}  // namespace deepmd::training
