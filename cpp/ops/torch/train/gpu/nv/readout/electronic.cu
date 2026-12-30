// SPDX-License-Identifier: LGPL-3.0-or-later
#include <limits>

#include "electronic.cuh"

namespace deepmd::training {
namespace {

template <class S, bool Reverse>
__global__ void lookup(const float* values,
                       int charge_offset,
                       Field charge,
                       Field spin,
                       Field embedding) {
  for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x;
       i < embedding.size(); i += Index(gridDim.x) * blockDim.x) {
    const Index row = i / embedding.width;
    const int col = i % embedding.width;
    const bool second = col >= charge.width;
    const Field table = second ? spin : charge;
    const Index key =
        Index(values[2 * row + second]) + (second ? 0 : charge_offset);
    if (key < 0 || key >= table.rows) {
      __trap();
    }
    const Index j = key * table.width + (second ? col - charge.width : col);
    if constexpr (Reverse) {
      // Distinct states can share either table row.
      table.atomic_add(j, embedding.grad<S>(i));
    } else {
      embedding.put(i, table.get<S>(j));
    }
  }
}

}  // namespace

Var charge_spin_lookup(Program& p, const float* values, Index rows) {
  const int offset = p.integer();
  Var charge = p.weight(), spin = p.weight();
  require(offset >= 0 && offset < charge->rows && spin->rows > 0 &&
              charge->width == spin->width &&
              charge->width <= std::numeric_limits<int>::max() / 2,
          "Invalid charge and multiplicity embedding tables");
  require(!charge->packed_grad() && !spin->packed_grad(),
          "CUDA atomic gradients require FP32 storage");
  Var embedding = p.result(rows, 2 * charge->width);
  p.step(embedding, [=](Run run) {
    constexpr int threads = 256;
    const int blocks =
        std::min<Index>((embedding->size() + threads - 1) / threads, 65535);
    dispatch(run, [&](auto value, auto reverse) {
      lookup<decltype(value), reverse.value>
          <<<blocks, threads, 0, run.stream>>>(values, offset, *charge, *spin,
                                               *embedding);
    });
  });
  return embedding;
}

}  // namespace deepmd::training
