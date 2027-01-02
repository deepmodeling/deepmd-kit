// SPDX-License-Identifier: LGPL-3.0-or-later

#include <c10/cuda/CUDAException.h>

#include "device/nv/math/scalar/reduction.cuh"
#include "graph/pair_potential.h"
#include "pair_energy.h"

namespace deepmd {
namespace {

using Index = std::int64_t;

// The reverse edge scan normally evaluates this term with its radial
// derivative. An energy-only pass needs just the physical destination CSR.
template <class Source>
__global__ void pair_rows(Index owned,
                          const Index* ptr,
                          const Source* src,
                          const float* vector,
                          const Index* types,
                          Index type_count,
                          const int* mask,
                          const float* table,
                          double* energy) {
  const Index i = (Index(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  if (i >= owned || !mask[i]) {
    return;
  }
  constexpr int kWidth = 4;
  const int lane = threadIdx.x % 32;
  const Index base = types[i] * type_count;
  double sum = 0;
  for (Index e = ptr[i] + lane / kWidth; e < ptr[i + 1]; e += 32 / kWidth) {
    const auto offset = (base + types[src[e]]) * kPairRow;
    const auto* v = vector + 3 * e;
    const float squared = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    sum += pair_term<kWidth>(table + offset, lane % kWidth, squared).energy;
  }
  sum = warp_reduce(sum);
  if (lane == 0) {
    energy[i] += 0.5 * sum;
  }
}

}  // namespace

void add_pair_energy(cudaStream_t stream,
                     Index owned,
                     const Index* ptr,
                     const void* src,
                     bool compact,
                     const float* vector,
                     const Index* types,
                     Index type_count,
                     const int* mask,
                     const float* table,
                     double* energy) {
  if (!table || !owned) {
    return;
  }
  const auto launch = [&](auto source) {
    using Source = decltype(source);
    constexpr int warps = 4;
    const auto blocks = (owned + warps - 1) / warps;
    pair_rows<Source><<<blocks, warps * 32, 0, stream>>>(
        owned, ptr, static_cast<const Source*>(src), vector, types, type_count,
        mask, table, energy);
  };
  if (compact) {
    launch(std::uint32_t{});
  } else {
    launch(Index{});
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace deepmd
