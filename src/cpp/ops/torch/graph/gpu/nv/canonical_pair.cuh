// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <c10/cuda/CUDAException.h>

#include "canonical_pair.h"
#include "graph/pair_potential.h"
#include "math/gpu/nv/reduction.cuh"

namespace deepmd {
namespace {

using Index = std::int64_t;

// The reverse edge scan normally evaluates this term with its radial
// derivative. An energy-only pass needs just the physical destination CSR.
template <class Source, int Width, bool Compensated>
__global__ void pair_rows(Index owned,
                          const Index* ptr,
                          const Source* src,
                          const float* vector,
                          const Index* types,
                          Index type_count,
                          const int* mask,
                          const float* table,
                          const float* errors,
                          double* energy) {
  const Index i = (Index(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  if (i >= owned || !mask[i]) {
    return;
  }
  const int lane = threadIdx.x % 32;
  const Index base = types[i] * type_count;
  double sum = 0;
  for (Index e = ptr[i] + lane / Width; e < ptr[i + 1]; e += 32 / Width) {
    const auto offset = (base + types[src[e]]) * kPairRow;
    const auto* v = vector + 3 * e;
    const float squared = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if constexpr (Compensated) {
      double value, slope;
      pair_components(table + offset, errors + offset, v, squared, value,
                      slope);
      sum += value;
    } else {
      sum += pair_term<Width>(table + offset, lane % Width, squared).energy;
    }
  }
  sum = warp_reduce(sum);
  if (lane == 0) {
    energy[i] += 0.5 * sum;
  }
}

// Keep the instantiations local to the caller's CUDA math mode.
template <int Width, bool Compensated = false>
void launch_pair_energy(cudaStream_t stream,
                        Index owned,
                        const Index* ptr,
                        const void* src,
                        bool compact,
                        const float* vector,
                        const Index* types,
                        Index type_count,
                        const int* mask,
                        const float* table,
                        const float* errors,
                        double* energy) {
  if (!table || !owned) {
    return;
  }
  const auto launch = [&](auto source) {
    using Source = decltype(source);
    constexpr int warps = 4;
    const auto blocks = (owned + warps - 1) / warps;
    pair_rows<Source, Width, Compensated><<<blocks, warps * 32, 0, stream>>>(
        owned, ptr, static_cast<const Source*>(src), vector, types, type_count,
        mask, table, errors, energy);
  };
  if (compact) {
    launch(std::uint32_t{});
  } else {
    launch(Index{});
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace
}  // namespace deepmd
