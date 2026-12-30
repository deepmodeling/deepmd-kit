// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cstdint>

namespace deepmd::dpa4c {
struct NodeTypeWords {
  static constexpr int count = 4;
  int type_mismatch;
  unsigned type_present[count];
};

struct EvaluationWords {
  NodeTypeWords node_types;
  unsigned arrivals;
  int bad_force;
};

// Padding has no element. Every real node, including a ghost, contributes
// to the bitmap and to the single-type dispatch decision.
template <int Words>
#ifdef __CUDACC__
__host__ __device__
#endif
    inline bool scan_node_type(long type,
                               long first,
                               unsigned (&present)[Words]) {
  if (type < 0) {
    return true;
  }
  for (int word = 0; word < Words; ++word) {
    if ((type >> 5) == word) {
      present[word] |= 1u << (type & 31);
    }
  }
  return type == first;
}

#ifdef __CUDACC__
__device__ __forceinline__ void publish_node_types(
    bool same,
    const unsigned (&present)[NodeTypeWords::count],
    NodeTypeWords* words) {
  constexpr int kLanes = 32;
#pragma unroll
  for (int word = 0; word < NodeTypeWords::count; ++word) {
    unsigned bits = present[word];
#pragma unroll
    for (int offset = kLanes / 2; offset > 0; offset >>= 1) {
      bits |= __shfl_xor_sync(0xffffffffu, bits, offset);
    }
    if (threadIdx.x % kLanes == 0 && bits != 0) {
      atomicOr(&words->type_present[word], bits);
    }
  }
  if (!__syncthreads_and(same) && threadIdx.x == 0) {
    atomicOr(&words->type_mismatch, 1);
  }
}
#endif

// The operator owns the fixed-point storage for the lifetime of one
// evaluation. The unused staging force buffer holds the remaining inputs.
struct DirectWorkspace {
  static constexpr int force_words = 4;
  std::int64_t* force;
  double* seed;
  EvaluationWords* words;
  int type_count;
};
}  // namespace deepmd::dpa4c
