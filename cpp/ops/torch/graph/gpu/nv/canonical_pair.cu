// SPDX-License-Identifier: LGPL-3.0-or-later
#include "canonical_pair.cuh"

namespace deepmd {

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
                     const float* errors,
                     double* energy) {
  const auto evaluate =
      errors ? launch_pair_energy<1, true> : launch_pair_energy<4>;
  evaluate(stream, owned, ptr, src, compact, vector, types, type_count, mask,
           table, errors, energy);
}

}  // namespace deepmd
