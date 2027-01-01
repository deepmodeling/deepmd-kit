// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cstdint>

namespace deepmd {

// A frozen table maps model indices to compact rows in increasing order.
inline bool valid_mapped_types(const std::int64_t* types,
                               std::int64_t count,
                               std::int64_t ntypes) {
  std::int64_t previous = -1;
  for (std::int64_t i = 0; i < count; ++i) {
    if (types[i] <= previous || types[i] >= ntypes) {
      return false;
    }
    previous = types[i];
  }
  return true;
}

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

}  // namespace deepmd
