// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "device/nv/workspace/workspace.h"

namespace deepmd::training {

using workspace::Index;

// Destination order defines the edge axis. Source order maps back to that
// axis, and original maps from that axis to the input displacements.
template <class T>
struct Csr {
  Index nodes, edges;
  T *src, *dst, *src_ptr, *dst_ptr, *src_order, *original;

  static Index size(Index n, Index e) { return 4 * e + 2 * (n + 1); }

  Csr(Index n, Index e, T* data)
      : nodes(n),
        edges(e),
        src(data),
        dst(src + e),
        src_ptr(dst + e),
        dst_ptr(src_ptr + n + 1),
        src_order(dst_ptr + n + 1),
        original(src_order + e) {}
};

struct Graph : Csr<const Index> {
  Index frames, real;
  const Index *type, *frame, *global;
  const float* charge;

  __device__ bool active(Index edge) const { return edge < dst_ptr[real]; }
};

Index build_csr(Csr<Index> graph,
                const Index* index,
                const bool* mask,
                void* scratch,
                cudaStream_t stream);

}  // namespace deepmd::training
