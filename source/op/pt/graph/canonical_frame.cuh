// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cstddef>

namespace deepmd {

#ifdef __CUDACC__
#define DEEPMD_FRAME_INLINE __host__ __device__ __forceinline__
#else
#define DEEPMD_FRAME_INLINE inline
#endif

#if defined(_MSC_VER) && !defined(__CUDACC__)
#define DEEPMD_FRAME_RESTRICT __restrict
#else
#define DEEPMD_FRAME_RESTRICT __restrict__
#endif

namespace detail {
template <typename T>
struct TypeId {
  using type = T;
};
}  // namespace detail

template <typename Index>
struct NodeFrameSpan {
  Index frame;
  Index begin;
};

/// Resolve the frame index of ``node`` from exclusive prefix row pointers.
///
/// Searches ``[0, frame_count)`` for the rightmost frame ``f`` with
/// ``frame_row_ptr[f] <= node``, excluding the end sentinel at
/// ``frame_row_ptr[frame_count]``. Returns ``0`` without dereferencing
/// ``frame_row_ptr`` when ``frame_row_ptr == nullptr || frame_count <= 1``.
template <typename Index>
DEEPMD_FRAME_INLINE Index resolve_node_frame(
    Index node,
    Index frame_count,
    const typename detail::TypeId<Index>::type* DEEPMD_FRAME_RESTRICT
        frame_row_ptr) {
  if (frame_row_ptr == nullptr || frame_count <= 1) {
    return static_cast<Index>(0);
  }
  Index lo = static_cast<Index>(0);
  Index hi = frame_count;
  while (lo + 1 < hi) {
    const Index mid = lo + ((hi - lo) >> 1);
    if (frame_row_ptr[mid] <= node) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return lo;
}

/// Resolve the frame index and starting node offset of ``node``.
///
/// Returns ``{0, 0}`` without dereferencing ``frame_row_ptr`` when
/// ``frame_row_ptr == nullptr || frame_count <= 1``.
template <typename Index>
DEEPMD_FRAME_INLINE NodeFrameSpan<Index> resolve_node_frame_span(
    Index node,
    Index frame_count,
    const typename detail::TypeId<Index>::type* DEEPMD_FRAME_RESTRICT
        frame_row_ptr) {
  if (frame_row_ptr == nullptr || frame_count <= 1) {
    return {static_cast<Index>(0), static_cast<Index>(0)};
  }
  const Index frame = resolve_node_frame(node, frame_count, frame_row_ptr);
  return {frame, frame_row_ptr[frame]};
}

/// Return whether ``node`` is a rank-local owned atom within its frame span.
template <typename Index>
DEEPMD_FRAME_INLINE bool node_is_local_owned(
    Index node,
    NodeFrameSpan<Index> span,
    const typename detail::TypeId<Index>::type* DEEPMD_FRAME_RESTRICT n_local,
    bool type_valid) {
  return type_valid && (node - span.begin) < n_local[span.frame];
}

#undef DEEPMD_FRAME_RESTRICT
#undef DEEPMD_FRAME_INLINE

}  // namespace deepmd
