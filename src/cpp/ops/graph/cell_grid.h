// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#ifdef __CUDACC__
#define DP_GRID_INLINE __host__ __device__ __forceinline__
#else
#define DP_GRID_INLINE inline
#endif

namespace deepmd::graph {

// Periodic coordinates are fractional. Open coordinates are Cartesian with
// the lower corner at origin. Each slab is at least one cutoff thick unless
// the entire axis fits in one slab, which can require several periodic images.
template <class Index>
struct CellGrid {
  Index divisions[3] = {};
  Index reach[3] = {};
  double origin[3] = {};
  double scale[3] = {};

  // Coarsening widens slabs. Bound each axis before conversion and the
  // product before allocation, including for a large region of vacuum.
  DP_GRID_INLINE void subdivide(const double span[3],
                                double radius,
                                Index limit,
                                bool periodic) {
    for (int k = 0; k < 3; ++k) {
      const double n = span[k] / radius;
      divisions[k] = n > 1 ? (n < limit ? static_cast<Index>(n) : limit) : 1;
    }
    while (divisions[0] > limit / divisions[1] / divisions[2]) {
      int k = divisions[1] > divisions[0] ? 1 : 0;
      k = divisions[2] > divisions[k] ? 2 : k;
      divisions[k] /= 2;
    }
    for (int k = 0; k < 3; ++k) {
      const auto n = divisions[k];
      scale[k] = periodic ? n : (n > 1 ? n / span[k] : 0);
      reach[k] = periodic || n > 1 ? 1 : 0;
    }
  }

  DP_GRID_INLINE Index count() const {
    return divisions[0] * divisions[1] * divisions[2];
  }

  DP_GRID_INLINE Index bin(double position, int axis) const {
    const double x = (position - origin[axis]) * scale[axis];
    const Index n = divisions[axis];
    return x > 0 ? (x < n ? static_cast<Index>(x) : n - 1) : 0;
  }

  // Each visit identifies one physical bin and its lattice translation.
  template <class Visit>
  DP_GRID_INLINE void visit(const Index* home,
                            bool periodic,
                            const Visit& accept) const {
    for (Index a = -reach[0]; a <= reach[0]; ++a) {
      Index ix;
      const auto x = neighbor(home[0] + a, 0, periodic, ix);
      if (x < 0) {
        continue;
      }
      for (Index b = -reach[1]; b <= reach[1]; ++b) {
        Index iy;
        const auto y = neighbor(home[1] + b, 1, periodic, iy);
        if (y < 0) {
          continue;
        }
        for (Index c = -reach[2]; c <= reach[2]; ++c) {
          Index iz;
          const auto z = neighbor(home[2] + c, 2, periodic, iz);
          if (z >= 0) {
            accept((x * divisions[1] + y) * divisions[2] + z, ix, iy, iz);
          }
        }
      }
    }
  }

 private:
  // Only a single-slab axis can wrap more than once. A negative return
  // value denotes a bin beyond an open boundary.
  DP_GRID_INLINE Index neighbor(Index raw,
                                int axis,
                                bool periodic,
                                Index& image) const {
    const Index n = divisions[axis];
    image = 0;
    if (raw >= 0 && raw < n) {
      return raw;
    }
    if (!periodic) {
      return -1;
    }
    image = n == 1 ? raw : (raw < 0 ? -1 : 1);
    return raw - image * n;
  }
};

}  // namespace deepmd::graph

#undef DP_GRID_INLINE
