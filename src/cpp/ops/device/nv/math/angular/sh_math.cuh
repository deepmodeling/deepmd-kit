// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cuda_runtime.h>
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#include <cuda/annotated_ptr>
#endif

namespace deepmd {

template <int Width>
struct alignas(Width * sizeof(float)) ChannelPack {
  float x[Width];
};

template <class T>
__device__ __forceinline__ T* streaming(T* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  return cuda::associate_access_property(p, cuda::access_property::streaming{});
#else
  return p;
#endif
}

template <class T>
__device__ __forceinline__ T* persisting(T* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  return cuda::associate_access_property(p,
                                         cuda::access_property::persisting{});
#else
  return p;
#endif
}

template <int L>
__host__ __device__ constexpr int packed_dim() {
  return (L + 1) * (L + 1);
}
template <int L>
__host__ __device__ constexpr int wigner_run() {
  return 3 * packed_dim<L>() - 2;
}
template <int L>
__host__ __device__ constexpr int degree_kernel_size() {
  return packed_dim<L>() + L * L;
}
template <int L>
__host__ __device__ constexpr int reduced_dim() {
  return 3 * L + 1;
}
template <int L>
__host__ __device__ constexpr int red_degree(int r) {
  return r <= L ? r : (r <= 2 * L ? r - L : r - 2 * L);
}

/// Reduced row carrying degree ``l`` at order ``m = 0``.
template <int L>
__host__ __device__ constexpr int row_m0(int l) {
  return l;
}

/// Reduced row carrying degree ``l`` at order ``m = -1`` (``l >= 1``).
template <int L>
__host__ __device__ constexpr int row_mm(int l) {
  return L + l;
}

/// Reduced row carrying degree ``l`` at order ``m = +1`` (``l >= 1``).
template <int L>
__host__ __device__ constexpr int row_mp(int l) {
  return 2 * L + l;
}

// The order blocks represent m = 0, -1, +1. The signed blocks omit
// the scalar coefficient, so adjacent bases are packed_dim<L>() - 1 apart.
template <int L>
__host__ __device__ constexpr int wigner_slot(int block, int coefficient) {
  return block * (packed_dim<L>() - 1) + coefficient;
}

template <int L>
__host__ __device__ constexpr int red_wigner_offset(int r) {
  const int l = red_degree<L>(r);
  return wigner_slot<L>((r > L) + (r > 2 * L), l * l);
}

// Project one channel onto the three selected orders of each degree.
template <typename scalar_t, int L, typename acc_t>
__device__ __forceinline__ void rotate_lane(const acc_t* __restrict__ xr,
                                            const scalar_t* __restrict__ runs,
                                            acc_t* __restrict__ xl,
                                            acc_t scale = acc_t(1)) {
#pragma unroll
  for (int l = 0; l <= L; ++l) {
    const int base = l * l;
    acc_t a0 = acc_t(0), am = acc_t(0), ap = acc_t(0);
#pragma unroll
    for (int j = 0; j < 2 * l + 1; ++j) {
      const acc_t xv = xr[base + j];
      a0 += (acc_t)runs[base + j] * xv;
      if (l >= 1) {
        am += (acc_t)runs[wigner_slot<L>(1, base + j)] * xv;
        ap += (acc_t)runs[wigner_slot<L>(2, base + j)] * xv;
      }
    }
    xl[row_m0<L>(l)] = a0 * scale;
    if (l >= 1) {
      xl[row_mm<L>(l)] = am * scale;
      xl[row_mp<L>(l)] = ap * scale;
    }
  }
}

}  // namespace deepmd
