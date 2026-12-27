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
  return r <= L ? r : 1 + (r - L - 1) % L;
}

}  // namespace deepmd
