// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#if __has_include("gpu_mma_compat.cuh")
#include "gpu_mma_compat.cuh"
#else
#include <cuda_fp16.h>

#include <cstdint>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define DP_GPU_MMA_M16N8K16 1
#else
#define DP_GPU_MMA_M16N8K16 0
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 800
#define DP_GPU_MMA_M8N8K4 1
#else
#define DP_GPU_MMA_M8N8K4 0
#endif
#define DP_GPU_MMA_TILE16 DP_GPU_MMA_M16N8K16

namespace dp_gpu {
constexpr int cuda_mma_columns(int ptx_version) {
  return ptx_version >= 80 ? 8 : ptx_version >= 70 ? 4 : 0;
}
#if defined(__CUDA_ARCH__)
constexpr int kTarget = __CUDA_ARCH__ / 10;
#else
constexpr int kTarget = 0;
#endif
constexpr bool kExpandFittingK = kTarget != 86 && kTarget != 89;
constexpr int kSixProductRows = 32;

template <bool L1>
__device__ __forceinline__ void prefetch_global(std::uintptr_t address) {
#if defined(__CUDA_ARCH__)
  if constexpr (L1) {
    asm volatile("prefetch.global.L1 [%0];" ::"l"(address));
  } else {
    asm volatile("prefetch.global.L2 [%0];" ::"l"(address));
  }
#endif
}

__device__ __forceinline__ float group_shfl_xor(unsigned active,
                                                float value,
                                                int mask) {
  return __shfl_xor_sync(active, value, mask, 8);
}

__device__ __forceinline__ void sync_group(unsigned active) {
  __syncwarp(active);
}

__device__ __forceinline__ double warp_shfl_xor(double value, int mask) {
  return __shfl_xor_sync(0xffffffffu, value, mask);
}

__device__ __forceinline__ unsigned atomic_or(unsigned* address,
                                              unsigned value) {
  return atomicOr(address, value);
}

#if DP_GPU_MMA_M16N8K16 && defined(__CUDA_ARCH__)
__device__ __forceinline__ void mma_m16n8k16_f16_f32(float& d0,
                                                     float& d1,
                                                     float& d2,
                                                     float& d3,
                                                     uint32_t a0,
                                                     uint32_t a1,
                                                     uint32_t a2,
                                                     uint32_t a3,
                                                     uint32_t b0,
                                                     uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0,
                                            uint32_t& r1,
                                            uint32_t& r2,
                                            uint32_t& r3,
                                            const void* ptr,
                                            int) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(addr)
      : "memory");
}
#elif DP_GPU_MMA_M8N8K4
__device__ __forceinline__ void mma_m8n8k4_f16_f32(float d[8],
                                                   uint2 a,
                                                   uint2 b) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
        "+f"(d[6]), "+f"(d[7])
      : "r"(a.x), "r"(a.y), "r"(b.x), "r"(b.y));
}
#endif

}  // namespace dp_gpu
#endif
