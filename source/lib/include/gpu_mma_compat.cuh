// SPDX-License-Identifier: LGPL-3.0-or-later
// Thin device-primitive adapters for the split-product fitting kernels.
//
// The fitting math and its numerical policy live in code shared by every
// backend; only the matrix/warp primitives and the subnormal policy boundary
// differ between architectures.  CUDA PTX is confined to this header, so a
// port adds a backend block here instead of touching the algorithm.
#pragma once

#include <cfloat>
#include <cmath>
#include <cstdint>

#if defined(__MUSA_ARCH__) || defined(__MUSACC__)
#include <musa_fp16.h>
#else
#include <cuda_fp16.h>
#endif

// The frozen weight stride and the device instruction must agree even
// when a newer GPU executes an older PTX image. ptxVersion uses tens.
#define DP_GPU_CUDA_MMA_COLUMNS(ptx) ((ptx) >= 80 ? 8 : (ptx) >= 70 ? 4 : 0)
#if (defined(__CUDA_ARCH__) &&                            \
     DP_GPU_CUDA_MMA_COLUMNS(__CUDA_ARCH__ / 10) == 8) || \
    (defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310)
#define DP_GPU_MMA_M16N8K16 1
#define DP_GPU_MMA_M8N8K4 0
#elif defined(__CUDA_ARCH__) && DP_GPU_CUDA_MMA_COLUMNS(__CUDA_ARCH__ / 10) == 4
#define DP_GPU_MMA_M16N8K16 0
#define DP_GPU_MMA_M8N8K4 1
#else
#define DP_GPU_MMA_M16N8K16 0
#define DP_GPU_MMA_M8N8K4 0
#endif
#define DP_GPU_MMA_TILE16 DP_GPU_MMA_M16N8K16

namespace dp_gpu {

constexpr int cuda_mma_columns(int ptx_version) {
  return DP_GPU_CUDA_MMA_COLUMNS(ptx_version);
}
#undef DP_GPU_CUDA_MMA_COLUMNS

// Device-specific register budgets for the paired fitting and image scans.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890)
constexpr bool kExpandFittingK = false;
#else
constexpr bool kExpandFittingK = true;
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
constexpr bool kWideAdjointRegisters = true;
#else
constexpr bool kWideAdjointRegisters = false;
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
constexpr bool kFourLaneImages = true;
#else
constexpr bool kFourLaneImages = false;
#endif

// The scan can issue an optional cache hint on CUDA. Other devices load
// each line on first use, without changing any memory dependency.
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

// A six-product 32-row tile needs three live FP32 accumulator fragments.
// Limit simultaneous panels on targets with a smaller register budget.
#if defined(__MUSA_ARCH__)
constexpr int kSixProductRows = 16;
#else
constexpr int kSixProductRows = 32;
#endif

#if defined(__MUSA_ARCH__)
constexpr int kTensorFittingMinBlocks = 1;
#elif DP_GPU_MMA_M16N8K16
constexpr int kTensorFittingMinBlocks = 3;
#else
constexpr int kTensorFittingMinBlocks = 2;
#endif

// An external seed can restore the scale of a small cotangent. Inspect
// each channel before contraction, with FP32 flush-to-zero disabled.
__device__ __forceinline__ bool subnormal_product(float a,
                                                  float b,
                                                  float& product) {
  product = a * b;
  return a != 0.f && b != 0.f && fabsf(product) < FLT_MIN;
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

__device__ __forceinline__ unsigned atomic_add_count(unsigned* address) {
  return atomicAdd(address, 1u);
}

__device__ __forceinline__ unsigned atomic_or(unsigned* address,
                                              unsigned value) {
  return atomicOr(address, value);
}

__device__ __forceinline__ unsigned long long atomic_add_count(
    unsigned long long* address) {
  return atomicAdd(address, 1ull);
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
#elif DP_GPU_MMA_M16N8K16 && defined(__MUSA_ARCH__)
// MUSA mp_31 exposes the same m16n8k16 FP16-to-FP32 register contract.  The
// operand fragments are loaded directly from shared memory in the m16n8k16
// layout, avoiding an ldmatrix emulation.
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
  int d[4] = {__float_as_int(d0), __float_as_int(d1), __float_as_int(d2),
              __float_as_int(d3)};
  int a[4] = {static_cast<int>(a0), static_cast<int>(a1), static_cast<int>(a2),
              static_cast<int>(a3)};
  int b[2] = {static_cast<int>(b0), static_cast<int>(b1)};
  __musa_wmma_m16n8k16_mma(d, a, b, d, 0, 0, 0, 0, 0, 1, 2);
  d0 = __int_as_float(d[0]);
  d1 = __int_as_float(d[1]);
  d2 = __int_as_float(d[2]);
  d3 = __int_as_float(d[3]);
}

__device__ __forceinline__ uint32_t load_half2(const __half* ptr) {
  return *reinterpret_cast<const uint32_t*>(ptr);
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0,
                                            uint32_t& r1,
                                            uint32_t& r2,
                                            uint32_t& r3,
                                            const void* ptr,
                                            int stride) {
  const int lane = threadIdx.x & 31;
  const __half* here = static_cast<const __half*>(ptr);
  const __half* base = here - (lane & 15) * stride - ((lane >> 4) * 8);
  const int row = lane >> 2;
  const int col = (lane & 3) * 2;
  r0 = load_half2(base + row * stride + col);
  r1 = load_half2(base + (row + 8) * stride + col);
  r2 = load_half2(base + row * stride + col + 8);
  r3 = load_half2(base + (row + 8) * stride + col + 8);
}
#endif

#if DP_GPU_MMA_M8N8K4 && defined(__CUDA_ARCH__)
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
