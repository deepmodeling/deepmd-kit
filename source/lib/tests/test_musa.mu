// SPDX-License-Identifier: LGPL-3.0-or-later
#include "gpu_mma_compat.cuh"
#include "gpu_musa.h"
#include "gpu_musa_sqmma.cuh"

static_assert(__MUSA_ARCH__ == 310 && DP_GPU_MMA_M16N8K16);

// One warp. A and B are row-major 16x16 and column-major 16x8.
extern "C" __global__ void test_wmma(const __half* a,
                                     const __half* b,
                                     float* out) {
  const int lane = threadIdx.x;
  __shared__ __align__(16) __half tile[256];
  for (int i = lane; i < 256; i += 32) {
    tile[i] = a[i];
  }
  dp_gpu::sync_group(0xffffffffu);
  uint32_t a0, a1, a2, a3;
  dp_gpu::ldmatrix_x4(a0, a1, a2, a3, tile + (lane % 16) * 16 + (lane / 16) * 8,
                      16);
  const int row = lane / 4;
  const int col = (lane % 4) * 2;
  const __half* rhs = b + row * 16 + col;
  float x = 0, y = 0, z = 0, w = 0;
  dp_gpu::mma_m16n8k16_f16_f32(x, y, z, w, a0, a1, a2, a3,
                               dp_gpu::load_half2(rhs),
                               dp_gpu::load_half2(rhs + 8));
  out[row * 8 + col] = x;
  out[row * 8 + col + 1] = y;
  out[(row + 8) * 8 + col] = z;
  out[(row + 8) * 8 + col + 1] = w;
}

// One squad. Both inputs are contiguous along K.
extern "C" __global__ void test_sqmma(const __half* a,
                                      const __half* b,
                                      float* out) {
  namespace sq = mtmusa::sqmma;
  __shared__ __align__(128) __half lhs[512], rhs[512];
  for (int i = threadIdx.x; i < 512; i += 128) {
    lhs[i] = a[i];
    rhs[i] = b[i];
  }
  __syncthreads();
  sq::sqmmadesc<sq::desc_a, __half> da;
  sq::sqmmadesc<sq::desc_b, __half> db;
  sq::make_sqmma_desc(da, lhs, 16, sq::sg_none);
  sq::make_sqmma_desc(db, rhs, 16, sq::sg_none);
  dp_gpu::SquadTile d;
  sq::fill_fragment(d, 0.f);
  dp_gpu::sqmma_m32n32k16_f16_f32(d, da, db);
  sq::store_matrix_sync(out, d, 32, sq::mem_row_major);
}

extern "C" __global__ void test_warp(float* x, double* y, unsigned* flags) {
  const int i = threadIdx.x;
  dp_gpu::prefetch_global<true>(reinterpret_cast<std::uintptr_t>(x + i));
  dp_gpu::prefetch_global<false>(reinterpret_cast<std::uintptr_t>(y + i));
  const float peer = dp_gpu::group_shfl_xor(0xffffffffu, x[i], 4);
  y[i] = dp_gpu::warp_shfl_xor(y[i], 16);
  float product;
  flags[i] = dp_gpu::subnormal_product(peer, x[i], product);
  x[i] = product;
}

extern "C" __global__ void test_counts(unsigned* count,
                                       unsigned long long* total,
                                       unsigned* flags) {
  dp_gpu::atomic_add_count(count);
  dp_gpu::atomic_add_count(total);
  dp_gpu::atomic_or(flags, 1u << (threadIdx.x & 31));
}
