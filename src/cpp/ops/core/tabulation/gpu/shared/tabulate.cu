#include <math.h>

#include "device.h"
#include "tabulate.h"
#include "tabulate_gpu.cuh"
#include "tabulation/spline.h"

namespace spline = deepmd::spline;

#define MM 4
#define KK 4
#if DEEPMD_USE_CUDA
#define WARP_SIZE 32
#elif DEEPMD_USE_ROCM
// See https://github.com/pytorch/pytorch/pull/64302
#define WARP_SIZE warpSize  // = 64 or 32 (Defined in hip_runtime.h)
#else
#error "should not touch here"
#endif
#define FULL_MASK 0xffffffff

#if DEEPMD_USE_CUDA
#define GPU_DYNAMIC_SHARED_MEM_DECL(TYPE, NAME) extern __shared__ TYPE NAME[]
#elif DEEPMD_USE_ROCM
#define GPU_DYNAMIC_SHARED_MEM_DECL(TYPE, NAME) HIP_DYNAMIC_SHARED(TYPE, NAME)
#else
#error "should not touch here"
#endif

// Copyright 2017 The TensorFlow Authors.
// Licensed under the Apache License, Version 2.0
template <typename T>
__device__ T
GpuShuffleSync(unsigned mask, T value, int src_lane, int width = warpSize) {
#if DEEPMD_USE_CUDA
  return __shfl_sync(mask, value, src_lane, width);
#elif DEEPMD_USE_ROCM
  return __shfl(value, src_lane, width);
#else
#error "should not touch here"
#endif
}

__device__ void GpuSyncThreads() {
#if DEEPMD_USE_CUDA
  __syncwarp();
#elif DEEPMD_USE_ROCM
  __syncthreads();
#else
#error "should not touch here"
#endif
}

template <typename FPTYPE>
__forceinline__ __device__ void load_polynomial_params(
    FPTYPE var[6],
    const FPTYPE* table,
    const int& table_idx,
    const int& idx,
    const int& last_layer_size) {
  var[0] = table[table_idx * last_layer_size * 6 + idx * 6 + 0];
  var[1] = table[table_idx * last_layer_size * 6 + idx * 6 + 1];
  var[2] = table[table_idx * last_layer_size * 6 + idx * 6 + 2];
  var[3] = table[table_idx * last_layer_size * 6 + idx * 6 + 3];
  var[4] = table[table_idx * last_layer_size * 6 + idx * 6 + 4];
  var[5] = table[table_idx * last_layer_size * 6 + idx * 6 + 5];
}

template <typename FPTYPE>
__forceinline__ __device__ void warp_reduce(FPTYPE& val) {
  for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
#if DEEPMD_USE_CUDA
    val += __shfl_down_sync(FULL_MASK, val, offset);
#elif DEEPMD_USE_ROCM
    val += __shfl_down(val, offset);
#else
#error "should not touch here"
#endif
  }
}

template <typename FPTYPE, int MTILE, int KTILE>
__global__ void tabulate_fusion_se_a_fifth_order_polynomial(
    FPTYPE* out,
    const FPTYPE* table,
    const FPTYPE* em_x,
    const FPTYPE* em,
    const FPTYPE* two_embed,
    const FPTYPE lower,
    const FPTYPE upper,
    const FPTYPE max,
    const FPTYPE stride0,
    const FPTYPE stride1,
    const int nnei,
    const int last_layer_size,
    const bool is_sorted) {
  bool enable_se_atten = two_embed != nullptr;
#if DEEPMD_USE_ROCM
  GPU_DYNAMIC_SHARED_MEM_DECL(int, _data)
#endif
  const int_64 block_idx = blockIdx.x;  // nloc
  const int thread_idx = blockIdx.y * blockDim.x + threadIdx.x;
  if (thread_idx >= last_layer_size) {
    return;
  }
  FPTYPE ago = GpuShuffleSync(0xffffffff, em_x[block_idx * nnei + nnei - 1], 0);
  bool unloop = false;
  int breakpoint = nnei - 1;
#if DEEPMD_USE_CUDA
  FPTYPE sum[MTILE] = {(FPTYPE)0.};
#elif DEEPMD_USE_ROCM
  FPTYPE* iteratorC = (FPTYPE*)&_data[0];
  for (int kk = 0; kk < MTILE; kk++) {
    iteratorC[kk * last_layer_size + thread_idx] = (FPTYPE)0.;
  }
  __syncthreads();
#else
#error "should not touch here"
#endif
  int mark_table_idx = -1;
  FPTYPE var[6];
  for (int ii = 0; ii < nnei; ii++) {
    const FPTYPE xx = em_x[block_idx * nnei + ii];
    const int em_base = block_idx * nnei * MTILE + ii * MTILE;
    if (xx == ago && em[em_base + 1] == 0. && em[em_base + 2] == 0. &&
        em[em_base + 3] == 0. && is_sorted) {
      unloop = true;
      breakpoint = ii;
    }
    const auto point = spline::locate<spline::Grid::Radial>(
        xx, lower, upper, max, stride0, stride1);
    if (point.index != mark_table_idx) {
      load_polynomial_params(var, table, point.index, thread_idx,
                             last_layer_size);
    }
    FPTYPE res = point.value(var);
    if (enable_se_atten) {
      FPTYPE t = two_embed[block_idx * nnei * last_layer_size +
                           ii * last_layer_size + thread_idx];
      res = res * t + res;
    }

    for (int kk = 0; kk < MTILE; kk++) {
#if DEEPMD_USE_CUDA
      sum[kk]
#elif DEEPMD_USE_ROCM
      iteratorC[kk * last_layer_size + thread_idx]
#else
#error "should not touch here"
#endif
          += (nnei - breakpoint) * em[em_base + kk] * res;
    }
    if (unloop) {
      break;
    }
    mark_table_idx = point.index;
  }
  for (int ii = 0; ii < MTILE; ii++) {
    out[block_idx * MTILE * last_layer_size + ii * last_layer_size +
        thread_idx] =
#if DEEPMD_USE_CUDA
        sum[ii];
#elif DEEPMD_USE_ROCM
        iteratorC[ii * last_layer_size + thread_idx];
#else
#error "should not touch here"
#endif
  }
}

template <typename FPTYPE, int MTILE, int KTILE, bool CACHE_DY>
__global__ void tabulate_fusion_se_a_grad_fifth_order_polynomial(
    FPTYPE* dy_dem_x,
    FPTYPE* dy_dem,
    FPTYPE* dy_dtwo,
    const FPTYPE* table,
    const FPTYPE* em_x,
    const FPTYPE* em,
    const FPTYPE* two_embed,
    const FPTYPE* dy,
    const FPTYPE lower,
    const FPTYPE upper,
    const FPTYPE max,
    const FPTYPE stride0,
    const FPTYPE stride1,
    const int nnei,
    const int last_layer_size,
    const bool is_sorted) {
  bool enable_se_atten = two_embed != nullptr;
  GPU_DYNAMIC_SHARED_MEM_DECL(int, _data);
  const int_64 block_idx = blockIdx.x;  // nloc
  const int thread_idx = threadIdx.x;   // KTILE * WARP_SIZE, usually 128 here~
  int warp_idx = GpuShuffleSync(0xffffffff, threadIdx.x / WARP_SIZE, 0);
  int lane_idx = threadIdx.x % WARP_SIZE;
  __shared__ int breakpoint;
  const FPTYPE* iteratorA = dy + block_idx * MTILE * last_layer_size;
  if (CACHE_DY) {
    FPTYPE* shared_dy = (FPTYPE*)&_data[0];
    for (int ii = 0; ii < MTILE; ii++) {
      for (int jj = thread_idx; jj < last_layer_size; jj += blockDim.x) {
        shared_dy[ii * last_layer_size + jj] =
            iteratorA[ii * last_layer_size + jj];
      }
    }
    __syncthreads();
    iteratorA = shared_dy;
  }
  // Sorted padding must be folded at the first sentinel for the whole atom,
  // exactly as in the sequential CPU implementation. A warp-local search can
  // select several later sentinels because neighbor indices are striped over
  // KTILE warps, producing duplicate tail contributions and overlapping
  // dy_dtwo writes.
  if (thread_idx == 0) {
    breakpoint = nnei;  // nnei means that no padding sentinel was found.
    if (is_sorted) {
      const FPTYPE ago = em_x[block_idx * nnei + nnei - 1];
      for (int ii = 0; ii < nnei; ++ii) {
        const int em_base = block_idx * nnei * MTILE + ii * MTILE;
        if (ago == em_x[block_idx * nnei + ii] && em[em_base + 1] == 0. &&
            em[em_base + 2] == 0. && em[em_base + 3] == 0.) {
          breakpoint = ii;
          break;
        }
      }
    }
  }
  __syncthreads();

  // Keep the tile loop uniform across the block. GpuSyncThreads is a warp
  // barrier on CUDA but a block barrier on ROCm, so warp-specific early exits
  // would deadlock HIP when the shared breakpoint falls inside a tile.
  for (int tile = 0; tile < nnei && tile <= breakpoint; tile += KTILE) {
    const int ii = tile + warp_idx;
    const bool active = ii < nnei && ii <= breakpoint;
    const int em_base = block_idx * nnei * MTILE + ii * MTILE;
    FPTYPE Csub = (FPTYPE)0.;
    FPTYPE sum[MTILE] = {(FPTYPE)0.};
    if (active) {
      const int repeat_count = ii == breakpoint ? nnei - breakpoint : 1;
      const FPTYPE xx = em_x[block_idx * nnei + ii];
      FPTYPE reg_em[MTILE];
      for (int kk = 0; kk < MTILE; ++kk) {
        reg_em[kk] = em[em_base + kk];
      }
      const auto point = spline::locate<spline::Grid::Radial>(
          xx, lower, upper, max, stride0, stride1);

      FPTYPE var[6];
      for (int jj = lane_idx; jj < last_layer_size; jj += WARP_SIZE) {
        load_polynomial_params(var, table, point.index, jj, last_layer_size);
        FPTYPE res_grad = point.slope(var);
        FPTYPE res = point.value(var);
        FPTYPE oldres = res;
        FPTYPE t;
        if (enable_se_atten) {
          t = two_embed[block_idx * nnei * last_layer_size +
                        ii * last_layer_size + jj];
          res = res * t + res;
        }

        for (int kk = 0; kk < MTILE; kk++) {
          sum[kk] += repeat_count * iteratorA[kk * last_layer_size + jj] * res;
        }
        res = (FPTYPE)0.;
        for (int kk = 0; kk < MTILE; ++kk) {
          res += reg_em[kk] * iteratorA[kk * last_layer_size + jj];
        }
        Csub +=
            repeat_count * res_grad * (enable_se_atten ? res * t + res : res);
        if (enable_se_atten) {
          // Forward folds the complete padding tail using only this first
          // sentinel's two-embedding value. Its gradient therefore owns the
          // full repeat count; later padding entries are independent of the
          // folded output and keep the zero written before the launch.
          dy_dtwo[block_idx * nnei * last_layer_size + ii * last_layer_size +
                  jj] = repeat_count * oldres * res;
        }
      }
    }
    GpuSyncThreads();
    if (active) {
      for (int kk = 0; kk < MTILE; kk++) {
        warp_reduce(sum[kk]);
      }
      warp_reduce(Csub);
      if (lane_idx == 0) {
        for (int kk = 0; kk < MTILE; kk++) {
          dy_dem[em_base + kk] = sum[kk];
        }
        dy_dem_x[block_idx * nnei + ii] = Csub;
      }
    }
  }
}

template <typename FPTYPE, int MTILE, int KTILE>
__global__ void tabulate_fusion_se_a_grad_grad_fifth_order_polynomial(
    FPTYPE* dz_dy,
    const FPTYPE* table,
    const FPTYPE* em_x,
    const FPTYPE* em,
    const FPTYPE* two_embed,
    const FPTYPE* dz_dy_dem_x,
    const FPTYPE* dz_dy_dem,
    const FPTYPE* dz_dy_dtwo,
    const FPTYPE lower,
    const FPTYPE upper,
    const FPTYPE max,
    const FPTYPE stride0,
    const FPTYPE stride1,
    const int nnei,
    const int last_layer_size,
    const bool is_sorted) {
  bool enable_se_atten = two_embed != nullptr;
  GPU_DYNAMIC_SHARED_MEM_DECL(int, _data);
  const int_64 block_idx = blockIdx.x;  // nloc
  const int thread_idx = blockIdx.y * blockDim.x + threadIdx.x;
  if (thread_idx >= last_layer_size) {
    return;
  }
  FPTYPE ago = GpuShuffleSync(0xffffffff, em_x[block_idx * nnei + nnei - 1], 0);
  bool unloop = false;
  int breakpoint = nnei - 1;
#if DEEPMD_USE_CUDA
  FPTYPE sum[MTILE] = {(FPTYPE)0.};
#elif DEEPMD_USE_ROCM
  FPTYPE* iteratorC = (FPTYPE*)&_data[0];
  for (int kk = 0; kk < MTILE; kk++) {
    iteratorC[kk * last_layer_size + thread_idx] = (FPTYPE)0.;
  }
  __syncthreads();
#else
#error "should not touch here"
#endif

  int mark_table_idx = -1;
  FPTYPE var[6];
  for (int ii = 0; ii < nnei; ii++) {
    const FPTYPE xx = em_x[block_idx * nnei + ii];
    FPTYPE dz_xx = dz_dy_dem_x[block_idx * nnei + ii];
    const int em_base = block_idx * nnei * MTILE + ii * MTILE;
    if (xx == ago && em[em_base + 1] == 0. && em[em_base + 2] == 0. &&
        em[em_base + 3] == 0. && is_sorted) {
      unloop = true;
      breakpoint = ii;
    }
    const auto point = spline::locate<spline::Grid::Radial>(
        xx, lower, upper, max, stride0, stride1);
    if (point.index != mark_table_idx) {
      load_polynomial_params(var, table, point.index, thread_idx,
                             last_layer_size);
    }

    FPTYPE res_grad = point.slope(var);
    FPTYPE res = point.value(var);
    FPTYPE two_grad = 0.;
    if (enable_se_atten) {
      FPTYPE t = two_embed[block_idx * nnei * last_layer_size +
                           ii * last_layer_size + thread_idx];
      // For sorted padding, only the first sentinel has a nonzero
      // two-embedding gradient. The repeat factor below applies its full tail
      // multiplicity to this cotangent.
      two_grad = dz_dy_dtwo[block_idx * nnei * last_layer_size +
                            ii * last_layer_size + thread_idx] *
                 res;
      res += res * t;
      res_grad += res_grad * t;
    }

    /*
     * `dz_dy`(or `iteratorC`) represents the derivative of the variable `out`
     * in the function `tabulate_fusion_se_a_fifth_order_polynomial`.
     *
     * The expression `em[em_index] * res_grad * dz_xx + dz_dy_dem[em_index] *
     * res` utilizes the product rule of derivatives: `(f * g)' = f' * g + f *
     * g'`.
     *
     * This expression can be alternatively expressed as:
     * `dz_dy_dem[em_index] * res + em[em_index] * (res_grad * dz_xx)`.
     * Note that we can refer to `dz_dy_dem` as `em'`
     *
     * Therefore, we can rewrite this expression as: `em' * res + em * res'`,
     * where `em'` is the derivative of `em` and `res'` is the derivative of
     * `res`. Additionally, `res'` can be further represented as: `res_grad *
     * dz_xx`.
     *
     * If `enable_se_atten` is true, `res` will be `res * t + res`, and `res'`
     * will become `(res_grad * t + res_grad) * dz_xx`.
     */
    for (int kk = 0; kk < MTILE; kk++) {
      int em_index = block_idx * nnei * MTILE + ii * MTILE + kk;
#if DEEPMD_USE_CUDA
      sum[kk] +=
#elif DEEPMD_USE_ROCM
      iteratorC[kk * last_layer_size + thread_idx] +=
#else
#error "should not touch here"
#endif
          (nnei - breakpoint) * (em[em_index] * (res_grad * dz_xx + two_grad) +
                                 dz_dy_dem[em_index] * res);
    }
    mark_table_idx = point.index;
    if (unloop) {
      break;
    }
  }
  for (int ii = 0; ii < MTILE; ii++) {
    dz_dy[block_idx * MTILE * last_layer_size + ii * last_layer_size +
          thread_idx] =
#if DEEPMD_USE_CUDA
        sum[ii];
#elif DEEPMD_USE_ROCM
        iteratorC[ii * last_layer_size + thread_idx];
#else
#error "should not touch here"
#endif
  }
}

template <typename FPTYPE, int MTILE, int KTILE>
__global__ void tabulate_fusion_se_t_fifth_order_polynomial(
    FPTYPE* out,
    const FPTYPE* table,
    const FPTYPE* em_x,
    const FPTYPE* em,
    const FPTYPE lower,
    const FPTYPE upper,
    const FPTYPE max,
    const FPTYPE stride0,
    const FPTYPE stride1,
    const int nnei_i,
    const int nnei_j,
    const int last_layer_size) {
  const int_64 block_idx = blockIdx.x;  // nloc
  const int thread_idx = threadIdx.x;   // last_layer_size

  FPTYPE sum = (FPTYPE)0.;
  for (int ii = 0; ii < nnei_i; ii++) {
    FPTYPE var[6];
    int mark_table_idx = -1;
    for (int jj = 0; jj < nnei_j; jj++) {
      const int_64 pair = block_idx * nnei_i * nnei_j + ii * nnei_j + jj;
      const FPTYPE xx = em_x[pair];
      const FPTYPE weight = em[pair];
      const auto point = spline::locate<spline::Grid::Angular>(
          xx, lower, upper, max, stride0, stride1);
      if (point.index != mark_table_idx) {
        load_polynomial_params(var, table, point.index, thread_idx,
                               last_layer_size);
      }
      FPTYPE res = point.value(var);

      sum += weight * res;
      mark_table_idx = point.index;
    }
  }
  out[block_idx * last_layer_size + thread_idx] = sum;
}

template <typename FPTYPE, int MTILE, int KTILE>
__global__ void tabulate_fusion_se_t_grad_fifth_order_polynomial(
    FPTYPE* dy_dem_x,
    FPTYPE* dy_dem,
    const FPTYPE* table,
    const FPTYPE* em_x,
    const FPTYPE* em,
    const FPTYPE* dy,
    const FPTYPE lower,
    const FPTYPE upper,
    const FPTYPE max,
    const FPTYPE stride0,
    const FPTYPE stride1,
    const int nnei_i,
    const int nnei_j,
    const int last_layer_size) {
  GPU_DYNAMIC_SHARED_MEM_DECL(int, _data);
  const int_64 block_idx = blockIdx.x;  // nloc
  const int thread_idx = threadIdx.x;   // KTILE * WARP_SIZE, usually 128 here~
  int warp_idx = GpuShuffleSync(0xffffffff, threadIdx.x / WARP_SIZE, 0);
  int lane_idx = threadIdx.x % WARP_SIZE;
  FPTYPE* iteratorA = (FPTYPE*)&_data[0];  // dy
  for (int ii = thread_idx; ii < last_layer_size; ii += blockDim.x) {
    iteratorA[ii] = dy[block_idx * last_layer_size + ii];
  }
  __syncthreads();

  for (int ii = 0; ii < nnei_i; ii++) {
    // GpuSyncThreads is block-wide on ROCm, so every wavefront must execute
    // the same number of tile iterations even when the last tile is partial.
    for (int tile = 0; tile < nnei_j; tile += KTILE) {
      const int jj = tile + warp_idx;
      const bool active = jj < nnei_j;
      FPTYPE sum = (FPTYPE)0.;
      FPTYPE Csub = (FPTYPE)0.;
      if (active) {
        const int_64 pair = block_idx * nnei_i * nnei_j + ii * nnei_j + jj;
        const FPTYPE xx = em_x[pair];
        const FPTYPE weight = em[pair];
        const auto point = spline::locate<spline::Grid::Angular>(
            xx, lower, upper, max, stride0, stride1);
        for (int kk = lane_idx; kk < last_layer_size; kk += WARP_SIZE) {
          FPTYPE var[6];
          load_polynomial_params(var, table, point.index, kk, last_layer_size);
          FPTYPE res_grad = point.slope(var);
          FPTYPE res = point.value(var);

          sum += iteratorA[kk] * res;
          Csub += iteratorA[kk] * weight * res_grad;
        }
      }
      GpuSyncThreads();
      if (active) {
        warp_reduce(sum);
        warp_reduce(Csub);
        if (lane_idx == 0) {
          dy_dem[block_idx * nnei_i * nnei_j + ii * nnei_j + jj] = sum;
          dy_dem_x[block_idx * nnei_i * nnei_j + ii * nnei_j + jj] = Csub;
        }
      }
    }
  }
}

template <typename FPTYPE, int MTILE, int KTILE>
__global__ void tabulate_fusion_se_t_grad_grad_fifth_order_polynomial(
    FPTYPE* dz_dy,
    const FPTYPE* table,
    const FPTYPE* em_x,
    const FPTYPE* em,
    const FPTYPE* dz_dy_dem_x,
    const FPTYPE* dz_dy_dem,
    const FPTYPE lower,
    const FPTYPE upper,
    const FPTYPE max,
    const FPTYPE stride0,
    const FPTYPE stride1,
    const int nnei_i,
    const int nnei_j,
    const int last_layer_size) {
  const int_64 block_idx = blockIdx.x;  // nloc
  const int thread_idx = threadIdx.x;   // last_layer_size

  FPTYPE sum = (FPTYPE)0.;
  for (int ii = 0; ii < nnei_i; ii++) {
    int mark_table_idx = -1;
    // The cached table index and coefficients must have the same lifetime.
    // Keeping var outside the neighbor loop makes a cache hit reuse initialized
    // coefficients instead of a newly scoped, uninitialized local array.
    FPTYPE var[6];
    for (int jj = 0; jj < nnei_j; jj++) {
      const int_64 pair = block_idx * nnei_i * nnei_j + ii * nnei_j + jj;
      const FPTYPE xx = em_x[pair];
      const FPTYPE weight = em[pair];
      const FPTYPE dz_xx = dz_dy_dem_x[pair];
      const FPTYPE dz_em = dz_dy_dem[pair];

      const auto point = spline::locate<spline::Grid::Angular>(
          xx, lower, upper, max, stride0, stride1);
      if (point.index != mark_table_idx) {
        load_polynomial_params(var, table, point.index, thread_idx,
                               last_layer_size);
      }
      FPTYPE res_grad = point.slope(var);
      FPTYPE res = point.value(var);

      sum += (weight * res_grad * dz_xx + dz_em * res);
      mark_table_idx = point.index;
    }
  }
  dz_dy[block_idx * last_layer_size + thread_idx] = sum;
}

// SE-T-TEBD preserves both neighbor axes. A flattened pair index addresses
// the scalar spline input and the corresponding contiguous row of channels.
template <typename FPTYPE>
__global__ void tabulate_fusion_se_t_tebd_fifth_order_polynomial(
    FPTYPE* out,
    const FPTYPE* table,
    const FPTYPE* em_x,
    const FPTYPE lower,
    const FPTYPE upper,
    const FPTYPE max,
    const FPTYPE stride0,
    const FPTYPE stride1,
    const int last_layer_size,
    const int_64 total_work) {
  for (int_64 i = int_64(blockIdx.x) * blockDim.x + threadIdx.x; i < total_work;
       i += int_64(gridDim.x) * blockDim.x) {
    const auto point = spline::locate<spline::Grid::Angular>(
        em_x[i], lower, upper, max, stride0, stride1);
    const FPTYPE* row = table + 6 * point.index * last_layer_size;
    for (int idx = 0; idx < last_layer_size; ++idx) {
      out[i * last_layer_size + idx] = point.value(row + 6 * idx);
    }
  }
}

template <typename FPTYPE>
__global__ void tabulate_fusion_se_t_tebd_grad_fifth_order_polynomial(
    FPTYPE* dy_dem_x,
    const FPTYPE* table,
    const FPTYPE* em_x,
    const FPTYPE* dy,
    const FPTYPE lower,
    const FPTYPE upper,
    const FPTYPE max,
    const FPTYPE stride0,
    const FPTYPE stride1,
    const int last_layer_size,
    const int_64 total_work) {
  for (int_64 i = int_64(blockIdx.x) * blockDim.x + threadIdx.x; i < total_work;
       i += int_64(gridDim.x) * blockDim.x) {
    const auto point = spline::locate<spline::Grid::Angular>(
        em_x[i], lower, upper, max, stride0, stride1);
    const FPTYPE* row = table + 6 * point.index * last_layer_size;
    FPTYPE sum = 0;
    for (int idx = 0; idx < last_layer_size; ++idx) {
      sum += dy[i * last_layer_size + idx] * point.slope(row + 6 * idx);
    }
    dy_dem_x[i] = sum;
  }
}

template <typename FPTYPE>
__global__ void tabulate_fusion_se_t_tebd_grad_grad_fifth_order_polynomial(
    FPTYPE* dz_dy,
    const FPTYPE* table,
    const FPTYPE* em_x,
    const FPTYPE* dz_dy_dem_x,
    const FPTYPE lower,
    const FPTYPE upper,
    const FPTYPE max,
    const FPTYPE stride0,
    const FPTYPE stride1,
    const int last_layer_size,
    const int_64 total_work) {
  for (int_64 i = int_64(blockIdx.x) * blockDim.x + threadIdx.x; i < total_work;
       i += int_64(gridDim.x) * blockDim.x) {
    const auto point = spline::locate<spline::Grid::Angular>(
        em_x[i], lower, upper, max, stride0, stride1);
    const FPTYPE* row = table + 6 * point.index * last_layer_size;
    for (int idx = 0; idx < last_layer_size; ++idx) {
      dz_dy[i * last_layer_size + idx] =
          dz_dy_dem_x[i] * point.slope(row + 6 * idx);
    }
  }
}

template <typename FPTYPE, int MTILE, int KTILE>
__global__ void tabulate_fusion_se_r_fifth_order_polynomial(
    FPTYPE* out,
    const FPTYPE* table,
    const FPTYPE* em,
    const FPTYPE lower,
    const FPTYPE upper,
    const FPTYPE max,
    const FPTYPE stride0,
    const FPTYPE stride1,
    const int nnei,
    const int last_layer_size) {
  const int_64 block_idx = blockIdx.x;  // nloc
  const int thread_idx = threadIdx.x;   // last_layer_size

  int mark_table_idx = -1;
  FPTYPE var[6];
  for (int ii = 0; ii < nnei; ii++) {
    const FPTYPE xx = em[block_idx * nnei + ii];
    const auto point = spline::locate<spline::Grid::Radial>(
        xx, lower, upper, max, stride0, stride1);
    if (point.index != mark_table_idx) {
      load_polynomial_params(var, table, point.index, thread_idx,
                             last_layer_size);
    }
    out[block_idx * nnei * last_layer_size + ii * last_layer_size +
        thread_idx] = point.value(var);
    mark_table_idx = point.index;
  }
}

template <typename FPTYPE, int MTILE, int KTILE>
__global__ void tabulate_fusion_se_r_grad_fifth_order_polynomial(
    FPTYPE* dy_dem,
    const FPTYPE* table,
    const FPTYPE* em,
    const FPTYPE* dy,
    const FPTYPE lower,
    const FPTYPE upper,
    const FPTYPE max,
    const FPTYPE stride0,
    const FPTYPE stride1,
    const int nnei,
    const int last_layer_size) {
  const int_64 block_idx = blockIdx.x;  // nloc
  const int thread_idx = threadIdx.x;   // KTILE * WARP_SIZE, usually 128 here~
  int warp_idx = GpuShuffleSync(0xffffffff, thread_idx / WARP_SIZE, 0);
  int lane_idx = thread_idx % WARP_SIZE;
  __syncthreads();
  // Keep all wavefronts on uniform control flow around the ROCm block barrier.
  for (int tile = 0; tile < nnei; tile += KTILE) {
    const int ii = tile + warp_idx;
    const bool active = ii < nnei;
    FPTYPE Csub = (FPTYPE)0.;
    if (active) {
      const FPTYPE xx = em[block_idx * nnei + ii];
      const auto point = spline::locate<spline::Grid::Radial>(
          xx, lower, upper, max, stride0, stride1);

      FPTYPE var[6];
      for (int jj = lane_idx; jj < last_layer_size; jj += WARP_SIZE) {
        load_polynomial_params(var, table, point.index, jj, last_layer_size);
        Csub +=
            point.slope(var) *
            dy[block_idx * nnei * last_layer_size + ii * last_layer_size + jj];
      }
    }
    GpuSyncThreads();
    if (active) {
      warp_reduce(Csub);
      if (lane_idx == 0) {
        dy_dem[block_idx * nnei + ii] = Csub;
      }
    }
  }
}

template <typename FPTYPE, int MTILE, int KTILE>
__global__ void tabulate_fusion_se_r_grad_grad_fifth_order_polynomial(
    FPTYPE* dz_dy,
    const FPTYPE* table,
    const FPTYPE* em,
    const FPTYPE* dz_dy_dem,
    const FPTYPE lower,
    const FPTYPE upper,
    const FPTYPE max,
    const FPTYPE stride0,
    const FPTYPE stride1,
    const int nnei,
    const int last_layer_size) {
  const int_64 block_idx = blockIdx.x;  // nloc
  const int thread_idx = threadIdx.x;   // last_layer_size

#if DEEPMD_USE_ROCM
  __syncthreads();
#endif

  int mark_table_idx = -1;
  FPTYPE var[6];
  for (int ii = 0; ii < nnei; ii++) {
    const FPTYPE xx = em[block_idx * nnei + ii];
    const auto point = spline::locate<spline::Grid::Radial>(
        xx, lower, upper, max, stride0, stride1);
    if (point.index != mark_table_idx) {
      load_polynomial_params(var, table, point.index, thread_idx,
                             last_layer_size);
    }
    FPTYPE res_grad = point.slope(var);
    mark_table_idx = point.index;
    dz_dy[block_idx * nnei * last_layer_size + ii * last_layer_size +
          thread_idx] = dz_dy_dem[block_idx * nnei + ii] * res_grad;
  }
}

namespace deepmd {
namespace detail {

namespace {

// Each column accumulates its own basis vector. CUDA keeps that vector in
// registers, so one block per row can exceed the register file for a wide
// table. ROCm shares the full row and requires every lane at its barrier.
struct SeAColumnLaunch {
#if DEEPMD_USE_CUDA
  SeAColumnLaunch(int nloc, int width, size_t)
      : grid(nloc, (width + TPB - 1) / TPB),
        threads(width < TPB ? width : TPB),
        shared_bytes(0) {}
#elif DEEPMD_USE_ROCM
  SeAColumnLaunch(int nloc, int width, size_t column_bytes)
      : grid(nloc), threads(width), shared_bytes(width * column_bytes) {}
#endif

  dim3 grid;
  int threads;
  size_t shared_bytes;
};

}  // namespace

template <typename FPTYPE>
template <int MTILE>
void TabulateSeAGpu<FPTYPE>::launch_forward(FPTYPE* out) const {
  const SeAColumnLaunch launch(nloc, last_layer_size, sizeof(FPTYPE) * MTILE);
  tabulate_fusion_se_a_fifth_order_polynomial<FPTYPE, MTILE, KK>
      <<<launch.grid, launch.threads, launch.shared_bytes, stream>>>(
          out, table, em_x, em, two_embed, table_info[0], table_info[1],
          table_info[2], table_info[3], table_info[4], nnei, last_layer_size,
          is_sorted);
}

#if DEEPMD_USE_CUDA
namespace {

// The static breakpoint also consumes shared memory. The compiler controls its
// alignment, so the runtime attributes determine the usable dynamic capacity.
template <typename Kernel>
bool can_cache_gradient(Kernel kernel, size_t bytes) {
  cudaFuncAttributes attributes;
  DPErrcheck(cudaFuncGetAttributes(&attributes, kernel));
  if (bytes <= static_cast<size_t>(attributes.maxDynamicSharedSizeBytes)) {
    return true;
  }
  int device = 0;
  int limit = 0;
  DPErrcheck(cudaGetDevice(&device));
  DPErrcheck(cudaDeviceGetAttribute(
      &limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
  if (bytes + attributes.sharedSizeBytes > static_cast<size_t>(limit)) {
    return false;
  }
  // All widths opt into the same capacity. Concurrent launches on the same
  // device therefore cannot lower one another's dynamic allowance.
  DPErrcheck(cudaFuncSetAttribute(
      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
      static_cast<int>(limit - attributes.sharedSizeBytes)));
  return true;
}

}  // namespace
#endif

template <typename FPTYPE>
template <int MTILE>
void TabulateSeAGpu<FPTYPE>::launch_grad(FPTYPE* dy_dem_x,
                                         FPTYPE* dy_dem,
                                         FPTYPE* dy_dtwo,
                                         const FPTYPE* dy) const {
  const size_t shared_memory = sizeof(FPTYPE) * MTILE * last_layer_size;
#if DEEPMD_USE_CUDA
  auto kernel =
      tabulate_fusion_se_a_grad_fifth_order_polynomial<FPTYPE, MTILE, KK, true>;
  if (!can_cache_gradient(kernel, shared_memory)) {
    tabulate_fusion_se_a_grad_fifth_order_polynomial<FPTYPE, MTILE, KK, false>
        <<<nloc, KK * WARP_SIZE, 0, stream>>>(
            dy_dem_x, dy_dem, dy_dtwo, table, em_x, em, two_embed, dy,
            table_info[0], table_info[1], table_info[2], table_info[3],
            table_info[4], nnei, last_layer_size, is_sorted);
    return;
  }
#endif
  tabulate_fusion_se_a_grad_fifth_order_polynomial<FPTYPE, MTILE, KK, true>
      <<<nloc, KK * WARP_SIZE, shared_memory, stream>>>(
          dy_dem_x, dy_dem, dy_dtwo, table, em_x, em, two_embed, dy,
          table_info[0], table_info[1], table_info[2], table_info[3],
          table_info[4], nnei, last_layer_size, is_sorted);
}

template <typename FPTYPE>
template <int MTILE>
void TabulateSeAGpu<FPTYPE>::launch_grad_grad(FPTYPE* dz_dy,
                                              const FPTYPE* dz_dy_dem_x,
                                              const FPTYPE* dz_dy_dem,
                                              const FPTYPE* dz_dy_dtwo) const {
  const SeAColumnLaunch launch(nloc, last_layer_size, sizeof(FPTYPE) * MTILE);
  tabulate_fusion_se_a_grad_grad_fifth_order_polynomial<FPTYPE, MTILE, KK>
      <<<launch.grid, launch.threads, launch.shared_bytes, stream>>>(
          dz_dy, table, em_x, em, two_embed, dz_dy_dem_x, dz_dy_dem, dz_dy_dtwo,
          table_info[0], table_info[1], table_info[2], table_info[3],
          table_info[4], nnei, last_layer_size, is_sorted);
}

template <typename FPTYPE>
void TabulateSeAGpu<FPTYPE>::forward(FPTYPE* out) const {
  check_se_a_basis_dimension(ndescrpt);
  if (nloc <= 0) {
    return;
  }
  if (nnei <= 0) {
    // The reduction over an empty neighbor dimension has a non-empty result.
    DPErrcheck(gpuMemsetAsync(
        out, 0, sizeof(FPTYPE) * nloc * ndescrpt * last_layer_size, stream));
    return;
  }
  if (ndescrpt == 4) {
    launch_forward<4>(out);
  } else if (ndescrpt == 9) {
    launch_forward<9>(out);
  } else if (ndescrpt == 16) {
    launch_forward<16>(out);
  } else {
    launch_forward<25>(out);
  }
  DPErrcheck(gpuGetLastError());
}

template <typename FPTYPE>
void TabulateSeAGpu<FPTYPE>::grad(FPTYPE* dy_dem_x,
                                  FPTYPE* dy_dem,
                                  FPTYPE* dy_dtwo,
                                  const FPTYPE* dy) const {
  check_se_a_basis_dimension(ndescrpt);
  if (nloc <= 0 || nnei <= 0) {
    return;
  }
  if (is_sorted) {
    // The folded suffix is independent of every entry after its first
    // sentinel. Unsorted launches write all entries directly.
    const size_t bytes = sizeof(FPTYPE) * nloc * nnei;
    DPErrcheck(gpuMemsetAsync(dy_dem_x, 0, bytes, stream));
    DPErrcheck(gpuMemsetAsync(dy_dem, 0, bytes * ndescrpt, stream));
    if (two_embed != nullptr) {
      DPErrcheck(gpuMemsetAsync(dy_dtwo, 0, bytes * last_layer_size, stream));
    }
  }
  if (ndescrpt == 4) {
    launch_grad<4>(dy_dem_x, dy_dem, dy_dtwo, dy);
  } else if (ndescrpt == 9) {
    launch_grad<9>(dy_dem_x, dy_dem, dy_dtwo, dy);
  } else if (ndescrpt == 16) {
    launch_grad<16>(dy_dem_x, dy_dem, dy_dtwo, dy);
  } else {
    launch_grad<25>(dy_dem_x, dy_dem, dy_dtwo, dy);
  }
  DPErrcheck(gpuGetLastError());
}

template <typename FPTYPE>
void TabulateSeAGpu<FPTYPE>::grad_grad(FPTYPE* dz_dy,
                                       const FPTYPE* dz_dy_dem_x,
                                       const FPTYPE* dz_dy_dem,
                                       const FPTYPE* dz_dy_dtwo) const {
  check_se_a_basis_dimension(ndescrpt);
  if (nloc <= 0) {
    return;
  }
  if (nnei <= 0) {
    // The reduction over an empty neighbor dimension has a non-empty result.
    DPErrcheck(gpuMemsetAsync(
        dz_dy, 0, sizeof(FPTYPE) * nloc * ndescrpt * last_layer_size, stream));
    return;
  }
  if (ndescrpt == 4) {
    launch_grad_grad<4>(dz_dy, dz_dy_dem_x, dz_dy_dem, dz_dy_dtwo);
  } else if (ndescrpt == 9) {
    launch_grad_grad<9>(dz_dy, dz_dy_dem_x, dz_dy_dem, dz_dy_dtwo);
  } else if (ndescrpt == 16) {
    launch_grad_grad<16>(dz_dy, dz_dy_dem_x, dz_dy_dem, dz_dy_dtwo);
  } else {
    launch_grad_grad<25>(dz_dy, dz_dy_dem_x, dz_dy_dem, dz_dy_dtwo);
  }
  DPErrcheck(gpuGetLastError());
}

template <typename FPTYPE>
void TabulateSeTGpu<FPTYPE>::forward(FPTYPE* out) const {
  if (nloc <= 0) {
    return;
  }
  tabulate_fusion_se_t_fifth_order_polynomial<FPTYPE, MM, KK>
      <<<nloc, last_layer_size, 0, stream>>>(
          out, table, em_x, em, table_info[0], table_info[1], table_info[2],
          table_info[3], table_info[4], nnei_i, nnei_j, last_layer_size);
  DPErrcheck(gpuGetLastError());
}

template <typename FPTYPE>
void TabulateSeTGpu<FPTYPE>::grad(FPTYPE* dy_dem_x,
                                  FPTYPE* dy_dem,
                                  const FPTYPE* dy) const {
  if (nloc <= 0 || nnei_i <= 0 || nnei_j <= 0) {
    return;
  }
  tabulate_fusion_se_t_grad_fifth_order_polynomial<FPTYPE, MM, KK>
      <<<nloc, KK * WARP_SIZE, sizeof(FPTYPE) * last_layer_size, stream>>>(
          dy_dem_x, dy_dem, table, em_x, em, dy, table_info[0], table_info[1],
          table_info[2], table_info[3], table_info[4], nnei_i, nnei_j,
          last_layer_size);
  DPErrcheck(gpuGetLastError());
}

template <typename FPTYPE>
void TabulateSeTGpu<FPTYPE>::grad_grad(FPTYPE* dz_dy,
                                       const FPTYPE* dz_dy_dem_x,
                                       const FPTYPE* dz_dy_dem) const {
  if (nloc <= 0) {
    return;
  }
  tabulate_fusion_se_t_grad_grad_fifth_order_polynomial<FPTYPE, MM, KK>
      <<<nloc, last_layer_size, 0, stream>>>(
          dz_dy, table, em_x, em, dz_dy_dem_x, dz_dy_dem, table_info[0],
          table_info[1], table_info[2], table_info[3], table_info[4], nnei_i,
          nnei_j, last_layer_size);
  DPErrcheck(gpuGetLastError());
}

template <typename FPTYPE>
void TabulateSeTGpu<FPTYPE>::forward_tebd(FPTYPE* out) const {
  if (nloc <= 0 || nnei_i <= 0 || nnei_j <= 0) {
    return;
  }
  const int_64 total_work = static_cast<int_64>(nloc) * nnei_i * nnei_j;
  const int num_threads = TPB;
  const int num_blocks = (total_work + num_threads - 1) / num_threads;

  tabulate_fusion_se_t_tebd_fifth_order_polynomial<FPTYPE>
      <<<num_blocks, num_threads, 0, stream>>>(
          out, table, em_x, table_info[0], table_info[1], table_info[2],
          table_info[3], table_info[4], last_layer_size, total_work);
  DPErrcheck(gpuGetLastError());
}

template <typename FPTYPE>
void TabulateSeTGpu<FPTYPE>::grad_tebd(FPTYPE* dy_dem_x,
                                       const FPTYPE* dy) const {
  if (nloc <= 0 || nnei_i <= 0 || nnei_j <= 0) {
    return;
  }
  const int_64 total_work = static_cast<int_64>(nloc) * nnei_i * nnei_j;
  const int num_threads = TPB;
  const int num_blocks = (total_work + num_threads - 1) / num_threads;

  tabulate_fusion_se_t_tebd_grad_fifth_order_polynomial<FPTYPE>
      <<<num_blocks, num_threads, 0, stream>>>(
          dy_dem_x, table, em_x, dy, table_info[0], table_info[1],
          table_info[2], table_info[3], table_info[4], last_layer_size,
          total_work);
  DPErrcheck(gpuGetLastError());
}

template <typename FPTYPE>
void TabulateSeTGpu<FPTYPE>::grad_grad_tebd(FPTYPE* dz_dy,
                                            const FPTYPE* dz_dy_dem_x) const {
  if (nloc <= 0 || nnei_i <= 0 || nnei_j <= 0) {
    return;
  }
  const int_64 total_work = static_cast<int_64>(nloc) * nnei_i * nnei_j;
  const int num_threads = TPB;
  const int num_blocks = (total_work + num_threads - 1) / num_threads;

  tabulate_fusion_se_t_tebd_grad_grad_fifth_order_polynomial<FPTYPE>
      <<<num_blocks, num_threads, 0, stream>>>(
          dz_dy, table, em_x, dz_dy_dem_x, table_info[0], table_info[1],
          table_info[2], table_info[3], table_info[4], last_layer_size,
          total_work);
  DPErrcheck(gpuGetLastError());
}

template <typename FPTYPE>
void TabulateSeRGpu<FPTYPE>::forward(FPTYPE* out) const {
  if (nloc <= 0 || nnei <= 0) {
    return;
  }
  tabulate_fusion_se_r_fifth_order_polynomial<FPTYPE, MM, KK>
      <<<nloc, last_layer_size, 0, stream>>>(
          out, table, em, table_info[0], table_info[1], table_info[2],
          table_info[3], table_info[4], nnei, last_layer_size);
  DPErrcheck(gpuGetLastError());
}

template <typename FPTYPE>
void TabulateSeRGpu<FPTYPE>::grad(FPTYPE* dy_dem, const FPTYPE* dy) const {
  if (nloc <= 0 || nnei <= 0) {
    return;
  }
  tabulate_fusion_se_r_grad_fifth_order_polynomial<FPTYPE, MM, KK>
      <<<nloc, KK * WARP_SIZE, 0, stream>>>(
          dy_dem, table, em, dy, table_info[0], table_info[1], table_info[2],
          table_info[3], table_info[4], nnei, last_layer_size);
  DPErrcheck(gpuGetLastError());
}

template <typename FPTYPE>
void TabulateSeRGpu<FPTYPE>::grad_grad(FPTYPE* dz_dy,
                                       const FPTYPE* dz_dy_dem) const {
  if (nloc <= 0 || nnei <= 0) {
    return;
  }
  tabulate_fusion_se_r_grad_grad_fifth_order_polynomial<FPTYPE, MM, KK>
      <<<nloc, last_layer_size, 0, stream>>>(
          dz_dy, table, em, dz_dy_dem, table_info[0], table_info[1],
          table_info[2], table_info[3], table_info[4], nnei, last_layer_size);
  DPErrcheck(gpuGetLastError());
}

template struct TabulateSeAGpu<float>;
template struct TabulateSeAGpu<double>;
template struct TabulateSeTGpu<float>;
template struct TabulateSeTGpu<double>;
template struct TabulateSeRGpu<float>;
template struct TabulateSeRGpu<double>;

}  // namespace detail

namespace {

// The installed pointer-only ABI has no stream or readiness token. Its callers
// may produce inputs on any stream and consume results immediately on return.
template <typename Launch>
void tabulate_synchronously(Launch launch) {
  DPErrcheck(gpuDeviceSynchronize());
  launch();
  DPErrcheck(gpuDeviceSynchronize());
}

}  // namespace

template <typename FPTYPE>
void tabulate_fusion_se_a_gpu(FPTYPE* out,
                              const FPTYPE* table,
                              const FPTYPE* table_info,
                              const FPTYPE* em_x,
                              const FPTYPE* em,
                              const FPTYPE* two_embed,
                              const int nloc,
                              const int nnei,
                              const int last_layer_size,
                              const bool is_sorted,
                              const int ndescrpt) {
  tabulate_synchronously([&] {
    const detail::TabulateSeAGpu<FPTYPE> op{
        nullptr, table, table_info,      em_x,      em,      two_embed,
        nloc,    nnei,  last_layer_size, is_sorted, ndescrpt};
    op.forward(out);
  });
}

template <typename FPTYPE>
void tabulate_fusion_se_a_grad_gpu(FPTYPE* dy_dem_x,
                                   FPTYPE* dy_dem,
                                   FPTYPE* dy_dtwo,
                                   const FPTYPE* table,
                                   const FPTYPE* table_info,
                                   const FPTYPE* em_x,
                                   const FPTYPE* em,
                                   const FPTYPE* two_embed,
                                   const FPTYPE* dy,
                                   const int nloc,
                                   const int nnei,
                                   const int last_layer_size,
                                   const bool is_sorted,
                                   const int ndescrpt) {
  tabulate_synchronously([&] {
    const detail::TabulateSeAGpu<FPTYPE> op{
        nullptr, table, table_info,      em_x,      em,      two_embed,
        nloc,    nnei,  last_layer_size, is_sorted, ndescrpt};
    op.grad(dy_dem_x, dy_dem, dy_dtwo, dy);
  });
}

template <typename FPTYPE>
void tabulate_fusion_se_a_grad_grad_gpu(FPTYPE* dz_dy,
                                        const FPTYPE* table,
                                        const FPTYPE* table_info,
                                        const FPTYPE* em_x,
                                        const FPTYPE* em,
                                        const FPTYPE* two_embed,
                                        const FPTYPE* dz_dy_dem_x,
                                        const FPTYPE* dz_dy_dem,
                                        const FPTYPE* dz_dy_dtwo,
                                        const int nloc,
                                        const int nnei,
                                        const int last_layer_size,
                                        const bool is_sorted,
                                        const int ndescrpt) {
  tabulate_synchronously([&] {
    const detail::TabulateSeAGpu<FPTYPE> op{
        nullptr, table, table_info,      em_x,      em,      two_embed,
        nloc,    nnei,  last_layer_size, is_sorted, ndescrpt};
    op.grad_grad(dz_dy, dz_dy_dem_x, dz_dy_dem, dz_dy_dtwo);
  });
}

template <typename FPTYPE>
void tabulate_fusion_se_t_gpu(FPTYPE* out,
                              const FPTYPE* table,
                              const FPTYPE* table_info,
                              const FPTYPE* em_x,
                              const FPTYPE* em,
                              const int nloc,
                              const int nnei_i,
                              const int nnei_j,
                              const int last_layer_size) {
  tabulate_synchronously([&] {
    const detail::TabulateSeTGpu<FPTYPE> op{nullptr, table,  table_info,
                                            em_x,    em,     nloc,
                                            nnei_i,  nnei_j, last_layer_size};
    op.forward(out);
  });
}

template <typename FPTYPE>
void tabulate_fusion_se_t_grad_gpu(FPTYPE* dy_dem_x,
                                   FPTYPE* dy_dem,
                                   const FPTYPE* table,
                                   const FPTYPE* table_info,
                                   const FPTYPE* em_x,
                                   const FPTYPE* em,
                                   const FPTYPE* dy,
                                   const int nloc,
                                   const int nnei_i,
                                   const int nnei_j,
                                   const int last_layer_size) {
  tabulate_synchronously([&] {
    const detail::TabulateSeTGpu<FPTYPE> op{nullptr, table,  table_info,
                                            em_x,    em,     nloc,
                                            nnei_i,  nnei_j, last_layer_size};
    op.grad(dy_dem_x, dy_dem, dy);
  });
}

template <typename FPTYPE>
void tabulate_fusion_se_t_grad_grad_gpu(FPTYPE* dz_dy,
                                        const FPTYPE* table,
                                        const FPTYPE* table_info,
                                        const FPTYPE* em_x,
                                        const FPTYPE* em,
                                        const FPTYPE* dz_dy_dem_x,
                                        const FPTYPE* dz_dy_dem,
                                        const int nloc,
                                        const int nnei_i,
                                        const int nnei_j,
                                        const int last_layer_size) {
  tabulate_synchronously([&] {
    const detail::TabulateSeTGpu<FPTYPE> op{nullptr, table,  table_info,
                                            em_x,    em,     nloc,
                                            nnei_i,  nnei_j, last_layer_size};
    op.grad_grad(dz_dy, dz_dy_dem_x, dz_dy_dem);
  });
}

template <typename FPTYPE>
void tabulate_fusion_se_t_tebd_gpu(FPTYPE* out,
                                   const FPTYPE* table,
                                   const FPTYPE* table_info,
                                   const FPTYPE* em_x,
                                   const FPTYPE* em,
                                   const int nloc,
                                   const int nnei_i,
                                   const int nnei_j,
                                   const int last_layer_size) {
  tabulate_synchronously([&] {
    const detail::TabulateSeTGpu<FPTYPE> op{nullptr, table,  table_info,
                                            em_x,    em,     nloc,
                                            nnei_i,  nnei_j, last_layer_size};
    op.forward_tebd(out);
  });
}

template <typename FPTYPE>
void tabulate_fusion_se_t_tebd_grad_gpu(FPTYPE* dy_dem_x,
                                        const FPTYPE* table,
                                        const FPTYPE* table_info,
                                        const FPTYPE* em_x,
                                        const FPTYPE* em,
                                        const FPTYPE* dy,
                                        const int nloc,
                                        const int nnei_i,
                                        const int nnei_j,
                                        const int last_layer_size) {
  tabulate_synchronously([&] {
    const detail::TabulateSeTGpu<FPTYPE> op{nullptr, table,  table_info,
                                            em_x,    em,     nloc,
                                            nnei_i,  nnei_j, last_layer_size};
    op.grad_tebd(dy_dem_x, dy);
  });
}

template <typename FPTYPE>
void tabulate_fusion_se_t_tebd_grad_grad_gpu(FPTYPE* dz_dy,
                                             const FPTYPE* table,
                                             const FPTYPE* table_info,
                                             const FPTYPE* em_x,
                                             const FPTYPE* em,
                                             const FPTYPE* dz_dy_dem_x,
                                             const int nloc,
                                             const int nnei_i,
                                             const int nnei_j,
                                             const int last_layer_size) {
  tabulate_synchronously([&] {
    const detail::TabulateSeTGpu<FPTYPE> op{nullptr, table,  table_info,
                                            em_x,    em,     nloc,
                                            nnei_i,  nnei_j, last_layer_size};
    op.grad_grad_tebd(dz_dy, dz_dy_dem_x);
  });
}

template <typename FPTYPE>
void tabulate_fusion_se_r_gpu(FPTYPE* out,
                              const FPTYPE* table,
                              const FPTYPE* table_info,
                              const FPTYPE* em,
                              const int nloc,
                              const int nnei,
                              const int last_layer_size) {
  tabulate_synchronously([&] {
    const detail::TabulateSeRGpu<FPTYPE> op{nullptr, table, table_info,     em,
                                            nloc,    nnei,  last_layer_size};
    op.forward(out);
  });
}

template <typename FPTYPE>
void tabulate_fusion_se_r_grad_gpu(FPTYPE* dy_dem,
                                   const FPTYPE* table,
                                   const FPTYPE* table_info,
                                   const FPTYPE* em,
                                   const FPTYPE* dy,
                                   const int nloc,
                                   const int nnei,
                                   const int last_layer_size) {
  tabulate_synchronously([&] {
    const detail::TabulateSeRGpu<FPTYPE> op{nullptr, table, table_info,     em,
                                            nloc,    nnei,  last_layer_size};
    op.grad(dy_dem, dy);
  });
}

template <typename FPTYPE>
void tabulate_fusion_se_r_grad_grad_gpu(FPTYPE* dz_dy,
                                        const FPTYPE* table,
                                        const FPTYPE* table_info,
                                        const FPTYPE* em,
                                        const FPTYPE* dz_dy_dem,
                                        const int nloc,
                                        const int nnei,
                                        const int last_layer_size) {
  tabulate_synchronously([&] {
    const detail::TabulateSeRGpu<FPTYPE> op{nullptr, table, table_info,     em,
                                            nloc,    nnei,  last_layer_size};
    op.grad_grad(dz_dy, dz_dy_dem);
  });
}

template void tabulate_fusion_se_a_gpu<float>(float* out,
                                              const float* table,
                                              const float* table_info,
                                              const float* em_x,
                                              const float* em,
                                              const float* two_embed,
                                              const int nloc,
                                              const int nnei,
                                              const int last_layer_size,
                                              const bool is_sorted,
                                              const int ndescrpt);
template void tabulate_fusion_se_a_gpu<double>(double* out,
                                               const double* table,
                                               const double* table_info,
                                               const double* em_x,
                                               const double* em,
                                               const double* two_embed,
                                               const int nloc,
                                               const int nnei,
                                               const int last_layer_size,
                                               const bool is_sorted,
                                               const int ndescrpt);
template void tabulate_fusion_se_a_grad_gpu<float>(float* dy_dem_x,
                                                   float* dy_dem,
                                                   float* dy_dtwo,
                                                   const float* table,
                                                   const float* table_info,
                                                   const float* em_x,
                                                   const float* em,
                                                   const float* two_embed,
                                                   const float* dy,
                                                   const int nloc,
                                                   const int nnei,
                                                   const int last_layer_size,
                                                   const bool is_sorted,
                                                   const int ndescrpt);
template void tabulate_fusion_se_a_grad_gpu<double>(double* dy_dem_x,
                                                    double* dy_dem,
                                                    double* dy_dtwo,
                                                    const double* table,
                                                    const double* table_info,
                                                    const double* em_x,
                                                    const double* em,
                                                    const double* two_embed,
                                                    const double* dy,
                                                    const int nloc,
                                                    const int nnei,
                                                    const int last_layer_size,
                                                    const bool is_sorted,
                                                    const int ndescrpt);
template void tabulate_fusion_se_a_grad_grad_gpu<float>(
    float* dz_dy,
    const float* table,
    const float* table_info,
    const float* em_x,
    const float* em,
    const float* two_embed,
    const float* dz_dy_dem_x,
    const float* dz_dy_dem,
    const float* dz_dy_dtwo,
    const int nloc,
    const int nnei,
    const int last_layer_size,
    const bool is_sorted,
    const int ndescrpt);
template void tabulate_fusion_se_a_grad_grad_gpu<double>(
    double* dz_dy,
    const double* table,
    const double* table_info,
    const double* em_x,
    const double* em,
    const double* two_embed,
    const double* dz_dy_dem_x,
    const double* dz_dy_dem,
    const double* dz_dy_dtwo,
    const int nloc,
    const int nnei,
    const int last_layer_size,
    const bool is_sorted,
    const int ndescrpt);

template void tabulate_fusion_se_t_gpu<float>(float* out,
                                              const float* table,
                                              const float* table_info,
                                              const float* em_x,
                                              const float* em,
                                              const int nloc,
                                              const int nnei_i,
                                              const int nnei_j,
                                              const int last_layer_size);
template void tabulate_fusion_se_t_gpu<double>(double* out,
                                               const double* table,
                                               const double* table_info,
                                               const double* em_x,
                                               const double* em,
                                               const int nloc,
                                               const int nnei_i,
                                               const int nnei_j,
                                               const int last_layer_size);
template void tabulate_fusion_se_t_grad_gpu<float>(float* dy_dem_x,
                                                   float* dy_dem,
                                                   const float* table,
                                                   const float* table_info,
                                                   const float* em_x,
                                                   const float* em,
                                                   const float* dy,
                                                   const int nloc,
                                                   const int nnei_i,
                                                   const int nnei_j,
                                                   const int last_layer_size);
template void tabulate_fusion_se_t_grad_gpu<double>(double* dy_dem_x,
                                                    double* dy_dem,
                                                    const double* table,
                                                    const double* table_info,
                                                    const double* em_x,
                                                    const double* em,
                                                    const double* dy,
                                                    const int nloc,
                                                    const int nnei_i,
                                                    const int nnei_j,
                                                    const int last_layer_size);
template void tabulate_fusion_se_t_grad_grad_gpu<float>(
    float* dz_dy,
    const float* table,
    const float* table_info,
    const float* em_x,
    const float* em,
    const float* dz_dy_dem_x,
    const float* dz_dy_dem,
    const int nloc,
    const int nnei_i,
    const int nnei_j,
    const int last_layer_size);
template void tabulate_fusion_se_t_grad_grad_gpu<double>(
    double* dz_dy,
    const double* table,
    const double* table_info,
    const double* em_x,
    const double* em,
    const double* dz_dy_dem_x,
    const double* dz_dy_dem,
    const int nloc,
    const int nnei_i,
    const int nnei_j,
    const int last_layer_size);

template void tabulate_fusion_se_r_gpu<float>(float* out,
                                              const float* table,
                                              const float* table_info,
                                              const float* em,
                                              const int nloc,
                                              const int nnei,
                                              const int last_layer_size);
template void tabulate_fusion_se_r_gpu<double>(double* out,
                                               const double* table,
                                               const double* table_info,
                                               const double* em,
                                               const int nloc,
                                               const int nnei,
                                               const int last_layer_size);
template void tabulate_fusion_se_r_grad_gpu<float>(float* dy_dem,
                                                   const float* table,
                                                   const float* table_info,
                                                   const float* em,
                                                   const float* dy,
                                                   const int nloc,
                                                   const int nnei,
                                                   const int last_layer_size);
template void tabulate_fusion_se_r_grad_gpu<double>(double* dy_dem,
                                                    const double* table,
                                                    const double* table_info,
                                                    const double* em,
                                                    const double* dy,
                                                    const int nloc,
                                                    const int nnei,
                                                    const int last_layer_size);
template void tabulate_fusion_se_r_grad_grad_gpu<float>(
    float* dz_dy,
    const float* table,
    const float* table_info,
    const float* em,
    const float* dz_dy_dem,
    const int nloc,
    const int nnei,
    const int last_layer_size);
template void tabulate_fusion_se_r_grad_grad_gpu<double>(
    double* dz_dy,
    const double* table,
    const double* table_info,
    const double* em,
    const double* dz_dy_dem,
    const int nloc,
    const int nnei,
    const int last_layer_size);

// Template instantiations for SE_T_TEBD GPU functions
template void tabulate_fusion_se_t_tebd_gpu<float>(float* out,
                                                   const float* table,
                                                   const float* table_info,
                                                   const float* em_x,
                                                   const float* em,
                                                   const int nloc,
                                                   const int nnei_i,
                                                   const int nnei_j,
                                                   const int last_layer_size);

template void tabulate_fusion_se_t_tebd_gpu<double>(double* out,
                                                    const double* table,
                                                    const double* table_info,
                                                    const double* em_x,
                                                    const double* em,
                                                    const int nloc,
                                                    const int nnei_i,
                                                    const int nnei_j,
                                                    const int last_layer_size);

template void tabulate_fusion_se_t_tebd_grad_gpu<float>(
    float* dy_dem_x,
    const float* table,
    const float* table_info,
    const float* em_x,
    const float* em,
    const float* dy,
    const int nloc,
    const int nnei_i,
    const int nnei_j,
    const int last_layer_size);

template void tabulate_fusion_se_t_tebd_grad_gpu<double>(
    double* dy_dem_x,
    const double* table,
    const double* table_info,
    const double* em_x,
    const double* em,
    const double* dy,
    const int nloc,
    const int nnei_i,
    const int nnei_j,
    const int last_layer_size);

template void tabulate_fusion_se_t_tebd_grad_grad_gpu<float>(
    float* dz_dy,
    const float* table,
    const float* table_info,
    const float* em_x,
    const float* em,
    const float* dz_dy_dem_x,
    const int nloc,
    const int nnei_i,
    const int nnei_j,
    const int last_layer_size);

template void tabulate_fusion_se_t_tebd_grad_grad_gpu<double>(
    double* dz_dy,
    const double* table,
    const double* table_info,
    const double* em_x,
    const double* em,
    const double* dz_dy_dem_x,
    const int nloc,
    const int nnei_i,
    const int nnei_j,
    const int last_layer_size);

}  // namespace deepmd
