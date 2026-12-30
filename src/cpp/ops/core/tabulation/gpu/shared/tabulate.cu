// SPDX-License-Identifier: LGPL-3.0-or-later
#include <math.h>

#include "device.h"
#include "tabulate.h"
#include "tabulate_gpu.cuh"
#include "tabulation/spline.h"

namespace spline = deepmd::spline;

constexpr int kWarpsPerBlock = 4;

#if DEEPMD_USE_CUDA
#define WARP_SIZE 32
#define FULL_MASK 0xffffffffu
#elif DEEPMD_USE_ROCM
#define WARP_SIZE warpSize  // = 64 or 32 in device code (hip_runtime.h)
#else
#error "GPU tabulation requires CUDA or ROCm."
#endif

#if DEEPMD_USE_CUDA
#define GPU_DYNAMIC_SHARED_MEM_DECL(TYPE, NAME) extern __shared__ TYPE NAME[]
#else
#define GPU_DYNAMIC_SHARED_MEM_DECL(TYPE, NAME) HIP_DYNAMIC_SHARED(TYPE, NAME)
#endif

template <typename FPTYPE>
__forceinline__ __device__ void load_polynomial_params(
    FPTYPE var[6],
    const FPTYPE* table,
    const int& table_idx,
    const int& idx,
    const int& last_layer_size) {
  const FPTYPE* row = table + 6 * (table_idx * last_layer_size + idx);
#pragma unroll
  for (int k = 0; k < 6; ++k) {
    var[k] = row[k];
  }
}

// Each thread visits a fixed column across successive neighbors.
template <typename T>
struct CoefficientCache {
  int index = -1;
  T coefficients[6];

  __device__ __forceinline__ const T* load(const T* table,
                                           int row,
                                           int column,
                                           int width) {
    if (row != index) {
      load_polynomial_params(coefficients, table, row, column, width);
      index = row;
    }
    return coefficients;
  }
};

template <typename FPTYPE>
__forceinline__ __device__ void warp_reduce(FPTYPE& val) {
  for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
#if DEEPMD_USE_CUDA
    val += __shfl_down_sync(FULL_MASK, val, offset);
#else
    val += __shfl_down(val, offset);
#endif
  }
}

template <typename FPTYPE, int MTILE>
__global__ void tabulate_fusion_se_a_fifth_order_polynomial(
    FPTYPE* out,
    const FPTYPE* table,
    const FPTYPE* em_x,
    const FPTYPE* em,
    const FPTYPE* two_embed,
    const spline::Layout<spline::Grid::Radial, FPTYPE> layout,
    const int nnei,
    const int last_layer_size,
    const bool is_sorted) {
  bool enable_se_atten = two_embed != nullptr;
  const int_64 block_idx = blockIdx.x;  // nloc
  const int thread_idx = blockIdx.y * blockDim.x + threadIdx.x;
  if (thread_idx >= last_layer_size) {
    return;
  }
  const FPTYPE last = em_x[block_idx * nnei + nnei - 1];
  FPTYPE sum[MTILE] = {(FPTYPE)0.};
  CoefficientCache<FPTYPE> cache;
  for (int ii = 0; ii < nnei; ii++) {
    const FPTYPE xx = em_x[block_idx * nnei + ii];
    const int_64 em_base = (block_idx * nnei + ii) * MTILE;
    const bool padding = spline::is_padding(is_sorted, xx, last, em + em_base);
    const int repeats = spline::repeat_count(padding, ii, nnei);
    const auto point = layout.locate(xx);
    const FPTYPE* var =
        cache.load(table, point.index, thread_idx, last_layer_size);
    FPTYPE res = point.value(var);
    if (enable_se_atten) {
      FPTYPE t =
          two_embed[(block_idx * nnei + ii) * last_layer_size + thread_idx];
      res = res * t + res;
    }

    for (int kk = 0; kk < MTILE; kk++) {
      sum[kk] += repeats * em[em_base + kk] * res;
    }
    if (padding) {
      break;
    }
  }
  for (int ii = 0; ii < MTILE; ii++) {
    out[block_idx * MTILE * last_layer_size + ii * last_layer_size +
        thread_idx] = sum[ii];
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
    const spline::Layout<spline::Grid::Radial, FPTYPE> layout,
    const int nnei,
    const int last_layer_size,
    const bool is_sorted) {
  bool enable_se_atten = two_embed != nullptr;
  GPU_DYNAMIC_SHARED_MEM_DECL(int, _data);
  const int_64 block_idx = blockIdx.x;  // nloc
  const int thread_idx = threadIdx.x;
  const int warp_idx = thread_idx / WARP_SIZE;
  const int lane_idx = thread_idx % WARP_SIZE;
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
      const FPTYPE last = em_x[block_idx * nnei + nnei - 1];
      for (int ii = 0; ii < nnei; ++ii) {
        const int_64 em_base = (block_idx * nnei + ii) * MTILE;
        if (spline::is_padding(is_sorted, em_x[block_idx * nnei + ii], last,
                               em + em_base)) {
          breakpoint = ii;
          break;
        }
      }
    }
  }
  __syncthreads();

  // Each warp owns a strided subset of neighbors; all lanes in the warp enter
  // and finish each iteration together for warp_reduce.
  for (int ii = warp_idx; ii < nnei && ii <= breakpoint; ii += KTILE) {
    const int_64 em_base = (block_idx * nnei + ii) * MTILE;
    const int repeat_count = spline::repeat_count(ii == breakpoint, ii, nnei);
    const FPTYPE xx = em_x[block_idx * nnei + ii];
    FPTYPE reg_em[MTILE];
    for (int kk = 0; kk < MTILE; ++kk) {
      reg_em[kk] = em[em_base + kk];
    }
    const auto point = layout.locate(xx);

    FPTYPE Csub = (FPTYPE)0.;
    FPTYPE sum[MTILE] = {(FPTYPE)0.};
    FPTYPE var[6];
    for (int jj = lane_idx; jj < last_layer_size; jj += WARP_SIZE) {
      load_polynomial_params(var, table, point.index, jj, last_layer_size);
      FPTYPE res_grad = point.slope(var);
      FPTYPE res = point.value(var);
      FPTYPE oldres = res;
      FPTYPE t;
      if (enable_se_atten) {
        t = two_embed[(block_idx * nnei + ii) * last_layer_size + jj];
        res = res * t + res;
      }

      for (int kk = 0; kk < MTILE; kk++) {
        sum[kk] += repeat_count * iteratorA[kk * last_layer_size + jj] * res;
      }
      res = (FPTYPE)0.;
      for (int kk = 0; kk < MTILE; ++kk) {
        res += reg_em[kk] * iteratorA[kk * last_layer_size + jj];
      }
      Csub += repeat_count * res_grad * (enable_se_atten ? res * t + res : res);
      if (enable_se_atten) {
        // Only the first sentinel receives the folded tail gradient.
        dy_dtwo[(block_idx * nnei + ii) * last_layer_size + jj] =
            repeat_count * oldres * res;
      }
    }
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

template <typename FPTYPE, int MTILE>
__global__ void tabulate_fusion_se_a_grad_grad_fifth_order_polynomial(
    FPTYPE* dz_dy,
    const FPTYPE* table,
    const FPTYPE* em_x,
    const FPTYPE* em,
    const FPTYPE* two_embed,
    const FPTYPE* dz_dy_dem_x,
    const FPTYPE* dz_dy_dem,
    const FPTYPE* dz_dy_dtwo,
    const spline::Layout<spline::Grid::Radial, FPTYPE> layout,
    const int nnei,
    const int last_layer_size,
    const bool is_sorted) {
  bool enable_se_atten = two_embed != nullptr;
  const int_64 block_idx = blockIdx.x;  // nloc
  const int thread_idx = blockIdx.y * blockDim.x + threadIdx.x;
  if (thread_idx >= last_layer_size) {
    return;
  }
  const FPTYPE last = em_x[block_idx * nnei + nnei - 1];
  FPTYPE sum[MTILE] = {(FPTYPE)0.};

  CoefficientCache<FPTYPE> cache;
  for (int ii = 0; ii < nnei; ii++) {
    const FPTYPE xx = em_x[block_idx * nnei + ii];
    FPTYPE dz_xx = dz_dy_dem_x[block_idx * nnei + ii];
    const int_64 em_base = (block_idx * nnei + ii) * MTILE;
    const bool padding = spline::is_padding(is_sorted, xx, last, em + em_base);
    const int repeats = spline::repeat_count(padding, ii, nnei);
    const auto point = layout.locate(xx);
    const FPTYPE* var =
        cache.load(table, point.index, thread_idx, last_layer_size);

    FPTYPE res_grad = point.slope(var);
    FPTYPE res = point.value(var);
    FPTYPE two_grad = 0.;
    if (enable_se_atten) {
      FPTYPE t =
          two_embed[(block_idx * nnei + ii) * last_layer_size + thread_idx];
      // For sorted padding, only the first sentinel has a nonzero
      // two-embedding gradient. The repeat factor below applies its full tail
      // multiplicity to this cotangent.
      two_grad =
          dz_dy_dtwo[(block_idx * nnei + ii) * last_layer_size + thread_idx] *
          res;
      res += res * t;
      res_grad += res_grad * t;
    }

    // For e = em, x = em_x, t = two_embed and spline p, the variation is
    // de p(x)(1 + t) + e [p'(x)(1 + t) dx + p(x) dt]. Without attention,
    // both t and dt vanish.
    for (int kk = 0; kk < MTILE; kk++) {
      const int_64 em_index = em_base + kk;
      sum[kk] += repeats * (em[em_index] * (res_grad * dz_xx + two_grad) +
                            dz_dy_dem[em_index] * res);
    }
    if (padding) {
      break;
    }
  }
  for (int ii = 0; ii < MTILE; ii++) {
    dz_dy[block_idx * MTILE * last_layer_size + ii * last_layer_size +
          thread_idx] = sum[ii];
  }
}

template <typename FPTYPE>
__global__ void tabulate_fusion_se_t_fifth_order_polynomial(
    FPTYPE* out,
    const FPTYPE* table,
    const FPTYPE* em_x,
    const FPTYPE* em,
    const spline::Layout<spline::Grid::Angular, FPTYPE> layout,
    const int nnei_i,
    const int nnei_j,
    const int last_layer_size) {
  const int_64 block_idx = blockIdx.x;  // nloc
  const int thread_idx = threadIdx.x;   // last_layer_size

  FPTYPE sum = (FPTYPE)0.;
  for (int ii = 0; ii < nnei_i; ii++) {
    CoefficientCache<FPTYPE> cache;
    for (int jj = 0; jj < nnei_j; jj++) {
      const int_64 pair = (block_idx * nnei_i + ii) * nnei_j + jj;
      const FPTYPE xx = em_x[pair];
      const FPTYPE weight = em[pair];
      const auto point = layout.locate(xx);
      const FPTYPE* var =
          cache.load(table, point.index, thread_idx, last_layer_size);
      FPTYPE res = point.value(var);

      sum += weight * res;
    }
  }
  out[block_idx * last_layer_size + thread_idx] = sum;
}

template <typename FPTYPE, int KTILE>
__global__ void tabulate_fusion_se_t_grad_fifth_order_polynomial(
    FPTYPE* dy_dem_x,
    FPTYPE* dy_dem,
    const FPTYPE* table,
    const FPTYPE* em_x,
    const FPTYPE* em,
    const FPTYPE* dy,
    const spline::Layout<spline::Grid::Angular, FPTYPE> layout,
    const int nnei_i,
    const int nnei_j,
    const int last_layer_size) {
  GPU_DYNAMIC_SHARED_MEM_DECL(int, _data);
  const int_64 block_idx = blockIdx.x;  // nloc
  const int thread_idx = threadIdx.x;
  const int warp_idx = thread_idx / WARP_SIZE;
  const int lane_idx = thread_idx % WARP_SIZE;
  FPTYPE* iteratorA = (FPTYPE*)&_data[0];  // dy
  for (int ii = thread_idx; ii < last_layer_size; ii += blockDim.x) {
    iteratorA[ii] = dy[block_idx * last_layer_size + ii];
  }
  __syncthreads();

  for (int ii = 0; ii < nnei_i; ii++) {
    for (int jj = warp_idx; jj < nnei_j; jj += KTILE) {
      FPTYPE sum = (FPTYPE)0.;
      FPTYPE Csub = (FPTYPE)0.;
      const int_64 pair = (block_idx * nnei_i + ii) * nnei_j + jj;
      const FPTYPE xx = em_x[pair];
      const FPTYPE weight = em[pair];
      const auto point = layout.locate(xx);
      for (int kk = lane_idx; kk < last_layer_size; kk += WARP_SIZE) {
        FPTYPE var[6];
        load_polynomial_params(var, table, point.index, kk, last_layer_size);
        FPTYPE res_grad = point.slope(var);
        FPTYPE res = point.value(var);

        sum += iteratorA[kk] * res;
        Csub += iteratorA[kk] * weight * res_grad;
      }
      warp_reduce(sum);
      warp_reduce(Csub);
      if (lane_idx == 0) {
        dy_dem[pair] = sum;
        dy_dem_x[pair] = Csub;
      }
    }
  }
}

template <typename FPTYPE>
__global__ void tabulate_fusion_se_t_grad_grad_fifth_order_polynomial(
    FPTYPE* dz_dy,
    const FPTYPE* table,
    const FPTYPE* em_x,
    const FPTYPE* em,
    const FPTYPE* dz_dy_dem_x,
    const FPTYPE* dz_dy_dem,
    const spline::Layout<spline::Grid::Angular, FPTYPE> layout,
    const int nnei_i,
    const int nnei_j,
    const int last_layer_size) {
  const int_64 block_idx = blockIdx.x;  // nloc
  const int thread_idx = threadIdx.x;   // last_layer_size

  FPTYPE sum = (FPTYPE)0.;
  for (int ii = 0; ii < nnei_i; ii++) {
    CoefficientCache<FPTYPE> cache;
    for (int jj = 0; jj < nnei_j; jj++) {
      const int_64 pair = (block_idx * nnei_i + ii) * nnei_j + jj;
      const FPTYPE xx = em_x[pair];
      const FPTYPE weight = em[pair];
      const FPTYPE dz_xx = dz_dy_dem_x[pair];
      const FPTYPE dz_em = dz_dy_dem[pair];

      const auto point = layout.locate(xx);
      const FPTYPE* var =
          cache.load(table, point.index, thread_idx, last_layer_size);
      FPTYPE res_grad = point.slope(var);
      FPTYPE res = point.value(var);

      sum += (weight * res_grad * dz_xx + dz_em * res);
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
    const spline::Layout<spline::Grid::Angular, FPTYPE> layout,
    const int last_layer_size,
    const int_64 total_work) {
  for (int_64 i = int_64(blockIdx.x) * blockDim.x + threadIdx.x; i < total_work;
       i += int_64(gridDim.x) * blockDim.x) {
    const auto point = layout.locate(em_x[i]);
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
    const spline::Layout<spline::Grid::Angular, FPTYPE> layout,
    const int last_layer_size,
    const int_64 total_work) {
  for (int_64 i = int_64(blockIdx.x) * blockDim.x + threadIdx.x; i < total_work;
       i += int_64(gridDim.x) * blockDim.x) {
    const auto point = layout.locate(em_x[i]);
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
    const spline::Layout<spline::Grid::Angular, FPTYPE> layout,
    const int last_layer_size,
    const int_64 total_work) {
  for (int_64 i = int_64(blockIdx.x) * blockDim.x + threadIdx.x; i < total_work;
       i += int_64(gridDim.x) * blockDim.x) {
    const auto point = layout.locate(em_x[i]);
    const FPTYPE* row = table + 6 * point.index * last_layer_size;
    for (int idx = 0; idx < last_layer_size; ++idx) {
      dz_dy[i * last_layer_size + idx] =
          dz_dy_dem_x[i] * point.slope(row + 6 * idx);
    }
  }
}

template <typename FPTYPE>
__global__ void tabulate_fusion_se_r_fifth_order_polynomial(
    FPTYPE* out,
    const FPTYPE* table,
    const FPTYPE* em,
    const spline::Layout<spline::Grid::Radial, FPTYPE> layout,
    const int nnei,
    const int last_layer_size) {
  const int_64 block_idx = blockIdx.x;  // nloc
  const int thread_idx = threadIdx.x;   // last_layer_size

  CoefficientCache<FPTYPE> cache;
  for (int ii = 0; ii < nnei; ii++) {
    const FPTYPE xx = em[block_idx * nnei + ii];
    const auto point = layout.locate(xx);
    const FPTYPE* var =
        cache.load(table, point.index, thread_idx, last_layer_size);
    out[(block_idx * nnei + ii) * last_layer_size + thread_idx] =
        point.value(var);
  }
}

template <typename FPTYPE, int KTILE>
__global__ void tabulate_fusion_se_r_grad_fifth_order_polynomial(
    FPTYPE* dy_dem,
    const FPTYPE* table,
    const FPTYPE* em,
    const FPTYPE* dy,
    const spline::Layout<spline::Grid::Radial, FPTYPE> layout,
    const int nnei,
    const int last_layer_size) {
  const int_64 block_idx = blockIdx.x;  // nloc
  const int thread_idx = threadIdx.x;
  const int warp_idx = thread_idx / WARP_SIZE;
  const int lane_idx = thread_idx % WARP_SIZE;
  for (int ii = warp_idx; ii < nnei; ii += KTILE) {
    FPTYPE Csub = (FPTYPE)0.;
    const FPTYPE xx = em[block_idx * nnei + ii];
    const auto point = layout.locate(xx);

    FPTYPE var[6];
    for (int jj = lane_idx; jj < last_layer_size; jj += WARP_SIZE) {
      load_polynomial_params(var, table, point.index, jj, last_layer_size);
      Csub +=
          point.slope(var) * dy[(block_idx * nnei + ii) * last_layer_size + jj];
    }
    warp_reduce(Csub);
    if (lane_idx == 0) {
      dy_dem[block_idx * nnei + ii] = Csub;
    }
  }
}

template <typename FPTYPE>
__global__ void tabulate_fusion_se_r_grad_grad_fifth_order_polynomial(
    FPTYPE* dz_dy,
    const FPTYPE* table,
    const FPTYPE* em,
    const FPTYPE* dz_dy_dem,
    const spline::Layout<spline::Grid::Radial, FPTYPE> layout,
    const int nnei,
    const int last_layer_size) {
  const int_64 block_idx = blockIdx.x;  // nloc
  const int thread_idx = threadIdx.x;   // last_layer_size

  CoefficientCache<FPTYPE> cache;
  for (int ii = 0; ii < nnei; ii++) {
    const FPTYPE xx = em[block_idx * nnei + ii];
    const auto point = layout.locate(xx);
    const FPTYPE* var =
        cache.load(table, point.index, thread_idx, last_layer_size);
    FPTYPE res_grad = point.slope(var);
    dz_dy[(block_idx * nnei + ii) * last_layer_size + thread_idx] =
        dz_dy_dem[block_idx * nnei + ii] * res_grad;
  }
}

namespace deepmd {
namespace detail {

namespace {

// Each column accumulates its own basis vector in registers. Splitting wide
// tables across blocks bounds register pressure on both CUDA and ROCm.
struct SeAColumnLaunch {
  SeAColumnLaunch(int nloc, int width)
      : grid(nloc, (width + TPB - 1) / TPB),
        threads(width < TPB ? width : TPB) {}

  dim3 grid;
  int threads;
};

// Match the active device's hardware wavefront width on the host so the block
// holds exactly kWarpsPerBlock warps on CUDA, RDNA (wave32) and CDNA (wave64).
int grad_block_threads() {
#if DEEPMD_USE_CUDA
  return kWarpsPerBlock * WARP_SIZE;
#else
  int device = 0;
  int width = 0;
  DPErrcheck(hipGetDevice(&device));
  DPErrcheck(hipDeviceGetAttribute(&width, hipDeviceAttributeWarpSize, device));
  return kWarpsPerBlock * width;
#endif
}

// The static breakpoint also consumes shared memory. The compiler controls its
// alignment, so the runtime attributes determine the usable dynamic capacity.
template <typename Kernel>
bool can_cache_gradient(Kernel kernel, size_t bytes) {
#if DEEPMD_USE_CUDA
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
#else
  hipFuncAttributes attributes;
  DPErrcheck(
      hipFuncGetAttributes(&attributes, reinterpret_cast<const void*>(kernel)));
  int device = 0;
  int limit = 0;
  DPErrcheck(hipGetDevice(&device));
  DPErrcheck(hipDeviceGetAttribute(
      &limit, hipDeviceAttributeMaxSharedMemoryPerBlock, device));
  return bytes + attributes.sharedSizeBytes <= static_cast<size_t>(limit);
#endif
}

}  // namespace

template <typename FPTYPE>
template <int MTILE>
void TabulateSeAGpu<FPTYPE>::launch_forward(FPTYPE* out) const {
  const SeAColumnLaunch launch(nloc, last_layer_size);
  tabulate_fusion_se_a_fifth_order_polynomial<FPTYPE, MTILE>
      <<<launch.grid, launch.threads, 0, stream>>>(out, table, em_x, em,
                                                   two_embed, layout, nnei,
                                                   last_layer_size, is_sorted);
}

template <typename FPTYPE>
template <int MTILE>
void TabulateSeAGpu<FPTYPE>::launch_grad(FPTYPE* dy_dem_x,
                                         FPTYPE* dy_dem,
                                         FPTYPE* dy_dtwo,
                                         const FPTYPE* dy) const {
  const int threads = grad_block_threads();
  const size_t shared_memory = sizeof(FPTYPE) * MTILE * last_layer_size;
  auto kernel =
      tabulate_fusion_se_a_grad_fifth_order_polynomial<FPTYPE, MTILE,
                                                       kWarpsPerBlock, true>;
  if (!can_cache_gradient(kernel, shared_memory)) {
    tabulate_fusion_se_a_grad_fifth_order_polynomial<FPTYPE, MTILE,
                                                     kWarpsPerBlock, false>
        <<<nloc, threads, 0, stream>>>(dy_dem_x, dy_dem, dy_dtwo, table, em_x,
                                       em, two_embed, dy, layout, nnei,
                                       last_layer_size, is_sorted);
    return;
  }
  tabulate_fusion_se_a_grad_fifth_order_polynomial<FPTYPE, MTILE,
                                                   kWarpsPerBlock, true>
      <<<nloc, threads, shared_memory, stream>>>(
          dy_dem_x, dy_dem, dy_dtwo, table, em_x, em, two_embed, dy, layout,
          nnei, last_layer_size, is_sorted);
}

template <typename FPTYPE>
template <int MTILE>
void TabulateSeAGpu<FPTYPE>::launch_grad_grad(FPTYPE* dz_dy,
                                              const FPTYPE* dz_dy_dem_x,
                                              const FPTYPE* dz_dy_dem,
                                              const FPTYPE* dz_dy_dtwo) const {
  const SeAColumnLaunch launch(nloc, last_layer_size);
  tabulate_fusion_se_a_grad_grad_fifth_order_polynomial<FPTYPE, MTILE>
      <<<launch.grid, launch.threads, 0, stream>>>(
          dz_dy, table, em_x, em, two_embed, dz_dy_dem_x, dz_dy_dem, dz_dy_dtwo,
          layout, nnei, last_layer_size, is_sorted);
}

template <typename FPTYPE>
void TabulateSeAGpu<FPTYPE>::forward(FPTYPE* out) const {
  dispatch_se_a_basis_dimension(ndescrpt, [&](auto basis) {
    if (nloc <= 0) {
      return;
    }
    if (nnei <= 0) {
      // The reduction over an empty neighbor dimension has a non-empty result.
      DPErrcheck(gpuMemsetAsync(
          out, 0, sizeof(FPTYPE) * nloc * ndescrpt * last_layer_size, stream));
      return;
    }
    launch_forward<decltype(basis)::value>(out);
    DPErrcheck(gpuGetLastError());
  });
}

template <typename FPTYPE>
void TabulateSeAGpu<FPTYPE>::grad(FPTYPE* dy_dem_x,
                                  FPTYPE* dy_dem,
                                  FPTYPE* dy_dtwo,
                                  const FPTYPE* dy) const {
  dispatch_se_a_basis_dimension(ndescrpt, [&](auto basis) {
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
    launch_grad<decltype(basis)::value>(dy_dem_x, dy_dem, dy_dtwo, dy);
    DPErrcheck(gpuGetLastError());
  });
}

template <typename FPTYPE>
void TabulateSeAGpu<FPTYPE>::grad_grad(FPTYPE* dz_dy,
                                       const FPTYPE* dz_dy_dem_x,
                                       const FPTYPE* dz_dy_dem,
                                       const FPTYPE* dz_dy_dtwo) const {
  dispatch_se_a_basis_dimension(ndescrpt, [&](auto basis) {
    if (nloc <= 0) {
      return;
    }
    if (nnei <= 0) {
      // The reduction over an empty neighbor dimension has a non-empty result.
      DPErrcheck(gpuMemsetAsync(
          dz_dy, 0, sizeof(FPTYPE) * nloc * ndescrpt * last_layer_size,
          stream));
      return;
    }
    launch_grad_grad<decltype(basis)::value>(dz_dy, dz_dy_dem_x, dz_dy_dem,
                                             dz_dy_dtwo);
    DPErrcheck(gpuGetLastError());
  });
}

template <typename FPTYPE>
void TabulateSeTGpu<FPTYPE>::forward(FPTYPE* out) const {
  if (nloc <= 0) {
    return;
  }
  tabulate_fusion_se_t_fifth_order_polynomial<FPTYPE>
      <<<nloc, last_layer_size, 0, stream>>>(out, table, em_x, em, layout,
                                             nnei_i, nnei_j, last_layer_size);
  DPErrcheck(gpuGetLastError());
}

template <typename FPTYPE>
void TabulateSeTGpu<FPTYPE>::grad(FPTYPE* dy_dem_x,
                                  FPTYPE* dy_dem,
                                  const FPTYPE* dy) const {
  if (nloc <= 0 || nnei_i <= 0 || nnei_j <= 0) {
    return;
  }
  tabulate_fusion_se_t_grad_fifth_order_polynomial<FPTYPE, kWarpsPerBlock>
      <<<nloc, grad_block_threads(), sizeof(FPTYPE) * last_layer_size,
         stream>>>(dy_dem_x, dy_dem, table, em_x, em, dy, layout, nnei_i,
                   nnei_j, last_layer_size);
  DPErrcheck(gpuGetLastError());
}

template <typename FPTYPE>
void TabulateSeTGpu<FPTYPE>::grad_grad(FPTYPE* dz_dy,
                                       const FPTYPE* dz_dy_dem_x,
                                       const FPTYPE* dz_dy_dem) const {
  if (nloc <= 0) {
    return;
  }
  tabulate_fusion_se_t_grad_grad_fifth_order_polynomial<FPTYPE>
      <<<nloc, last_layer_size, 0, stream>>>(dz_dy, table, em_x, em,
                                             dz_dy_dem_x, dz_dy_dem, layout,
                                             nnei_i, nnei_j, last_layer_size);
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
      <<<num_blocks, num_threads, 0, stream>>>(out, table, em_x, layout,
                                               last_layer_size, total_work);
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
          dy_dem_x, table, em_x, dy, layout, last_layer_size, total_work);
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
          dz_dy, table, em_x, dz_dy_dem_x, layout, last_layer_size, total_work);
  DPErrcheck(gpuGetLastError());
}

template <typename FPTYPE>
void TabulateSeRGpu<FPTYPE>::forward(FPTYPE* out) const {
  if (nloc <= 0 || nnei <= 0) {
    return;
  }
  tabulate_fusion_se_r_fifth_order_polynomial<FPTYPE>
      <<<nloc, last_layer_size, 0, stream>>>(out, table, em, layout, nnei,
                                             last_layer_size);
  DPErrcheck(gpuGetLastError());
}

template <typename FPTYPE>
void TabulateSeRGpu<FPTYPE>::grad(FPTYPE* dy_dem, const FPTYPE* dy) const {
  if (nloc <= 0 || nnei <= 0) {
    return;
  }
  tabulate_fusion_se_r_grad_fifth_order_polynomial<FPTYPE, kWarpsPerBlock>
      <<<nloc, grad_block_threads(), 0, stream>>>(dy_dem, table, em, dy, layout,
                                                  nnei, last_layer_size);
  DPErrcheck(gpuGetLastError());
}

template <typename FPTYPE>
void TabulateSeRGpu<FPTYPE>::grad_grad(FPTYPE* dz_dy,
                                       const FPTYPE* dz_dy_dem) const {
  if (nloc <= 0 || nnei <= 0) {
    return;
  }
  tabulate_fusion_se_r_grad_grad_fifth_order_polynomial<FPTYPE>
      <<<nloc, last_layer_size, 0, stream>>>(dz_dy, table, em, dz_dy_dem,
                                             layout, nnei, last_layer_size);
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
