// SPDX-License-Identifier: LGPL-3.0-or-later

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <torch/types.h>

#include "exclusive_scan.h"

namespace deepmd::graph {
namespace {

constexpr unsigned FULL_MASK = 0xffffffffu;
constexpr int SCAN_BLOCK_THREADS = 256;
constexpr int SCAN_ITEMS_PER_THREAD = 4;
constexpr int SCAN_BLOCK_ELEMS = SCAN_BLOCK_THREADS * SCAN_ITEMS_PER_THREAD;
constexpr int64_t SCAN_MAX_TWO_LEVEL =
    static_cast<int64_t>(SCAN_BLOCK_ELEMS) * SCAN_BLOCK_ELEMS;

constexpr int kWarps = SCAN_BLOCK_THREADS / 32;
static_assert(SCAN_BLOCK_THREADS % 32 == 0 && kWarps <= 32 &&
              (kWarps & (kWarps - 1)) == 0);

template <int Width, class T>
__device__ __forceinline__ T inclusive_sum(T value, int lane) {
#pragma unroll
  for (int step = 1; step < Width; step <<= 1) {
    const T previous = __shfl_up_sync(FULL_MASK, value, step);
    if (lane >= step) {
      value += previous;
    }
  }
  return value;
}

template <int Width, class T>
__device__ __forceinline__ T maximum(T value) {
#pragma unroll
  for (int step = Width / 2; step; step >>= 1) {
    value = max(value, __shfl_xor_sync(FULL_MASK, value, step));
  }
  return value;
}

template <class T>
struct BlockSummary {
  T sum;
  T largest;
};

// A thread owns consecutive items. Scan thread totals within a warp, then
// let the first warp scan all warp totals. The second level receives the
// per-block maxima separately because the values being scanned are sums.
template <typename InT, typename OutT, bool WITH_MAX>
__device__ __forceinline__ BlockSummary<OutT> scan_block(const InT* in,
                                                         const OutT* max_in,
                                                         OutT* out,
                                                         int64_t m) {
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  const int64_t base = int64_t(blockIdx.x) * SCAN_BLOCK_ELEMS +
                       threadIdx.x * SCAN_ITEMS_PER_THREAD;
  OutT items[SCAN_ITEMS_PER_THREAD];
  OutT total = 0;
  OutT largest = 0;
#pragma unroll
  for (int k = 0; k < SCAN_ITEMS_PER_THREAD; ++k) {
    items[k] = total;
    if (base + k < m) {
      const OutT value = static_cast<OutT>(in[base + k]);
      total += value;
      if constexpr (WITH_MAX) {
        largest = max(largest, max_in ? max_in[base + k] : value);
      }
    }
  }

  const OutT inclusive = inclusive_sum<32>(total, lane);
  if constexpr (WITH_MAX) {
    largest = maximum<32>(largest);
  }
  __shared__ OutT sums[kWarps];
  __shared__ OutT maxima[kWarps];
  if (lane == 31) {
    sums[warp] = inclusive;
    if constexpr (WITH_MAX) {
      maxima[warp] = largest;
    }
  }
  __syncthreads();
  if (warp == 0) {
    const OutT sum =
        inclusive_sum<kWarps>(lane < kWarps ? sums[lane] : OutT(0), lane);
    if (lane < kWarps) {
      sums[lane] = sum;
    }
    if constexpr (WITH_MAX) {
      const OutT peak = maximum<kWarps>(lane < kWarps ? maxima[lane] : OutT(0));
      if (lane == 0) {
        maxima[0] = peak;
      }
    }
  }
  __syncthreads();

  const OutT prefix = (warp ? sums[warp - 1] : OutT(0)) + (inclusive - total);
#pragma unroll
  for (int k = 0; k < SCAN_ITEMS_PER_THREAD; ++k) {
    if (base + k < m) {
      out[base + k] = prefix + items[k];
    }
  }
  return {sums[kWarps - 1], WITH_MAX ? maxima[0] : OutT(0)};
}

template <typename InT, typename OutT, bool WITH_MAX>
__global__ void __launch_bounds__(SCAN_BLOCK_THREADS)
    scan_exclusive_single_block_kernel(const InT* __restrict__ in,
                                       const OutT* __restrict__ max_in,
                                       OutT* __restrict__ out,
                                       int64_t m,
                                       OutT* __restrict__ out_total_a,
                                       OutT* __restrict__ out_total_b,
                                       OutT* __restrict__ out_max) {
  const auto result = scan_block<InT, OutT, WITH_MAX>(in, max_in, out, m);
  if (threadIdx.x == 0) {
    out[m] = result.sum;
    if (out_total_a) {
      *out_total_a = result.sum;
    }
    if (out_total_b) {
      *out_total_b = result.sum;
    }
    if constexpr (WITH_MAX) {
      *out_max = result.largest;
    }
  }
}

template <typename InT, typename OutT, bool WITH_MAX>
__global__ void __launch_bounds__(SCAN_BLOCK_THREADS)
    scan_block_reduce_kernel(const InT* __restrict__ in,
                             OutT* __restrict__ out,
                             OutT* __restrict__ block_sums,
                             OutT* __restrict__ block_maxs,
                             int64_t m) {
  const auto result = scan_block<InT, OutT, WITH_MAX>(in, nullptr, out, m);
  if (threadIdx.x == 0) {
    block_sums[blockIdx.x] = result.sum;
    if constexpr (WITH_MAX) {
      block_maxs[blockIdx.x] = result.largest;
    }
  }
}

template <typename OutT>
__global__ void __launch_bounds__(SCAN_BLOCK_THREADS)
    scan_block_add_kernel(OutT* __restrict__ out,
                          const OutT* __restrict__ block_offsets,
                          int64_t m) {
  const int b = blockIdx.x + 1;
  const OutT off = block_offsets[b];
  const int64_t base =
      static_cast<int64_t>(b) * SCAN_BLOCK_ELEMS +
      static_cast<int64_t>(threadIdx.x) * SCAN_ITEMS_PER_THREAD;
#pragma unroll
  for (int k = 0; k < SCAN_ITEMS_PER_THREAD; ++k) {
    if (base + k < m) {
      out[base + k] += off;
    }
  }
}

template <typename InT, typename OutT, bool WITH_MAX>
void launch_exclusive_scan(const InT* in_ptr,
                           OutT* out_ptr,
                           int64_t m,
                           OutT* out_total,
                           OutT* out_max,
                           const torch::TensorOptions& out_opts,
                           cudaStream_t stream) {
  if (m <= SCAN_BLOCK_ELEMS) {
    scan_exclusive_single_block_kernel<InT, OutT, WITH_MAX>
        <<<1, SCAN_BLOCK_THREADS, 0, stream>>>(in_ptr, nullptr, out_ptr, m,
                                               out_total, nullptr, out_max);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  const int64_t num_blocks = (m + SCAN_BLOCK_ELEMS - 1) / SCAN_BLOCK_ELEMS;
  auto block_sums = at::empty({num_blocks}, out_opts);
  auto block_offsets = at::empty({num_blocks + 1}, out_opts);
  torch::Tensor block_maxs;
  OutT* block_maxs_ptr = nullptr;
  if constexpr (WITH_MAX) {
    block_maxs = at::empty({num_blocks}, out_opts);
    block_maxs_ptr = block_maxs.data_ptr<OutT>();
  }
  scan_block_reduce_kernel<InT, OutT, WITH_MAX>
      <<<static_cast<int>(num_blocks), SCAN_BLOCK_THREADS, 0, stream>>>(
          in_ptr, out_ptr, block_sums.data_ptr<OutT>(), block_maxs_ptr, m);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  scan_exclusive_single_block_kernel<OutT, OutT, WITH_MAX>
      <<<1, SCAN_BLOCK_THREADS, 0, stream>>>(
          block_sums.data_ptr<OutT>(), block_maxs_ptr,
          block_offsets.data_ptr<OutT>(), num_blocks, out_ptr + m, out_total,
          out_max);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  scan_block_add_kernel<OutT>
      <<<static_cast<int>(num_blocks - 1), SCAN_BLOCK_THREADS, 0, stream>>>(
          out_ptr, block_offsets.data_ptr<OutT>(), m);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

void exclusive_scan(const at::Tensor& counts,
                    const at::Tensor& offsets,
                    const at::Tensor& total,
                    const at::Tensor& maximum) {
  const auto count = counts.numel();
  if (count > SCAN_MAX_TWO_LEVEL) {
    offsets.select(0, 0).zero_();
    auto ends = offsets.slice(0, 1);
    if (offsets.scalar_type() == at::kInt) {
      ends.copy_(counts.cumsum(0));
    } else {
      at::cumsum_out(ends, counts, 0, at::kLong);
    }
    if (maximum.defined()) {
      maximum.copy_(counts.max());
    }
    if (total.defined()) {
      total.copy_(offsets.select(0, count));
    }
    return;
  }

  const auto stream = at::cuda::getCurrentCUDAStream();
  const auto options = offsets.options();
  if (offsets.scalar_type() == at::kInt) {
    // The frame metadata pass validates each compact interval against the
    // original count. Unsigned arithmetic defines the scan for invalid input
    // whose prefix exceeds the signed index range.
    auto* out = reinterpret_cast<uint32_t*>(offsets.data_ptr<int32_t>());
    if (counts.scalar_type() == at::kLong) {
      launch_exclusive_scan<int64_t, uint32_t, false>(
          counts.data_ptr<int64_t>(), out, count, nullptr, nullptr,
          options.dtype(at::kUInt32), stream);
    } else {
      launch_exclusive_scan<int32_t, uint32_t, false>(
          counts.data_ptr<int32_t>(), out, count, nullptr, nullptr,
          options.dtype(at::kUInt32), stream);
    }
    return;
  }
  const auto* in = counts.data_ptr<int32_t>();
  auto* out = offsets.data_ptr<int64_t>();
  auto* sum = total.defined() ? total.data_ptr<int64_t>() : nullptr;
  if (maximum.defined()) {
    launch_exclusive_scan<int32_t, int64_t, true>(
        in, out, count, sum, maximum.data_ptr<int64_t>(), options, stream);
  } else {
    launch_exclusive_scan<int32_t, int64_t, false>(in, out, count, sum, nullptr,
                                                   options, stream);
  }
}

}  // namespace deepmd::graph
