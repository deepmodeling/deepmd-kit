// SPDX-License-Identifier: LGPL-3.0-or-later
// Model-agnostic native-ragged CUDA neighbor-graph construction kernels for
// pt_expt:
//   - Zero-spill 1- and 2-level warp-based exclusive prefix scans (with
//     optional max reduction) avoiding external scan templates.
//   - Fused per-frame FP64 cell inversion, shift-range computation, unit-cell
//     circumsphere computation, and batch metadata reduction into one 56-byte
//     D2H summary.
//   - Fused per-atom batch_idx assignment, phantom-atom detection, and exact
//     in-cell periodic coordinate wrapping directly on flat ragged (N, 3).
//   - Warp-per-atom two-pass CSR neighbor search (count -> exclusive scan ->
//     lock-free ballot/popc fill) for small and medium frames, emitting
//     destination-sorted edge_index, edge_vec, and edge_mask with 2 trailing
//     guard edges in one pass and zero dense (N, cap) matrix allocations.
//   - Fused warp-per-atom decode kernel converting nvalchemiops dense
//     (N, cap) neighbor matrices directly into destination-sorted NeighborGraph
//     edge tensors for large-frame batches.

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <torch/library.h>
#include <torch/types.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>

#include "nv_matrix.h"

namespace deepmd {
namespace ragged_nv_graph {
namespace {

constexpr int WARP_SIZE = 32;
constexpr unsigned FULL_MASK = 0xFFFFFFFFu;
constexpr int SCAN_BLOCK_THREADS = 256;
constexpr int SCAN_ITEMS_PER_THREAD = 4;
constexpr int SCAN_BLOCK_ELEMS = SCAN_BLOCK_THREADS * SCAN_ITEMS_PER_THREAD;
constexpr int64_t SCAN_MAX_TWO_LEVEL =
    static_cast<int64_t>(SCAN_BLOCK_ELEMS) * SCAN_BLOCK_ELEMS;

constexpr int WARPS_PER_BLOCK = 4;
constexpr int SEARCH_BLOCK_THREADS = WARPS_PER_BLOCK * WARP_SIZE;

// Crossover limits for native two-pass CSR search vs nvalchemiops fallback.
constexpr int NATIVE_MAX_ATOMS_PBC = 512;
constexpr int NATIVE_MAX_ATOMS_NOPBC = 1024;
constexpr int NATIVE_MAX_BATCHED_ATOMS = 8192;
constexpr int64_t NATIVE_MAX_WORK_PBC = 32768;

// Packed 64-bit metadata layout (META_LEN = 7):
//   0: widest        = max_f n_node[f]
//   1: has_phantom   = 1 if any atype[i] < 0 else 0
//   2: max_work      = max_f (n_node[f] * total_shifts[f]) (0 if non-periodic)
//   3: search        = 0 for matrix, 1 for native with a scalar-precision
//                      square, 2 for native with an FP64 square
//   4: bad_flag      = bitmask (1: bad cell/shift overflow, 2: sum(n_node)!=N,
//                               4: negative n_node)
//   5: max_half_sh   = max_f num_half_shifts[f]            (0 if non-periodic)
//   6: e_valid       = total valid edges when native search ran, else 0
constexpr int META_LEN = 7;

// The skin graph retains the integer image of each directed pair.
// Subtracting the endpoints before the image translation makes reversed
// edges exact negatives, including at the cutoff of a triclinic cell.
template <typename T>
__global__ void verlet_displacements_kernel(const double* coord,
                                            const double* cell,
                                            const int64_t* center,
                                            const int64_t* source,
                                            const int64_t* shift,
                                            const int64_t* end,
                                            int64_t capacity,
                                            double cutoff2,
                                            T* vectors,
                                            bool* keep) {
  const int64_t e = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= capacity) {
    return;
  }
  const bool active = e < *end;
  double rr = 0;
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    double v = 0;
    if (active) {
      v = coord[3 * source[e] + k] - coord[3 * center[e] + k];
      if (cell) {
        double offset = 0;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
          offset += double(shift[3 * e + j]) * cell[3 * j + k];
        }
        v += offset;
      }
    }
    vectors[3 * e + k] = static_cast<T>(v);
    rr += __dmul_rn(v, v);
  }
  keep[e] = active && rr < cutoff2;
}

// === Warp reduction helpers ===

__device__ __forceinline__ int warp_reduce_sum_i32(int val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(FULL_MASK, val, offset);
  }
  return val;
}

__device__ __forceinline__ uint64_t warp_reduce_max_u64(uint64_t val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    uint64_t other = __shfl_xor_sync(FULL_MASK, val, offset);
    if (other > val) {
      val = other;
    }
  }
  return val;
}

__device__ __forceinline__ uint64_t warp_reduce_or_u64(uint64_t val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val |= __shfl_xor_sync(FULL_MASK, val, offset);
  }
  return val;
}

template <bool PERIODIC>
__device__ __forceinline__ bool can_run_native_meta(
    const unsigned long long* meta, int n_atoms) {
  if (meta[1] != 0ULL || meta[4] != 0ULL) {
    return false;
  }
  // A matrix search pads every row and schedules every frame for the
  // widest one. On a batch with multiple populated frames the native
  // traversal instead pays for each frame's own width, up to the point
  // where the quadratic search loses to spatial subdivision.
  const auto widest = meta[0];
  const bool batched = widest < static_cast<unsigned>(n_atoms) &&
                       widest <= NATIVE_MAX_BATCHED_ATOMS;
  if constexpr (PERIODIC) {
    // Allow the nearest 3 x 3 x 3 image stencil even for a wide frame.
    // Bound the work of thin or skewed cells independently of batch size.
    return (batched || widest <= NATIVE_MAX_ATOMS_PBC) &&
           meta[2] <= max(27ULL * widest,
                          static_cast<unsigned long long>(NATIVE_MAX_WORK_PBC));
  } else {
    return batched || widest <= NATIVE_MAX_ATOMS_NOPBC;
  }
}

// === Zero-spill 1- and 2-level exclusive prefix scan ===

template <typename InT, typename OutT, bool WITH_MAX>
__global__ void __launch_bounds__(SCAN_BLOCK_THREADS)
    scan_exclusive_single_block_kernel(const InT* __restrict__ in,
                                       const OutT* __restrict__ max_in,
                                       OutT* __restrict__ out,
                                       int64_t m,
                                       OutT* __restrict__ out_total_a,
                                       OutT* __restrict__ out_total_b,
                                       OutT* __restrict__ out_max) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp_id = tid >> 5;
  const int64_t base = static_cast<int64_t>(tid) * SCAN_ITEMS_PER_THREAD;

  OutT v0 = 0, v1 = 0, v2 = 0, v3 = 0;
  OutT tmax = 0;
  if (base + 0 < m) {
    v0 = static_cast<OutT>(in[base + 0]);
  }
  if (base + 1 < m) {
    v1 = static_cast<OutT>(in[base + 1]);
  }
  if (base + 2 < m) {
    v2 = static_cast<OutT>(in[base + 2]);
  }
  if (base + 3 < m) {
    v3 = static_cast<OutT>(in[base + 3]);
  }

  if constexpr (WITH_MAX) {
    if (max_in != nullptr) {
      if (base + 0 < m) {
        tmax = max(tmax, max_in[base + 0]);
      }
      if (base + 1 < m) {
        tmax = max(tmax, max_in[base + 1]);
      }
      if (base + 2 < m) {
        tmax = max(tmax, max_in[base + 2]);
      }
      if (base + 3 < m) {
        tmax = max(tmax, max_in[base + 3]);
      }
    } else {
      tmax = max(max(v0, v1), max(v2, v3));
    }
  }

  const OutT s1 = v0 + v1;
  const OutT s2 = s1 + v2;
  const OutT tsum = s2 + v3;

  OutT wincl = tsum;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const OutT prev = __shfl_up_sync(FULL_MASK, wincl, off);
    if (lane >= off) {
      wincl += prev;
    }
  }
  const OutT lexcl = wincl - tsum;

  if constexpr (WITH_MAX) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const OutT other = __shfl_xor_sync(FULL_MASK, tmax, off);
      if (other > tmax) {
        tmax = other;
      }
    }
  }

  __shared__ OutT s_warp_sum[8];
  __shared__ OutT s_warp_max[8];
  if (lane == 31) {
    s_warp_sum[warp_id] = wincl;
    if constexpr (WITH_MAX) {
      s_warp_max[warp_id] = tmax;
    }
  }
  __syncthreads();

  if (warp_id == 0) {
    OutT wv = (lane < 8) ? s_warp_sum[lane] : OutT(0);
#pragma unroll
    for (int off = 1; off < 8; off <<= 1) {
      const OutT prev = __shfl_up_sync(FULL_MASK, wv, off);
      if (lane >= off) {
        wv += prev;
      }
    }
    if (lane < 8) {
      s_warp_sum[lane] = wv;
    }
    if constexpr (WITH_MAX) {
      OutT wm = (lane < 8) ? s_warp_max[lane] : OutT(0);
#pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        const OutT other = __shfl_xor_sync(FULL_MASK, wm, off);
        if (other > wm) {
          wm = other;
        }
      }
      if (lane == 0) {
        s_warp_max[0] = wm;
      }
    }
  }
  __syncthreads();

  const OutT woff = (warp_id > 0) ? s_warp_sum[warp_id - 1] : OutT(0);
  const OutT prefix = woff + lexcl;

  if (base + 0 < m) {
    out[base + 0] = prefix;
  }
  if (base + 1 < m) {
    out[base + 1] = prefix + v0;
  }
  if (base + 2 < m) {
    out[base + 2] = prefix + s1;
  }
  if (base + 3 < m) {
    out[base + 3] = prefix + s2;
  }

  if (tid == 0) {
    const OutT total = s_warp_sum[7];
    out[m] = total;
    if (out_total_a != nullptr) {
      *out_total_a = total;
    }
    if (out_total_b != nullptr) {
      *out_total_b = total;
    }
    if constexpr (WITH_MAX) {
      if (out_max != nullptr) {
        *out_max = s_warp_max[0];
      }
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
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp_id = tid >> 5;
  const int64_t block_base =
      static_cast<int64_t>(blockIdx.x) * SCAN_BLOCK_ELEMS;
  const int64_t base =
      block_base + static_cast<int64_t>(tid) * SCAN_ITEMS_PER_THREAD;

  OutT v0 = 0, v1 = 0, v2 = 0, v3 = 0;
  if (base + 0 < m) {
    v0 = static_cast<OutT>(in[base + 0]);
  }
  if (base + 1 < m) {
    v1 = static_cast<OutT>(in[base + 1]);
  }
  if (base + 2 < m) {
    v2 = static_cast<OutT>(in[base + 2]);
  }
  if (base + 3 < m) {
    v3 = static_cast<OutT>(in[base + 3]);
  }

  OutT tmax = 0;
  if constexpr (WITH_MAX) {
    tmax = max(max(v0, v1), max(v2, v3));
  }

  const OutT s1 = v0 + v1;
  const OutT s2 = s1 + v2;
  const OutT tsum = s2 + v3;

  OutT wincl = tsum;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const OutT prev = __shfl_up_sync(FULL_MASK, wincl, off);
    if (lane >= off) {
      wincl += prev;
    }
  }
  const OutT lexcl = wincl - tsum;

  if constexpr (WITH_MAX) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const OutT other = __shfl_xor_sync(FULL_MASK, tmax, off);
      if (other > tmax) {
        tmax = other;
      }
    }
  }

  __shared__ OutT s_warp_sum[8];
  __shared__ OutT s_warp_max[8];
  if (lane == 31) {
    s_warp_sum[warp_id] = wincl;
    if constexpr (WITH_MAX) {
      s_warp_max[warp_id] = tmax;
    }
  }
  __syncthreads();

  if (warp_id == 0) {
    OutT wv = (lane < 8) ? s_warp_sum[lane] : OutT(0);
#pragma unroll
    for (int off = 1; off < 8; off <<= 1) {
      const OutT prev = __shfl_up_sync(FULL_MASK, wv, off);
      if (lane >= off) {
        wv += prev;
      }
    }
    if (lane < 8) {
      s_warp_sum[lane] = wv;
    }
    if constexpr (WITH_MAX) {
      OutT wm = (lane < 8) ? s_warp_max[lane] : OutT(0);
#pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        const OutT other = __shfl_xor_sync(FULL_MASK, wm, off);
        if (other > wm) {
          wm = other;
        }
      }
      if (lane == 0) {
        s_warp_max[0] = wm;
      }
    }
  }
  __syncthreads();

  const OutT woff = (warp_id > 0) ? s_warp_sum[warp_id - 1] : OutT(0);
  const OutT prefix = woff + lexcl;

  if (base + 0 < m) {
    out[base + 0] = prefix;
  }
  if (base + 1 < m) {
    out[base + 1] = prefix + v0;
  }
  if (base + 2 < m) {
    out[base + 2] = prefix + s1;
  }
  if (base + 3 < m) {
    out[base + 3] = prefix + s2;
  }

  if (tid == 0) {
    block_sums[blockIdx.x] = s_warp_sum[7];
    if constexpr (WITH_MAX) {
      block_maxs[blockIdx.x] = s_warp_max[0];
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
  if (base + 0 < m) {
    out[base + 0] += off;
  }
  if (base + 1 < m) {
    out[base + 1] += off;
  }
  if (base + 2 < m) {
    out[base + 2] += off;
  }
  if (base + 3 < m) {
    out[base + 3] += off;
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
  TORCH_CHECK(num_blocks <= SCAN_BLOCK_ELEMS,
              "exclusive scan exceeds two-level capacity");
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

using nv_matrix::Matrix;
using nv_matrix::Optional;
using nv_matrix::Storage;
using nv_matrix::Tensor;

// A warp owns a destination row. Ballot ranks preserve the column order
// across both the count and fill passes without per-edge atomic updates.
template <bool Fill>
__global__ void matrix_rows(Matrix input, Storage output, int32_t* degrees) {
  const int64_t i =
      (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / WARP_SIZE;
  if (i >= input.nodes) {
    return;
  }
  if constexpr (Fill) {
    if (*output.total > output.slots) {
      if ((threadIdx.x & 31) == 0) {
        output.row[i] = 0;
        if (i == 0) {
          output.row[input.nodes] = 0;
        }
      }
      return;
    }
  }
  const int lane = threadIdx.x & 31;
  const int64_t end = input.degree(i);
  int64_t offset = Fill ? output.row[i] : 0;
  for (int64_t start = 0; start < end; start += WARP_SIZE) {
    double dr[3];
    const int32_t j = start + lane < end ? input.edge(i, start + lane, dr) : -1;
    const unsigned valid = __ballot_sync(FULL_MASK, j >= 0);
    if constexpr (Fill) {
      if (j >= 0) {
        const int64_t e = offset + __popc(valid & ((1u << lane) - 1));
        output.write(e, i, j, dr, true);
      }
    }
    offset += __popc(valid);
  }
  if constexpr (!Fill) {
    if (!lane) {
      degrees[i] = static_cast<int32_t>(offset);
    }
  }
}

// Sorting a sentinel above every valid node places all guards after the
// physical permutation. An equal-key stable sort retains destination order.
__global__ void matrix_guards(Storage out, int64_t nodes) {
  const int64_t live = *out.total <= out.slots ? *out.total : 0;
  const int64_t e = live + int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= out.slots) {
    return;
  }
  const int64_t i = nodes ? e % nodes : 0;
  const double zero[3] = {};
  out.write(e, i, out.order ? nodes : i, zero, false);
}

template <typename Index>
__global__ void matrix_source_rows(Storage out,
                                   int64_t n,
                                   const Index* sorted) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t live = *out.total <= out.slots ? *out.total : 0;
  if (i <= n) {
    int64_t lo = 0, hi = live;
    while (lo < hi) {
      const int64_t mid = lo + (hi - lo) / 2;
      if (sorted[mid] < i) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    out.src_row[i] = lo;
  }
  const int64_t e = live + i;
  if (e < out.slots) {
    out.source(e, n ? e % n : 0);
  }
}

void convert_matrix_cuda(const Tensor& pos,
                         const Tensor& batch,
                         const Tensor& matrix,
                         const Tensor& counts,
                         const Optional& shifts,
                         const Optional& cell,
                         const Optional& pbc,
                         const Tensor& types,
                         const Optional& keep,
                         double cutoff,
                         const Tensor& row,
                         const Tensor& source,
                         const Tensor& vectors,
                         const Tensor& total,
                         const Optional& dst,
                         const Optional& mask,
                         const Optional& src_row,
                         const Optional& order) {
  TORCH_CHECK(pos.is_cuda(), "Expected CUDA positions");
  const c10::cuda::CUDAGuard guard(pos.device());
  const auto view = nv_matrix::Conversion(
      pos, batch, matrix, counts, shifts, cell, pbc, types, keep, cutoff, row,
      source, vectors, total, dst, mask, src_row, order);
  const Matrix in = view.input;
  const Storage out = view.output;
  const auto stream = at::cuda::getCurrentCUDAStream();
  const int blocks = (in.nodes + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
  if (in.nodes) {
    auto degrees = at::empty({in.nodes}, counts.options());
    matrix_rows<false><<<blocks, SEARCH_BLOCK_THREADS, 0, stream>>>(
        in, out, degrees.data_ptr<int32_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (in.nodes <= SCAN_MAX_TWO_LEVEL) {
      launch_exclusive_scan<int32_t, int64_t, false>(
          degrees.data_ptr<int32_t>(), out.row, in.nodes, out.total, nullptr,
          row.options(), stream);
    } else {
      row.select(0, 0).zero_();
      auto offsets = row.slice(0, 1);
      at::cumsum_out(offsets, degrees, 0, at::kLong);
      total.copy_(row.select(0, in.nodes));
    }
    matrix_rows<true>
        <<<blocks, SEARCH_BLOCK_THREADS, 0, stream>>>(in, out, nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  } else {
    row.zero_();
    total.zero_();
  }
  constexpr int threads = 256;
  if (out.slots) {
    matrix_guards<<<(out.slots + threads - 1) / threads, threads, 0, stream>>>(
        out, in.nodes);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  if (order) {
    auto keys = out.narrow ? source.view(at::kInt).view({out.slots}) : source;
    auto sorted = at::empty_like(keys);
    auto ranks = *order;
    at::sort_out(sorted, ranks, keys, true, 0, false);
    const auto grid =
        (std::max(out.slots, in.nodes + 1) + threads - 1) / threads;
    if (out.narrow) {
      matrix_source_rows<<<grid, threads, 0, stream>>>(
          out, in.nodes, sorted.data_ptr<int32_t>());
    } else {
      matrix_source_rows<<<grid, threads, 0, stream>>>(
          out, in.nodes, sorted.data_ptr<int64_t>());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

// === Per-frame metadata, FP64 cell inversion, shift range, bounding sphere ===

template <typename scalar_t, typename NNodeT, bool PERIODIC>
__global__ void __launch_bounds__(256, 2)
    frame_meta_kernel(const NNodeT* __restrict__ n_node,
                      const scalar_t* __restrict__ cell,
                      int nf,
                      double rcut,
                      double* __restrict__ inv_cell,
                      int32_t* __restrict__ shift_range,
                      int32_t* __restrict__ num_half_shifts,
                      scalar_t* __restrict__ cell_bound,
                      unsigned long long* __restrict__ meta) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp_id = tid >> 5;
  const int f = blockIdx.x * blockDim.x + tid;

  uint64_t l_widest = 0;
  uint64_t l_max_work = 0;
  uint64_t l_max_half_sh = 0;
  uint64_t l_bad = 0;

  if (f < nf) {
    const int64_t n_f = static_cast<int64_t>(n_node[f]);
    if (n_f < 0) {
      l_bad |= 4ULL;
    } else {
      l_widest = static_cast<uint64_t>(n_f);
    }

    if constexpr (PERIODIC) {
      const scalar_t* c = cell + static_cast<int64_t>(f) * 9;
      const double a0x = static_cast<double>(c[0]);
      const double a0y = static_cast<double>(c[1]);
      const double a0z = static_cast<double>(c[2]);
      const double a1x = static_cast<double>(c[3]);
      const double a1y = static_cast<double>(c[4]);
      const double a1z = static_cast<double>(c[5]);
      const double a2x = static_cast<double>(c[6]);
      const double a2y = static_cast<double>(c[7]);
      const double a2z = static_cast<double>(c[8]);

      const double c0x = a1y * a2z - a1z * a2y;
      const double c0y = a1z * a2x - a1x * a2z;
      const double c0z = a1x * a2y - a1y * a2x;
      const double vol = a0x * c0x + a0y * c0y + a0z * c0z;
      const double inv_vol = (vol != 0.0) ? (1.0 / vol) : 0.0;
      if (!isfinite(vol) || vol == 0.0 || !isfinite(inv_vol)) {
        l_bad |= 1ULL;
        double* inv_out = inv_cell + static_cast<int64_t>(f) * 9;
#pragma unroll
        for (int k = 0; k < 9; ++k) {
          inv_out[k] = 0.0;
        }
        const int64_t f3 = static_cast<int64_t>(f) * 3;
        const int64_t f4 = static_cast<int64_t>(f) * 4;
        shift_range[f3 + 0] = 0;
        shift_range[f3 + 1] = 0;
        shift_range[f3 + 2] = 0;
        num_half_shifts[f] = 1;
        cell_bound[f4 + 0] = scalar_t(0);
        cell_bound[f4 + 1] = scalar_t(0);
        cell_bound[f4 + 2] = scalar_t(0);
        cell_bound[f4 + 3] = scalar_t(0);
      } else {
        double* inv_out = inv_cell + static_cast<int64_t>(f) * 9;
        // Compute reciprocal columns b_k = c_k / vol sequentially to minimize
        // live FP64 register pressure.
        double sr0_d, sr1_d, sr2_d;
        {
          const double bx = c0x * inv_vol;
          const double by = c0y * inv_vol;
          const double bz = c0z * inv_vol;
          inv_out[0] = bx;
          inv_out[1] = by;
          inv_out[2] = bz;
          const double dk = sqrt(bx * bx + by * by + bz * bz);
          sr0_d = (rcut > 0.0) ? ceil(dk * rcut + 1e-9) : 0.0;
        }
        {
          const double bx = (a2y * a0z - a2z * a0y) * inv_vol;
          const double by = (a2z * a0x - a2x * a0z) * inv_vol;
          const double bz = (a2x * a0y - a2y * a0x) * inv_vol;
          inv_out[3] = bx;
          inv_out[4] = by;
          inv_out[5] = bz;
          const double dk = sqrt(bx * bx + by * by + bz * bz);
          sr1_d = (rcut > 0.0) ? ceil(dk * rcut + 1e-9) : 0.0;
        }
        {
          const double bx = (a0y * a1z - a0z * a1y) * inv_vol;
          const double by = (a0z * a1x - a0x * a1z) * inv_vol;
          const double bz = (a0x * a1y - a0y * a1x) * inv_vol;
          inv_out[6] = bx;
          inv_out[7] = by;
          inv_out[8] = bz;
          const double dk = sqrt(bx * bx + by * by + bz * bz);
          sr2_d = (rcut > 0.0) ? ceil(dk * rcut + 1e-9) : 0.0;
        }

        const int64_t f3 = static_cast<int64_t>(f) * 3;
        if (!isfinite(sr0_d) || !isfinite(sr1_d) || !isfinite(sr2_d) ||
            sr0_d > 1e5 || sr1_d > 1e5 || sr2_d > 1e5) {
          l_bad |= 1ULL;
          shift_range[f3 + 0] = 0;
          shift_range[f3 + 1] = 0;
          shift_range[f3 + 2] = 0;
          num_half_shifts[f] = 1;
        } else {
          const int64_t s0 = static_cast<int64_t>(sr0_d);
          const int64_t s1 = static_cast<int64_t>(sr1_d);
          const int64_t s2 = static_cast<int64_t>(sr2_d);
          shift_range[f3 + 0] = static_cast<int32_t>(s0);
          shift_range[f3 + 1] = static_cast<int32_t>(s1);
          shift_range[f3 + 2] = static_cast<int32_t>(s2);

          const int64_t k1 = 2 * s1 + 1;
          const int64_t k2 = 2 * s2 + 1;
          const int64_t total_sh = (2 * s0 + 1) * k1 * k2;
          const int64_t half_sh = s0 * k1 * k2 + s1 * k2 + s2 + 1;
          if (half_sh > static_cast<int64_t>(INT32_MAX)) {
            l_bad |= 1ULL;
            num_half_shifts[f] = 1;
          } else {
            num_half_shifts[f] = static_cast<int32_t>(half_sh);
          }
          l_max_half_sh = static_cast<uint64_t>(half_sh);
          if (n_f > 0) {
            l_max_work =
                static_cast<uint64_t>(n_f) * static_cast<uint64_t>(total_sh);
          }
        }

        // Exact circumsphere of the unit parallelepiped [0, 1]^3:
        // center = 0.5*(a0 + a1 + a2), radius = 0.5 * max(|a0 +/- a1 +/- a2|).
        const double chx = 0.5 * (a0x + a1x + a2x);
        const double chy = 0.5 * (a0y + a1y + a2y);
        const double chz = 0.5 * (a0z + a1z + a2z);
        double max_diag_sq = 0.0;
        {
          const double dx = a0x + a1x + a2x, dy = a0y + a1y + a2y,
                       dz = a0z + a1z + a2z;
          max_diag_sq = max(max_diag_sq, dx * dx + dy * dy + dz * dz);
        }
        {
          const double dx = a0x + a1x - a2x, dy = a0y + a1y - a2y,
                       dz = a0z + a1z - a2z;
          max_diag_sq = max(max_diag_sq, dx * dx + dy * dy + dz * dz);
        }
        {
          const double dx = a0x - a1x + a2x, dy = a0y - a1y + a2y,
                       dz = a0z - a1z + a2z;
          max_diag_sq = max(max_diag_sq, dx * dx + dy * dy + dz * dz);
        }
        {
          const double dx = a0x - a1x - a2x, dy = a0y - a1y - a2y,
                       dz = a0z - a1z - a2z;
          max_diag_sq = max(max_diag_sq, dx * dx + dy * dy + dz * dz);
        }
        const double r_cell = 0.5 * sqrt(max_diag_sq) * (1.0 + 1e-4) + 1e-3;
        const int64_t f4 = static_cast<int64_t>(f) * 4;
        cell_bound[f4 + 0] = static_cast<scalar_t>(chx);
        cell_bound[f4 + 1] = static_cast<scalar_t>(chy);
        cell_bound[f4 + 2] = static_cast<scalar_t>(chz);
        cell_bound[f4 + 3] = static_cast<scalar_t>(r_cell);
      }
    }
  }

  l_widest = warp_reduce_max_u64(l_widest);
  l_bad = warp_reduce_or_u64(l_bad);
  if constexpr (PERIODIC) {
    l_max_work = warp_reduce_max_u64(l_max_work);
    l_max_half_sh = warp_reduce_max_u64(l_max_half_sh);
  }

  __shared__ uint64_t s_widest[8];
  __shared__ uint64_t s_bad[8];
  __shared__ uint64_t s_work[8];
  __shared__ uint64_t s_hsh[8];

  if (lane == 0) {
    s_widest[warp_id] = l_widest;
    s_bad[warp_id] = l_bad;
    if constexpr (PERIODIC) {
      s_work[warp_id] = l_max_work;
      s_hsh[warp_id] = l_max_half_sh;
    }
  }
  __syncthreads();

  if (warp_id == 0) {
    uint64_t w0 = (lane < 8) ? s_widest[lane] : 0ULL;
    uint64_t b0 = (lane < 8) ? s_bad[lane] : 0ULL;
    w0 = warp_reduce_max_u64(w0);
    b0 = warp_reduce_or_u64(b0);
    if (lane == 0) {
      if (w0 > 0ULL) {
        atomicMax(&meta[0], static_cast<unsigned long long>(w0));
      }
      if (b0 != 0ULL) {
        atomicOr(&meta[4], static_cast<unsigned long long>(b0));
      }
    }
    if constexpr (PERIODIC) {
      uint64_t wk = (lane < 8) ? s_work[lane] : 0ULL;
      uint64_t hsh = (lane < 8) ? s_hsh[lane] : 0ULL;
      wk = warp_reduce_max_u64(wk);
      hsh = warp_reduce_max_u64(hsh);
      if (lane == 0) {
        if (wk > 0ULL) {
          atomicMax(&meta[2], static_cast<unsigned long long>(wk));
        }
        if (hsh > 0ULL) {
          atomicMax(&meta[5], static_cast<unsigned long long>(hsh));
        }
      }
    }
  }
}

// === Per-atom batch_idx, phantom check, and periodic coordinate wrap ===

template <typename scalar_t, typename AtypeT, bool PERIODIC, bool WRITE_WRAP>
__global__ void __launch_bounds__(256)
    prep_atoms_and_wrap_kernel(const scalar_t* __restrict__ coord,
                               const AtypeT* __restrict__ atype,
                               const int32_t* __restrict__ batch_ptr,
                               const scalar_t* __restrict__ cell,
                               const double* __restrict__ inv_cell,
                               int n_atoms,
                               int nf,
                               int32_t* __restrict__ batch_idx,
                               scalar_t* __restrict__ coord_norm,
                               double* __restrict__ wrap_shift,
                               unsigned long long* __restrict__ meta) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int lane = threadIdx.x & 31;

  if (i == 0 && batch_ptr[nf] != n_atoms) {
    atomicOr(&meta[4], 2ULL);
  }

  bool is_phantom = false;
  if (i < n_atoms) {
    // Upper-bound binary search on batch_ptr[0..nf] handles empty frames
    // cleanly.
    int lo = 0;
    int hi = nf;
    while (lo < hi) {
      const int mid = (lo + hi) >> 1;
      if (batch_ptr[mid] <= i) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    int f = lo - 1;
    if (f < 0) {
      f = 0;
    }
    if (f >= nf) {
      f = nf - 1;
    }
    batch_idx[i] = static_cast<int32_t>(f);

    is_phantom = (atype[i] < static_cast<AtypeT>(0));

    if constexpr (PERIODIC) {
      const int64_t i3 = static_cast<int64_t>(i) * 3;
      const scalar_t rx = coord[i3 + 0];
      const scalar_t ry = coord[i3 + 1];
      const scalar_t rz = coord[i3 + 2];
      const double* inv_c = inv_cell + static_cast<int64_t>(f) * 9;
      const double rxd = static_cast<double>(rx);
      const double ryd = static_cast<double>(ry);
      const double rzd = static_cast<double>(rz);

      const double w0 = floor(rxd * inv_c[0] + ryd * inv_c[1] + rzd * inv_c[2]);
      const double w1 = floor(rxd * inv_c[3] + ryd * inv_c[4] + rzd * inv_c[5]);
      const double w2 = floor(rxd * inv_c[6] + ryd * inv_c[7] + rzd * inv_c[8]);

      const scalar_t* c = cell + static_cast<int64_t>(f) * 9;
      const double nx = rxd - (w0 * static_cast<double>(c[0]) +
                               w1 * static_cast<double>(c[3]) +
                               w2 * static_cast<double>(c[6]));
      const double ny = ryd - (w0 * static_cast<double>(c[1]) +
                               w1 * static_cast<double>(c[4]) +
                               w2 * static_cast<double>(c[7]));
      const double nz = rzd - (w0 * static_cast<double>(c[2]) +
                               w1 * static_cast<double>(c[5]) +
                               w2 * static_cast<double>(c[8]));
      coord_norm[i3 + 0] = static_cast<scalar_t>(nx);
      coord_norm[i3 + 1] = static_cast<scalar_t>(ny);
      coord_norm[i3 + 2] = static_cast<scalar_t>(nz);
      if constexpr (WRITE_WRAP) {
        wrap_shift[i3 + 0] = w0;
        wrap_shift[i3 + 1] = w1;
        wrap_shift[i3 + 2] = w2;
      }
    }
  }

  if (__any_sync(FULL_MASK, is_phantom) && lane == 0) {
    atomicOr(&meta[1], 1ULL);
  }
}

// === Shared pair-displacement helpers (identical across count and fill) ===

template <typename scalar_t>
__device__ __forceinline__ bool eval_pair_pbc(
    const scalar_t* __restrict__ coord_norm,
    int j,
    scalar_t rx,
    scalar_t ry,
    scalar_t rz,
    scalar_t svx,
    scalar_t svy,
    scalar_t svz,
    scalar_t rcut_sq,
    scalar_t& dx,
    scalar_t& dy,
    scalar_t& dz) {
  const int64_t j3 = static_cast<int64_t>(j) * 3;
  dx = (coord_norm[j3 + 0] - rx) + svx;
  dy = (coord_norm[j3 + 1] - ry) + svy;
  dz = (coord_norm[j3 + 2] - rz) + svz;
  return (dx * dx + dy * dy + dz * dz) < rcut_sq;
}

template <typename scalar_t>
__device__ __forceinline__ bool eval_pair_nopbc(
    const scalar_t* __restrict__ coord_norm,
    int j,
    scalar_t rx,
    scalar_t ry,
    scalar_t rz,
    scalar_t rcut_sq,
    scalar_t& dx,
    scalar_t& dy,
    scalar_t& dz) {
  const int64_t j3 = static_cast<int64_t>(j) * 3;
  dx = coord_norm[j3 + 0] - rx;
  dy = coord_norm[j3 + 1] - ry;
  dz = coord_norm[j3 + 2] - rz;
  return (dx * dx + dy * dy + dz * dz) < rcut_sq;
}

// === Native ragged Pass 1: warp-per-atom neighbor count ===

template <typename scalar_t, bool PERIODIC>
__global__ void __launch_bounds__(SEARCH_BLOCK_THREADS, 4)
    ragged_count_neighbors_kernel(const scalar_t* __restrict__ coord_norm,
                                  const int32_t* __restrict__ batch_idx,
                                  const int32_t* __restrict__ batch_ptr,
                                  const scalar_t* __restrict__ cell,
                                  const int32_t* __restrict__ shift_range,
                                  const scalar_t* __restrict__ cell_bound,
                                  unsigned long long* __restrict__ meta,
                                  int n_atoms,
                                  scalar_t rcut,
                                  scalar_t square_fp64,
                                  int64_t cell_list_threshold,
                                  int32_t* __restrict__ deg) {
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int i = blockIdx.x * WARPS_PER_BLOCK + warp_in_blk;
  if (i >= n_atoms) {
    return;
  }

  if (!can_run_native_meta<PERIODIC>(meta, n_atoms)) {
    if (lane == 0) {
      deg[i] = 0;
    }
    return;
  }

  // The naive NV search squares the radius before rounding it to the
  // coordinate type. The cell list rounds first. Preserve the boundary
  // of the selected search and report that choice to the fill pass.
  const bool naive = static_cast<int64_t>(meta[0]) < cell_list_threshold;
  const scalar_t rcut_sq = naive ? square_fp64 : rcut * rcut;
  if (i == 0 && lane == 0) {
    meta[3] = naive ? 2 : 1;
  }

  const int f = batch_idx[i];
  const int start = batch_ptr[f];
  const int n_f = batch_ptr[f + 1] - start;
  const int64_t i3 = static_cast<int64_t>(i) * 3;
  const scalar_t rx = coord_norm[i3 + 0];
  const scalar_t ry = coord_norm[i3 + 1];
  const scalar_t rz = coord_norm[i3 + 2];

  int cnt = 0;

  if constexpr (!PERIODIC) {
    for (int j_loc = lane; j_loc < n_f; j_loc += WARP_SIZE) {
      const int j = start + j_loc;
      if (j == i) {
        continue;
      }
      scalar_t dx, dy, dz;
      if (eval_pair_nopbc(coord_norm, j, rx, ry, rz, rcut_sq, dx, dy, dz)) {
        ++cnt;
      }
    }
  } else {
    const scalar_t* c = cell + static_cast<int64_t>(f) * 9;
    const scalar_t a0x = c[0], a0y = c[1], a0z = c[2];
    const scalar_t a1x = c[3], a1y = c[4], a1z = c[5];
    const scalar_t a2x = c[6], a2y = c[7], a2z = c[8];
    const int64_t f3 = static_cast<int64_t>(f) * 3;
    const int64_t f4 = static_cast<int64_t>(f) * 4;
    const int sx = shift_range[f3 + 0];
    const int sy = shift_range[f3 + 1];
    const int sz = shift_range[f3 + 2];
    const scalar_t chx = cell_bound[f4 + 0];
    const scalar_t chy = cell_bound[f4 + 1];
    const scalar_t chz = cell_bound[f4 + 2];
    const scalar_t bound = rcut + cell_bound[f4 + 3];
    const scalar_t bound_sq = bound * bound;

    if (n_f < WARP_SIZE) {
      // Small frames: parallelize across shifts so all 32 lanes stay busy and
      // share L1-broadcast reads of coord_norm[j].
      const int dy_size = 2 * sy + 1;
      const int dz_size = 2 * sz + 1;
      const int total_sh = (2 * sx + 1) * dy_size * dz_size;
      for (int s_base = 0; s_base < total_sh; s_base += WARP_SIZE) {
        const int s = s_base + lane;
        bool active = false;
        bool zero_sh = false;
        scalar_t svx = 0, svy = 0, svz = 0;
        if (s < total_sh) {
          int rem = s;
          const int iz = (rem % dz_size) - sz;
          rem /= dz_size;
          const int iy = (rem % dy_size) - sy;
          const int ix = (rem / dy_size) - sx;
          const scalar_t fx = static_cast<scalar_t>(ix);
          const scalar_t fy = static_cast<scalar_t>(iy);
          const scalar_t fz = static_cast<scalar_t>(iz);
          svx = fx * a0x + fy * a1x + fz * a2x;
          svy = fx * a0y + fy * a1y + fz * a2y;
          svz = fx * a0z + fy * a1z + fz * a2z;
          const scalar_t cdx = (chx - rx) + svx;
          const scalar_t cdy = (chy - ry) + svy;
          const scalar_t cdz = (chz - rz) + svz;
          active = (cdx * cdx + cdy * cdy + cdz * cdz) <= bound_sq;
          zero_sh = (ix == 0 && iy == 0 && iz == 0);
        }
        if (__ballot_sync(FULL_MASK, active) == 0u) {
          continue;
        }
        for (int j_loc = 0; j_loc < n_f; ++j_loc) {
          const int j = start + j_loc;
          if (active && !(zero_sh && j == i)) {
            scalar_t dx, dy, dz;
            if (eval_pair_pbc(coord_norm, j, rx, ry, rz, svx, svy, svz, rcut_sq,
                              dx, dy, dz)) {
              ++cnt;
            }
          }
        }
      }
    } else {
      // Larger frames (n_f >= 32): uniform shift iteration with sphere
      // skip and coalesced 32-wide atom iteration.
      for (int ix = -sx; ix <= sx; ++ix) {
        const scalar_t fx = static_cast<scalar_t>(ix);
        const scalar_t x0 = fx * a0x;
        const scalar_t y0 = fx * a0y;
        const scalar_t z0 = fx * a0z;
        for (int iy = -sy; iy <= sy; ++iy) {
          const scalar_t fy = static_cast<scalar_t>(iy);
          const scalar_t x1 = x0 + fy * a1x;
          const scalar_t y1 = y0 + fy * a1y;
          const scalar_t z1 = z0 + fy * a1z;
          for (int iz = -sz; iz <= sz; ++iz) {
            const scalar_t fz = static_cast<scalar_t>(iz);
            const scalar_t svx = x1 + fz * a2x;
            const scalar_t svy = y1 + fz * a2y;
            const scalar_t svz = z1 + fz * a2z;
            const scalar_t cdx = (chx - rx) + svx;
            const scalar_t cdy = (chy - ry) + svy;
            const scalar_t cdz = (chz - rz) + svz;
            if ((cdx * cdx + cdy * cdy + cdz * cdz) > bound_sq) {
              continue;
            }
            const bool zero_sh = (ix == 0 && iy == 0 && iz == 0);
            for (int j_loc = lane; j_loc < n_f; j_loc += WARP_SIZE) {
              const int j = start + j_loc;
              if (zero_sh && j == i) {
                continue;
              }
              scalar_t dx, dy, dz;
              if (eval_pair_pbc(coord_norm, j, rx, ry, rz, svx, svy, svz,
                                rcut_sq, dx, dy, dz)) {
                ++cnt;
              }
            }
          }
        }
      }
    }
  }

  cnt = warp_reduce_sum_i32(cnt);
  if (lane == 0) {
    deg[i] = static_cast<int32_t>(cnt);
  }
}

// === Native ragged Pass 2: lock-free warp-ballot CSR fill ===

template <typename scalar_t, bool PERIODIC, bool WRITE_GRAD_META>
__global__ void __launch_bounds__(SEARCH_BLOCK_THREADS, 4)
    ragged_fill_neighbors_kernel(const scalar_t* __restrict__ coord_norm,
                                 const int32_t* __restrict__ batch_idx,
                                 const int32_t* __restrict__ batch_ptr,
                                 const scalar_t* __restrict__ cell,
                                 const int32_t* __restrict__ shift_range,
                                 const scalar_t* __restrict__ cell_bound,
                                 const int64_t* __restrict__ row_ptr,
                                 int n_atoms,
                                 int64_t e_valid,
                                 scalar_t rcut,
                                 scalar_t rcut_sq,
                                 int64_t* __restrict__ src_out,
                                 int64_t* __restrict__ dst_out,
                                 scalar_t* __restrict__ edge_vec_out,
                                 bool* __restrict__ edge_mask_out,
                                 int32_t* __restrict__ shift_out,
                                 int64_t* __restrict__ edge_frame_out) {
  // Trailing 2 guard edges: index = (0, 0), edge_vec = 0, edge_mask = False.
  if (blockIdx.x == 0 && threadIdx.x < 2) {
    const int64_t g = e_valid + static_cast<int64_t>(threadIdx.x);
    src_out[g] = 0;
    dst_out[g] = 0;
    edge_mask_out[g] = false;
    if constexpr (!WRITE_GRAD_META) {
      edge_vec_out[3 * g + 0] = scalar_t(0);
      edge_vec_out[3 * g + 1] = scalar_t(0);
      edge_vec_out[3 * g + 2] = scalar_t(0);
    }
  }

  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int i = blockIdx.x * WARPS_PER_BLOCK + warp_in_blk;
  if (i >= n_atoms) {
    return;
  }

  int64_t out_pos = row_ptr[i];
  const int64_t out_end = row_ptr[i + 1];
  if (out_pos == out_end) {
    return;
  }

  const int f = batch_idx[i];
  const int start = batch_ptr[f];
  const int n_f = batch_ptr[f + 1] - start;
  const int64_t i3 = static_cast<int64_t>(i) * 3;
  const scalar_t rx = coord_norm[i3 + 0];
  const scalar_t ry = coord_norm[i3 + 1];
  const scalar_t rz = coord_norm[i3 + 2];

  if constexpr (!PERIODIC) {
    for (int j_base = 0; j_base < n_f; j_base += WARP_SIZE) {
      const int j_loc = j_base + lane;
      const int j = start + j_loc;
      scalar_t dx = 0, dy = 0, dz = 0;
      bool hit = false;
      if (j_loc < n_f && j != i) {
        hit = eval_pair_nopbc(coord_norm, j, rx, ry, rz, rcut_sq, dx, dy, dz);
      }
      const unsigned mask = __ballot_sync(FULL_MASK, hit);
      if (mask != 0u) {
        if (hit) {
          const int64_t e = out_pos + __popc(mask & ((1u << lane) - 1u));
          if (e < out_end) {
            src_out[e] = static_cast<int64_t>(j);
            dst_out[e] = static_cast<int64_t>(i);
            edge_mask_out[e] = true;
            if constexpr (!WRITE_GRAD_META) {
              edge_vec_out[3 * e + 0] = dx;
              edge_vec_out[3 * e + 1] = dy;
              edge_vec_out[3 * e + 2] = dz;
            }
          }
        }
        out_pos += __popc(mask);
      }
    }
  } else {
    const scalar_t* c = cell + static_cast<int64_t>(f) * 9;
    const scalar_t a0x = c[0], a0y = c[1], a0z = c[2];
    const scalar_t a1x = c[3], a1y = c[4], a1z = c[5];
    const scalar_t a2x = c[6], a2y = c[7], a2z = c[8];
    const int64_t f3 = static_cast<int64_t>(f) * 3;
    const int64_t f4 = static_cast<int64_t>(f) * 4;
    const int sx = shift_range[f3 + 0];
    const int sy = shift_range[f3 + 1];
    const int sz = shift_range[f3 + 2];
    const scalar_t chx = cell_bound[f4 + 0];
    const scalar_t chy = cell_bound[f4 + 1];
    const scalar_t chz = cell_bound[f4 + 2];
    const scalar_t bound = rcut + cell_bound[f4 + 3];
    const scalar_t bound_sq = bound * bound;

    if (n_f < WARP_SIZE) {
      const int dy_size = 2 * sy + 1;
      const int dz_size = 2 * sz + 1;
      const int total_sh = (2 * sx + 1) * dy_size * dz_size;
      for (int s_base = 0; s_base < total_sh; s_base += WARP_SIZE) {
        const int s = s_base + lane;
        bool active = false;
        bool zero_sh = false;
        int ix = 0, iy = 0, iz = 0;
        scalar_t svx = 0, svy = 0, svz = 0;
        if (s < total_sh) {
          int rem = s;
          iz = (rem % dz_size) - sz;
          rem /= dz_size;
          iy = (rem % dy_size) - sy;
          ix = (rem / dy_size) - sx;
          const scalar_t fx = static_cast<scalar_t>(ix);
          const scalar_t fy = static_cast<scalar_t>(iy);
          const scalar_t fz = static_cast<scalar_t>(iz);
          svx = fx * a0x + fy * a1x + fz * a2x;
          svy = fx * a0y + fy * a1y + fz * a2y;
          svz = fx * a0z + fy * a1z + fz * a2z;
          const scalar_t cdx = (chx - rx) + svx;
          const scalar_t cdy = (chy - ry) + svy;
          const scalar_t cdz = (chz - rz) + svz;
          active = (cdx * cdx + cdy * cdy + cdz * cdz) <= bound_sq;
          zero_sh = (ix == 0 && iy == 0 && iz == 0);
        }
        if (__ballot_sync(FULL_MASK, active) == 0u) {
          continue;
        }
        for (int j_loc = 0; j_loc < n_f; ++j_loc) {
          const int j = start + j_loc;
          scalar_t dx = 0, dy = 0, dz = 0;
          bool hit = false;
          if (active && !(zero_sh && j == i)) {
            hit = eval_pair_pbc(coord_norm, j, rx, ry, rz, svx, svy, svz,
                                rcut_sq, dx, dy, dz);
          }
          const unsigned mask = __ballot_sync(FULL_MASK, hit);
          if (mask != 0u) {
            if (hit) {
              const int64_t e = out_pos + __popc(mask & ((1u << lane) - 1u));
              if (e < out_end) {
                src_out[e] = static_cast<int64_t>(j);
                dst_out[e] = static_cast<int64_t>(i);
                edge_mask_out[e] = true;
                if constexpr (!WRITE_GRAD_META) {
                  edge_vec_out[3 * e + 0] = dx;
                  edge_vec_out[3 * e + 1] = dy;
                  edge_vec_out[3 * e + 2] = dz;
                } else {
                  shift_out[3 * e + 0] = static_cast<int32_t>(ix);
                  shift_out[3 * e + 1] = static_cast<int32_t>(iy);
                  shift_out[3 * e + 2] = static_cast<int32_t>(iz);
                  edge_frame_out[e] = static_cast<int64_t>(f);
                }
              }
            }
            out_pos += __popc(mask);
          }
        }
      }
    } else {
      for (int ix = -sx; ix <= sx; ++ix) {
        const scalar_t fx = static_cast<scalar_t>(ix);
        const scalar_t x0 = fx * a0x;
        const scalar_t y0 = fx * a0y;
        const scalar_t z0 = fx * a0z;
        for (int iy = -sy; iy <= sy; ++iy) {
          const scalar_t fy = static_cast<scalar_t>(iy);
          const scalar_t x1 = x0 + fy * a1x;
          const scalar_t y1 = y0 + fy * a1y;
          const scalar_t z1 = z0 + fy * a1z;
          for (int iz = -sz; iz <= sz; ++iz) {
            const scalar_t fz = static_cast<scalar_t>(iz);
            const scalar_t svx = x1 + fz * a2x;
            const scalar_t svy = y1 + fz * a2y;
            const scalar_t svz = z1 + fz * a2z;
            const scalar_t cdx = (chx - rx) + svx;
            const scalar_t cdy = (chy - ry) + svy;
            const scalar_t cdz = (chz - rz) + svz;
            if ((cdx * cdx + cdy * cdy + cdz * cdz) > bound_sq) {
              continue;
            }
            const bool zero_sh = (ix == 0 && iy == 0 && iz == 0);
            for (int j_base = 0; j_base < n_f; j_base += WARP_SIZE) {
              const int j_loc = j_base + lane;
              const int j = start + j_loc;
              scalar_t dx = 0, dy = 0, dz = 0;
              bool hit = false;
              if (j_loc < n_f && !(zero_sh && j == i)) {
                hit = eval_pair_pbc(coord_norm, j, rx, ry, rz, svx, svy, svz,
                                    rcut_sq, dx, dy, dz);
              }
              const unsigned mask = __ballot_sync(FULL_MASK, hit);
              if (mask != 0u) {
                if (hit) {
                  const int64_t e =
                      out_pos + __popc(mask & ((1u << lane) - 1u));
                  if (e < out_end) {
                    src_out[e] = static_cast<int64_t>(j);
                    dst_out[e] = static_cast<int64_t>(i);
                    edge_mask_out[e] = true;
                    if constexpr (!WRITE_GRAD_META) {
                      edge_vec_out[3 * e + 0] = dx;
                      edge_vec_out[3 * e + 1] = dy;
                      edge_vec_out[3 * e + 2] = dz;
                    } else {
                      shift_out[3 * e + 0] = static_cast<int32_t>(ix);
                      shift_out[3 * e + 1] = static_cast<int32_t>(iy);
                      shift_out[3 * e + 2] = static_cast<int32_t>(iz);
                      edge_frame_out[e] = static_cast<int64_t>(f);
                    }
                  }
                }
                out_pos += __popc(mask);
              }
            }
          }
        }
      }
    }
  }
}

// === Path 2: Fused warp-per-atom decode of nvalchemiops dense matrix ===

template <typename scalar_t, bool PERIODIC, bool WRITE_GRAD_META>
__global__ void __launch_bounds__(SEARCH_BLOCK_THREADS)
    decode_nv_matrix_kernel(const int32_t* __restrict__ neighbor_matrix,
                            const int32_t* __restrict__ num_neighbors,
                            const int32_t* __restrict__ shifts,
                            const int64_t* __restrict__ row_ptr,
                            const scalar_t* __restrict__ coord_norm,
                            const scalar_t* __restrict__ cell,
                            const int32_t* __restrict__ batch_idx,
                            int n_atoms,
                            int cap,
                            int64_t e_valid,
                            int64_t* __restrict__ src_out,
                            int64_t* __restrict__ dst_out,
                            scalar_t* __restrict__ edge_vec_out,
                            bool* __restrict__ edge_mask_out,
                            int32_t* __restrict__ shift_out,
                            int64_t* __restrict__ edge_frame_out) {
  if (blockIdx.x == 0 && threadIdx.x < 2) {
    const int64_t g = e_valid + static_cast<int64_t>(threadIdx.x);
    src_out[g] = 0;
    dst_out[g] = 0;
    edge_mask_out[g] = false;
    if constexpr (!WRITE_GRAD_META) {
      edge_vec_out[3 * g + 0] = scalar_t(0);
      edge_vec_out[3 * g + 1] = scalar_t(0);
      edge_vec_out[3 * g + 2] = scalar_t(0);
    }
  }

  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int i = blockIdx.x * WARPS_PER_BLOCK + warp_in_blk;
  if (i >= n_atoms) {
    return;
  }

  const int cnt = min(num_neighbors[i], cap);
  if (cnt <= 0) {
    return;
  }

  const int64_t out_base = row_ptr[i];
  const int64_t row_off = static_cast<int64_t>(i) * static_cast<int64_t>(cap);
  const int f = batch_idx[i];

  scalar_t rx = 0, ry = 0, rz = 0;
  scalar_t a0x = 0, a0y = 0, a0z = 0;
  scalar_t a1x = 0, a1y = 0, a1z = 0;
  scalar_t a2x = 0, a2y = 0, a2z = 0;
  if constexpr (!WRITE_GRAD_META) {
    const int64_t i3 = static_cast<int64_t>(i) * 3;
    rx = coord_norm[i3 + 0];
    ry = coord_norm[i3 + 1];
    rz = coord_norm[i3 + 2];
    if constexpr (PERIODIC) {
      const scalar_t* c = cell + static_cast<int64_t>(f) * 9;
      a0x = c[0];
      a0y = c[1];
      a0z = c[2];
      a1x = c[3];
      a1y = c[4];
      a1z = c[5];
      a2x = c[6];
      a2y = c[7];
      a2z = c[8];
    }
  }

  for (int slot = lane; slot < cnt; slot += WARP_SIZE) {
    const int64_t e = out_base + static_cast<int64_t>(slot);
    if (e < 0 || e >= e_valid) {
      continue;
    }
    const int64_t idx = row_off + static_cast<int64_t>(slot);
    const int j = neighbor_matrix[idx];
    src_out[e] = static_cast<int64_t>(j);
    dst_out[e] = static_cast<int64_t>(i);
    edge_mask_out[e] = true;

    if constexpr (!WRITE_GRAD_META) {
      const int64_t j3 = static_cast<int64_t>(j) * 3;
      scalar_t dx = coord_norm[j3 + 0] - rx;
      scalar_t dy = coord_norm[j3 + 1] - ry;
      scalar_t dz = coord_norm[j3 + 2] - rz;
      if constexpr (PERIODIC) {
        const scalar_t s0 = static_cast<scalar_t>(shifts[3 * idx + 0]);
        const scalar_t s1 = static_cast<scalar_t>(shifts[3 * idx + 1]);
        const scalar_t s2 = static_cast<scalar_t>(shifts[3 * idx + 2]);
        dx += s0 * a0x + s1 * a1x + s2 * a2x;
        dy += s0 * a0y + s1 * a1y + s2 * a2y;
        dz += s0 * a0z + s1 * a1z + s2 * a2z;
      }
      edge_vec_out[3 * e + 0] = dx;
      edge_vec_out[3 * e + 1] = dy;
      edge_vec_out[3 * e + 2] = dz;
    } else if constexpr (PERIODIC) {
      shift_out[3 * e + 0] = shifts[3 * idx + 0];
      shift_out[3 * e + 1] = shifts[3 * idx + 1];
      shift_out[3 * e + 2] = shifts[3 * idx + 2];
      edge_frame_out[e] = static_cast<int64_t>(f);
    }
  }
}

// === Host dispatch wrappers ===

template <typename scalar_t, bool PERIODIC>
void launch_prep_and_count_typed(const torch::Tensor& coord,
                                 const torch::Tensor& atype,
                                 const torch::Tensor& n_node,
                                 const torch::Tensor& cell,
                                 double rcut,
                                 bool write_wrap,
                                 torch::Tensor& batch_idx,
                                 torch::Tensor& batch_ptr,
                                 torch::Tensor& coord_norm,
                                 torch::Tensor& wrap_shift,
                                 torch::Tensor& shift_range,
                                 torch::Tensor& num_half_shifts,
                                 torch::Tensor& cell_bound,
                                 torch::Tensor& row_ptr,
                                 torch::Tensor& meta_dev,
                                 int64_t cell_list_threshold,
                                 cudaStream_t stream) {
  const int n_atoms = static_cast<int>(coord.size(0));
  const int nf = static_cast<int>(n_node.size(0));
  const auto i32_opts = coord.options().dtype(torch::kInt32);
  const auto i64_opts = coord.options().dtype(torch::kInt64);
  const auto f64_opts = coord.options().dtype(torch::kFloat64);

  // Step 1. Exclusive scan of n_node -> batch_ptr (nf + 1,) int32.
  if (nf == 0) {
    batch_ptr.zero_();
    row_ptr.zero_();
    if (n_atoms > 0) {
      meta_dev.index_put_({4}, 2);
      batch_idx.zero_();
      if constexpr (PERIODIC) {
        coord_norm.zero_();
        if (write_wrap) {
          wrap_shift.zero_();
        }
      }
    }
    return;
  }
  if (nf <= SCAN_MAX_TWO_LEVEL) {
    if (n_node.scalar_type() == torch::kInt64) {
      launch_exclusive_scan<int64_t, int32_t, false>(
          n_node.data_ptr<int64_t>(), batch_ptr.data_ptr<int32_t>(), nf,
          nullptr, nullptr, i32_opts, stream);
    } else {
      launch_exclusive_scan<int32_t, int32_t, false>(
          n_node.data_ptr<int32_t>(), batch_ptr.data_ptr<int32_t>(), nf,
          nullptr, nullptr, i32_opts, stream);
    }
  } else {
    batch_ptr.index_put_({0}, 0);
    batch_ptr.slice(0, 1, nf + 1).copy_(n_node.cumsum(0).to(torch::kInt32));
  }

  // Step 2. Frame metadata, FP64 cell inverse, shift ranges, circumspheres.
  torch::Tensor inv_cell;
  double* inv_cell_ptr = nullptr;
  const scalar_t* cell_ptr = nullptr;
  int32_t* shift_range_ptr = nullptr;
  int32_t* num_half_ptr = nullptr;
  scalar_t* cell_bound_ptr = nullptr;
  if constexpr (PERIODIC) {
    inv_cell = at::empty({nf, 9}, f64_opts);
    inv_cell_ptr = inv_cell.data_ptr<double>();
    cell_ptr = cell.data_ptr<scalar_t>();
    shift_range_ptr = shift_range.data_ptr<int32_t>();
    num_half_ptr = num_half_shifts.data_ptr<int32_t>();
    cell_bound_ptr = cell_bound.data_ptr<scalar_t>();
  }

  auto* meta_u64 =
      reinterpret_cast<unsigned long long*>(meta_dev.data_ptr<int64_t>());
  const int frame_blocks = (nf + 255) / 256;
  if (n_node.scalar_type() == torch::kInt64) {
    frame_meta_kernel<scalar_t, int64_t, PERIODIC>
        <<<frame_blocks, 256, 0, stream>>>(
            n_node.data_ptr<int64_t>(), cell_ptr, nf, rcut, inv_cell_ptr,
            shift_range_ptr, num_half_ptr, cell_bound_ptr, meta_u64);
  } else {
    frame_meta_kernel<scalar_t, int32_t, PERIODIC>
        <<<frame_blocks, 256, 0, stream>>>(
            n_node.data_ptr<int32_t>(), cell_ptr, nf, rcut, inv_cell_ptr,
            shift_range_ptr, num_half_ptr, cell_bound_ptr, meta_u64);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  // Step 3. Per-atom batch_idx, phantom check, and periodic wrap.
  // Always run at least one CTA so thread 0 checks batch_ptr[nf] != n_atoms
  // even when n_atoms == 0 and sum(n_node) > 0.
  const int atom_blocks = std::max(1, (n_atoms + 255) / 256);
  scalar_t* coord_norm_ptr = coord_norm.data_ptr<scalar_t>();
  double* wrap_ptr =
      (PERIODIC && write_wrap) ? wrap_shift.data_ptr<double>() : nullptr;

  auto launch_prep = [&](auto dummy_atype) {
    using AtypeT = decltype(dummy_atype);
    const AtypeT* atype_ptr = atype.data_ptr<AtypeT>();
    if constexpr (PERIODIC) {
      if (write_wrap) {
        prep_atoms_and_wrap_kernel<scalar_t, AtypeT, true, true>
            <<<atom_blocks, 256, 0, stream>>>(
                coord.data_ptr<scalar_t>(), atype_ptr,
                batch_ptr.data_ptr<int32_t>(), cell_ptr, inv_cell_ptr, n_atoms,
                nf, batch_idx.data_ptr<int32_t>(), coord_norm_ptr, wrap_ptr,
                meta_u64);
      } else {
        prep_atoms_and_wrap_kernel<scalar_t, AtypeT, true, false>
            <<<atom_blocks, 256, 0, stream>>>(
                coord.data_ptr<scalar_t>(), atype_ptr,
                batch_ptr.data_ptr<int32_t>(), cell_ptr, inv_cell_ptr, n_atoms,
                nf, batch_idx.data_ptr<int32_t>(), coord_norm_ptr, nullptr,
                meta_u64);
      }
    } else {
      prep_atoms_and_wrap_kernel<scalar_t, AtypeT, false, false>
          <<<atom_blocks, 256, 0, stream>>>(
              coord.data_ptr<scalar_t>(), atype_ptr,
              batch_ptr.data_ptr<int32_t>(), nullptr, nullptr, n_atoms, nf,
              batch_idx.data_ptr<int32_t>(), nullptr, nullptr, meta_u64);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  };

  if (atype.scalar_type() == torch::kInt64) {
    launch_prep(int64_t{0});
  } else {
    launch_prep(int32_t{0});
  }

  if (n_atoms == 0) {
    row_ptr.zero_();
    return;
  }

  // Step 4. Self-gated native neighbor count + exclusive scan -> row_ptr & E.
  auto deg = at::empty({n_atoms}, i32_opts);
  const int search_blocks = (n_atoms + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
  const scalar_t rcut_s = static_cast<scalar_t>(rcut);
  const scalar_t square_fp64 = static_cast<scalar_t>(rcut * rcut);
  ragged_count_neighbors_kernel<scalar_t, PERIODIC>
      <<<search_blocks, SEARCH_BLOCK_THREADS, 0, stream>>>(
          coord_norm_ptr, batch_idx.data_ptr<int32_t>(),
          batch_ptr.data_ptr<int32_t>(), cell_ptr, shift_range_ptr,
          cell_bound_ptr, meta_u64, n_atoms, rcut_s, square_fp64,
          cell_list_threshold, deg.data_ptr<int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  int64_t* meta_e_ptr = meta_dev.data_ptr<int64_t>() + 6;
  if (n_atoms <= SCAN_MAX_TWO_LEVEL) {
    launch_exclusive_scan<int32_t, int64_t, false>(
        deg.data_ptr<int32_t>(), row_ptr.data_ptr<int64_t>(), n_atoms,
        meta_e_ptr, nullptr, i64_opts, stream);
  } else {
    row_ptr.index_put_({0}, 0);
    row_ptr.slice(0, 1, n_atoms + 1).copy_(deg.to(torch::kInt64).cumsum(0));
    meta_dev.index_put_({6}, row_ptr.index({n_atoms}));
  }
}

}  // namespace

// === TORCH_LIBRARY_IMPL entrypoints ===

std::tuple<at::Tensor, at::Tensor> verlet_displacements_cuda(
    const at::Tensor& coord,
    const c10::optional<at::Tensor>& cell,
    const at::Tensor& center,
    const at::Tensor& source,
    const at::Tensor& shift,
    const at::Tensor& ptr,
    double cutoff,
    at::ScalarType dtype) {
  const int64_t capacity = center.numel();
  const auto valid = [&](const at::Tensor& t, at::ScalarType dtype) {
    return t.device() == coord.device() && t.scalar_type() == dtype &&
           t.is_contiguous();
  };
  TORCH_CHECK(
      coord.is_cuda() && valid(coord, at::kDouble) && coord.dim() == 2 &&
          coord.size(1) == 3 &&
          (!cell || (valid(*cell, at::kDouble) && cell->numel() == 9)),
      "Expected contiguous FP64 coordinates and cell on one CUDA device");
  TORCH_CHECK(valid(center, at::kLong) && valid(source, at::kLong) &&
                  valid(shift, at::kLong) && valid(ptr, at::kLong) &&
                  source.numel() == capacity && shift.numel() == 3 * capacity &&
                  ptr.numel() == coord.size(0) + 1,
              "Inconsistent Verlet candidate extents or index types");
  const c10::cuda::CUDAGuard guard(coord.device());
  TORCH_CHECK(dtype == at::kDouble || dtype == at::kFloat,
              "Expected float or double edge vectors");
  auto vectors = at::empty({capacity, 3}, coord.options().dtype(dtype));
  auto keep = at::empty({capacity}, coord.options().dtype(at::kBool));
  if (capacity) {
    constexpr int threads = 256;
    AT_DISPATCH_FLOATING_TYPES(dtype, "verlet_displacements", [&] {
      verlet_displacements_kernel<scalar_t>
          <<<(capacity + threads - 1) / threads, threads, 0,
             at::cuda::getCurrentCUDAStream()>>>(
              coord.data_ptr<double>(),
              cell ? cell->data_ptr<double>() : nullptr,
              center.data_ptr<int64_t>(), source.data_ptr<int64_t>(),
              shift.data_ptr<int64_t>(),
              ptr.data_ptr<int64_t>() + coord.size(0), capacity,
              cutoff * cutoff, vectors.data_ptr<scalar_t>(),
              keep.data_ptr<bool>());
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {vectors, keep};
}

std::tuple<at::Tensor,
           at::Tensor,
           at::Tensor,
           at::Tensor,
           at::Tensor,
           at::Tensor,
           at::Tensor,
           at::Tensor,
           at::Tensor>
prep_and_count_cuda(const at::Tensor& coord,
                    const at::Tensor& atype,
                    const at::Tensor& n_node,
                    const c10::optional<at::Tensor>& cell_opt,
                    double rcut,
                    bool write_wrap,
                    int64_t cell_list_threshold) {
  TORCH_CHECK(coord.is_cuda(), "coord must be a CUDA tensor");
  TORCH_CHECK(coord.dim() == 2 && coord.size(1) == 3,
              "coord must have shape (N, 3)");
  TORCH_CHECK(atype.is_cuda() && atype.device() == coord.device() &&
                  atype.dim() == 1 && atype.size(0) == coord.size(0),
              "atype must have shape (N,) on the same CUDA device as coord");
  TORCH_CHECK(n_node.is_cuda() && n_node.device() == coord.device() &&
                  n_node.dim() == 1,
              "n_node must have shape (nf,) on the same CUDA device as coord");
  TORCH_CHECK(coord.size(0) <= std::numeric_limits<int32_t>::max() &&
                  n_node.size(0) <= std::numeric_limits<int32_t>::max(),
              "n_atoms and nf must fit in int32");
  TORCH_CHECK(coord.scalar_type() == torch::kFloat32 ||
                  coord.scalar_type() == torch::kFloat64,
              "coord must be float32 or float64");
  TORCH_CHECK(atype.scalar_type() == torch::kInt64 ||
                  atype.scalar_type() == torch::kInt32,
              "atype must be int32 or int64");
  TORCH_CHECK(n_node.scalar_type() == torch::kInt64 ||
                  n_node.scalar_type() == torch::kInt32,
              "n_node must be int32 or int64");

  const int64_t n_atoms = coord.size(0);
  const int64_t nf = n_node.size(0);
  const bool periodic = cell_opt.has_value();

  if (periodic) {
    const at::Tensor& cell_ref = cell_opt.value();
    TORCH_CHECK(cell_ref.is_cuda() && cell_ref.device() == coord.device() &&
                    cell_ref.dim() == 3 && cell_ref.size(0) == nf &&
                    cell_ref.size(1) == 3 && cell_ref.size(2) == 3,
                "cell must have shape (nf, 3, 3) on the same CUDA device");
    TORCH_CHECK(cell_ref.scalar_type() == coord.scalar_type(),
                "cell dtype must match coord dtype");
  }

  c10::cuda::CUDAGuard device_guard(coord.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  auto coord_c = coord.contiguous();
  auto atype_c = atype.contiguous();
  auto n_node_c = n_node.contiguous();
  torch::Tensor cell_c =
      periodic ? cell_opt.value().contiguous() : torch::Tensor();

  const auto i32_opts = coord_c.options().dtype(torch::kInt32);
  const auto i64_opts = coord_c.options().dtype(torch::kInt64);
  const auto f64_opts = coord_c.options().dtype(torch::kFloat64);

  auto batch_idx = at::empty({n_atoms}, i32_opts);
  auto batch_ptr = at::empty({nf + 1}, i32_opts);
  auto coord_norm =
      periodic ? at::empty({n_atoms, 3}, coord_c.options()) : coord_c;
  auto row_ptr = at::empty({n_atoms + 1}, i64_opts);
  auto meta_dev = at::zeros({META_LEN}, i64_opts);

  at::Tensor wrap_shift = (periodic && write_wrap)
                              ? at::empty({n_atoms, 3}, f64_opts)
                              : at::empty({0}, f64_opts);
  at::Tensor shift_range =
      periodic ? at::empty({nf, 3}, i32_opts) : at::empty({0}, i32_opts);
  at::Tensor num_half_shifts =
      periodic ? at::empty({nf}, i32_opts) : at::empty({0}, i32_opts);
  at::Tensor cell_bound = periodic ? at::empty({nf, 4}, coord_c.options())
                                   : at::empty({0}, coord_c.options());

  if (coord_c.scalar_type() == torch::kFloat32) {
    if (periodic) {
      launch_prep_and_count_typed<float, true>(
          coord_c, atype_c, n_node_c, cell_c, rcut, write_wrap, batch_idx,
          batch_ptr, coord_norm, wrap_shift, shift_range, num_half_shifts,
          cell_bound, row_ptr, meta_dev, cell_list_threshold, stream);
    } else {
      launch_prep_and_count_typed<float, false>(
          coord_c, atype_c, n_node_c, cell_c, rcut, false, batch_idx, batch_ptr,
          coord_norm, wrap_shift, shift_range, num_half_shifts, cell_bound,
          row_ptr, meta_dev, cell_list_threshold, stream);
    }
  } else {
    if (periodic) {
      launch_prep_and_count_typed<double, true>(
          coord_c, atype_c, n_node_c, cell_c, rcut, write_wrap, batch_idx,
          batch_ptr, coord_norm, wrap_shift, shift_range, num_half_shifts,
          cell_bound, row_ptr, meta_dev, cell_list_threshold, stream);
    } else {
      launch_prep_and_count_typed<double, false>(
          coord_c, atype_c, n_node_c, cell_c, rcut, false, batch_idx, batch_ptr,
          coord_norm, wrap_shift, shift_range, num_half_shifts, cell_bound,
          row_ptr, meta_dev, cell_list_threshold, stream);
    }
  }

  // Single 56-byte D2H synchronization for all batch metadata + native edge
  // count.
  auto meta_host = at::empty(
      {META_LEN}, at::TensorOptions().dtype(at::kLong).device(at::kCPU));
  C10_CUDA_CHECK(cudaMemcpyAsync(
      meta_host.data_ptr<int64_t>(), meta_dev.data_ptr<int64_t>(),
      META_LEN * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
  C10_CUDA_CHECK(cudaStreamSynchronize(stream));

  return std::make_tuple(meta_host, batch_idx, batch_ptr, coord_norm,
                         wrap_shift, shift_range, num_half_shifts, cell_bound,
                         row_ptr);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
fill_native_cuda(const at::Tensor& coord_norm,
                 const at::Tensor& batch_idx,
                 const at::Tensor& batch_ptr,
                 const c10::optional<at::Tensor>& cell_opt,
                 const c10::optional<at::Tensor>& shift_range_opt,
                 const c10::optional<at::Tensor>& cell_bound_opt,
                 const at::Tensor& row_ptr,
                 double rcut,
                 int64_t e_valid,
                 bool write_grad_meta,
                 bool square_in_double) {
  TORCH_CHECK(
      coord_norm.is_cuda() && coord_norm.dim() == 2 && coord_norm.size(1) == 3,
      "coord_norm must be a CUDA tensor with shape (N, 3)");
  TORCH_CHECK(coord_norm.scalar_type() == torch::kFloat32 ||
                  coord_norm.scalar_type() == torch::kFloat64,
              "coord_norm must be float32 or float64");
  const int64_t n_atoms_i64 = coord_norm.size(0);
  TORCH_CHECK(n_atoms_i64 <= std::numeric_limits<int32_t>::max(),
              "n_atoms must fit in int32");
  TORCH_CHECK(e_valid >= 0, "e_valid must be non-negative, got ", e_valid);
  TORCH_CHECK(batch_idx.is_cuda() &&
                  batch_idx.device() == coord_norm.device() &&
                  batch_idx.dim() == 1 && batch_idx.size(0) == n_atoms_i64 &&
                  batch_idx.scalar_type() == torch::kInt32,
              "batch_idx must be int32 (N,) on the same CUDA device");
  TORCH_CHECK(batch_ptr.is_cuda() &&
                  batch_ptr.device() == coord_norm.device() &&
                  batch_ptr.dim() == 1 && batch_ptr.size(0) >= 1 &&
                  batch_ptr.scalar_type() == torch::kInt32,
              "batch_ptr must be int32 (nf + 1,) on the same CUDA device");
  TORCH_CHECK(row_ptr.is_cuda() && row_ptr.device() == coord_norm.device() &&
                  row_ptr.dim() == 1 && row_ptr.size(0) == n_atoms_i64 + 1 &&
                  row_ptr.scalar_type() == torch::kInt64,
              "row_ptr must be int64 (N + 1,) on the same CUDA device");
  const bool periodic = cell_opt.has_value();
  TORCH_CHECK(periodic == shift_range_opt.has_value() &&
                  periodic == cell_bound_opt.has_value(),
              "cell, shift_range, and cell_bound must either all be provided "
              "or all omitted");
  const int64_t nf = batch_ptr.size(0) - 1;
  if (periodic) {
    TORCH_CHECK(
        cell_opt->is_cuda() && cell_opt->device() == coord_norm.device() &&
            cell_opt->dim() == 3 && cell_opt->size(0) == nf &&
            cell_opt->size(1) == 3 && cell_opt->size(2) == 3 &&
            cell_opt->scalar_type() == coord_norm.scalar_type(),
        "cell must match coord_norm device/dtype with shape (nf, 3, 3)");
    TORCH_CHECK(shift_range_opt->is_cuda() &&
                    shift_range_opt->device() == coord_norm.device() &&
                    shift_range_opt->dim() == 2 &&
                    shift_range_opt->size(0) == nf &&
                    shift_range_opt->size(1) == 3 &&
                    shift_range_opt->scalar_type() == torch::kInt32,
                "shift_range must be int32 (nf, 3) on the same CUDA device");
    TORCH_CHECK(
        cell_bound_opt->is_cuda() &&
            cell_bound_opt->device() == coord_norm.device() &&
            cell_bound_opt->dim() == 2 && cell_bound_opt->size(0) == nf &&
            cell_bound_opt->size(1) == 4 &&
            cell_bound_opt->scalar_type() == coord_norm.scalar_type(),
        "cell_bound must match coord_norm device/dtype with shape (nf, 4)");
  }

  c10::cuda::CUDAGuard device_guard(coord_norm.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  auto cn_c = coord_norm.contiguous();
  auto bi_c = batch_idx.contiguous();
  auto bp_c = batch_ptr.contiguous();
  auto rp_c = row_ptr.contiguous();
  torch::Tensor cell_c =
      periodic ? cell_opt.value().contiguous() : torch::Tensor();
  torch::Tensor sr_c =
      periodic ? shift_range_opt.value().contiguous() : torch::Tensor();
  torch::Tensor cb_c =
      periodic ? cell_bound_opt.value().contiguous() : torch::Tensor();

  const int n_atoms = static_cast<int>(n_atoms_i64);
  const int64_t e_total = e_valid + 2;

  const auto i64_opts = cn_c.options().dtype(torch::kInt64);
  const auto i32_opts = cn_c.options().dtype(torch::kInt32);
  const auto bool_opts = cn_c.options().dtype(torch::kBool);

  auto edge_index = at::empty({2, e_total}, i64_opts);
  auto edge_mask = at::empty({e_total}, bool_opts);
  at::Tensor edge_vec = !write_grad_meta
                            ? at::empty({e_total, 3}, cn_c.options())
                            : at::empty({0}, cn_c.options());
  at::Tensor shift_out = (write_grad_meta && periodic)
                             ? at::empty({e_valid, 3}, i32_opts)
                             : at::empty({0}, i32_opts);
  at::Tensor edge_frame_out = (write_grad_meta && periodic)
                                  ? at::empty({e_valid}, i64_opts)
                                  : at::empty({0}, i64_opts);

  int64_t* src_ptr = edge_index.data_ptr<int64_t>();
  int64_t* dst_ptr = src_ptr + e_total;
  bool* mask_ptr = edge_mask.data_ptr<bool>();
  int32_t* shift_ptr =
      (write_grad_meta && periodic) ? shift_out.data_ptr<int32_t>() : nullptr;
  int64_t* frame_ptr = (write_grad_meta && periodic)
                           ? edge_frame_out.data_ptr<int64_t>()
                           : nullptr;

  const int blocks =
      std::max(1, (n_atoms + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);

  auto dispatch_scalar = [&](auto dummy) {
    using scalar_t = decltype(dummy);
    const scalar_t rcut_s = static_cast<scalar_t>(rcut);
    const scalar_t rcut_sq =
        square_in_double ? static_cast<scalar_t>(rcut * rcut) : rcut_s * rcut_s;
    scalar_t* ev_ptr =
        (!write_grad_meta) ? edge_vec.data_ptr<scalar_t>() : nullptr;
    if (periodic) {
      const scalar_t* cell_ptr = cell_c.data_ptr<scalar_t>();
      const int32_t* sr_ptr = sr_c.data_ptr<int32_t>();
      const scalar_t* cb_ptr = cb_c.data_ptr<scalar_t>();
      if (write_grad_meta) {
        ragged_fill_neighbors_kernel<scalar_t, true, true>
            <<<blocks, SEARCH_BLOCK_THREADS, 0, stream>>>(
                cn_c.data_ptr<scalar_t>(), bi_c.data_ptr<int32_t>(),
                bp_c.data_ptr<int32_t>(), cell_ptr, sr_ptr, cb_ptr,
                rp_c.data_ptr<int64_t>(), n_atoms, e_valid, rcut_s, rcut_sq,
                src_ptr, dst_ptr, nullptr, mask_ptr, shift_ptr, frame_ptr);
      } else {
        ragged_fill_neighbors_kernel<scalar_t, true, false>
            <<<blocks, SEARCH_BLOCK_THREADS, 0, stream>>>(
                cn_c.data_ptr<scalar_t>(), bi_c.data_ptr<int32_t>(),
                bp_c.data_ptr<int32_t>(), cell_ptr, sr_ptr, cb_ptr,
                rp_c.data_ptr<int64_t>(), n_atoms, e_valid, rcut_s, rcut_sq,
                src_ptr, dst_ptr, ev_ptr, mask_ptr, nullptr, nullptr);
      }
    } else {
      if (write_grad_meta) {
        ragged_fill_neighbors_kernel<scalar_t, false, true>
            <<<blocks, SEARCH_BLOCK_THREADS, 0, stream>>>(
                cn_c.data_ptr<scalar_t>(), bi_c.data_ptr<int32_t>(),
                bp_c.data_ptr<int32_t>(), nullptr, nullptr, nullptr,
                rp_c.data_ptr<int64_t>(), n_atoms, e_valid, rcut_s, rcut_sq,
                src_ptr, dst_ptr, nullptr, mask_ptr, nullptr, nullptr);
      } else {
        ragged_fill_neighbors_kernel<scalar_t, false, false>
            <<<blocks, SEARCH_BLOCK_THREADS, 0, stream>>>(
                cn_c.data_ptr<scalar_t>(), bi_c.data_ptr<int32_t>(),
                bp_c.data_ptr<int32_t>(), nullptr, nullptr, nullptr,
                rp_c.data_ptr<int64_t>(), n_atoms, e_valid, rcut_s, rcut_sq,
                src_ptr, dst_ptr, ev_ptr, mask_ptr, nullptr, nullptr);
      }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  };

  if (cn_c.scalar_type() == torch::kFloat32) {
    dispatch_scalar(float{0});
  } else {
    dispatch_scalar(double{0});
  }

  return std::make_tuple(edge_index, edge_vec, edge_mask, shift_out,
                         edge_frame_out);
}

std::tuple<at::Tensor, int64_t, int64_t> scan_num_neighbors_cuda(
    const at::Tensor& num_neighbors) {
  TORCH_CHECK(num_neighbors.is_cuda() && num_neighbors.dim() == 1 &&
                  num_neighbors.scalar_type() == torch::kInt32,
              "num_neighbors must be a 1D CUDA int32 tensor");
  c10::cuda::CUDAGuard device_guard(num_neighbors.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  auto nn_c = num_neighbors.contiguous();
  const int64_t n_atoms = nn_c.size(0);
  const auto i64_opts = nn_c.options().dtype(torch::kInt64);
  auto row_ptr = at::empty({n_atoms + 1}, i64_opts);
  auto stats_dev = at::zeros({2}, i64_opts);  // [max_found, e_valid]

  if (n_atoms == 0) {
    row_ptr.zero_();
    return std::make_tuple(row_ptr, int64_t{0}, int64_t{0});
  }
  if (n_atoms <= SCAN_MAX_TWO_LEVEL) {
    int64_t* s_ptr = stats_dev.data_ptr<int64_t>();
    launch_exclusive_scan<int32_t, int64_t, true>(
        nn_c.data_ptr<int32_t>(), row_ptr.data_ptr<int64_t>(), n_atoms,
        s_ptr + 1, s_ptr + 0, i64_opts, stream);
  } else {
    row_ptr.index_put_({0}, 0);
    auto nn64 = nn_c.to(torch::kInt64);
    row_ptr.slice(0, 1, n_atoms + 1).copy_(nn64.cumsum(0));
    stats_dev.index_put_({0}, nn64.max());
    stats_dev.index_put_({1}, row_ptr.index({n_atoms}));
  }

  int64_t stats_host[2] = {0, 0};
  C10_CUDA_CHECK(cudaMemcpyAsync(stats_host, stats_dev.data_ptr<int64_t>(),
                                 2 * sizeof(int64_t), cudaMemcpyDeviceToHost,
                                 stream));
  C10_CUDA_CHECK(cudaStreamSynchronize(stream));
  return std::make_tuple(row_ptr, stats_host[0], stats_host[1]);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
decode_nv_matrix_cuda(const at::Tensor& neighbor_matrix,
                      const at::Tensor& num_neighbors,
                      const c10::optional<at::Tensor>& shifts_opt,
                      const at::Tensor& row_ptr,
                      const at::Tensor& coord_norm,
                      const c10::optional<at::Tensor>& cell_opt,
                      const at::Tensor& batch_idx,
                      int64_t e_valid,
                      bool write_grad_meta) {
  TORCH_CHECK(
      coord_norm.is_cuda() && coord_norm.dim() == 2 && coord_norm.size(1) == 3,
      "coord_norm must be a CUDA tensor with shape (N, 3)");
  TORCH_CHECK(coord_norm.scalar_type() == torch::kFloat32 ||
                  coord_norm.scalar_type() == torch::kFloat64,
              "coord_norm must be float32 or float64");
  const int64_t n_atoms_i64 = coord_norm.size(0);
  TORCH_CHECK(n_atoms_i64 <= std::numeric_limits<int32_t>::max(),
              "n_atoms must fit in int32");
  TORCH_CHECK(e_valid >= 0, "e_valid must be non-negative, got ", e_valid);
  TORCH_CHECK(
      neighbor_matrix.is_cuda() &&
          neighbor_matrix.device() == coord_norm.device() &&
          neighbor_matrix.dim() == 2 &&
          neighbor_matrix.size(0) == n_atoms_i64 &&
          neighbor_matrix.size(1) <= std::numeric_limits<int32_t>::max() &&
          neighbor_matrix.scalar_type() == torch::kInt32,
      "neighbor_matrix must be int32 (N, cap) on the same CUDA device");
  TORCH_CHECK(num_neighbors.is_cuda() &&
                  num_neighbors.device() == coord_norm.device() &&
                  num_neighbors.dim() == 1 &&
                  num_neighbors.size(0) == n_atoms_i64 &&
                  num_neighbors.scalar_type() == torch::kInt32,
              "num_neighbors must be int32 (N,) on the same CUDA device");
  TORCH_CHECK(row_ptr.is_cuda() && row_ptr.device() == coord_norm.device() &&
                  row_ptr.dim() == 1 && row_ptr.size(0) == n_atoms_i64 + 1 &&
                  row_ptr.scalar_type() == torch::kInt64,
              "row_ptr must be int64 (N + 1,) on the same CUDA device");
  TORCH_CHECK(batch_idx.is_cuda() &&
                  batch_idx.device() == coord_norm.device() &&
                  batch_idx.dim() == 1 && batch_idx.size(0) == n_atoms_i64 &&
                  batch_idx.scalar_type() == torch::kInt32,
              "batch_idx must be int32 (N,) on the same CUDA device");
  TORCH_CHECK(cell_opt.has_value() == shifts_opt.has_value(),
              "cell and shifts must either both be provided or both omitted");
  const bool periodic = cell_opt.has_value();
  if (periodic) {
    TORCH_CHECK(
        cell_opt->is_cuda() && cell_opt->device() == coord_norm.device() &&
            cell_opt->dim() == 3 && cell_opt->size(1) == 3 &&
            cell_opt->size(2) == 3 &&
            cell_opt->scalar_type() == coord_norm.scalar_type(),
        "cell must match coord_norm device/dtype with shape (nf, 3, 3)");
    TORCH_CHECK(
        shifts_opt->is_cuda() && shifts_opt->device() == coord_norm.device() &&
            shifts_opt->dim() == 3 && shifts_opt->size(0) == n_atoms_i64 &&
            shifts_opt->size(1) == neighbor_matrix.size(1) &&
            shifts_opt->size(2) == 3 &&
            shifts_opt->scalar_type() == torch::kInt32,
        "shifts must be int32 (N, cap, 3) on the same CUDA device");
  }

  c10::cuda::CUDAGuard device_guard(coord_norm.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  auto nm_c = neighbor_matrix.contiguous();
  auto nn_c = num_neighbors.contiguous();
  auto rp_c = row_ptr.contiguous();
  auto cn_c = coord_norm.contiguous();
  auto bi_c = batch_idx.contiguous();
  torch::Tensor cell_c =
      periodic ? cell_opt.value().contiguous() : torch::Tensor();
  torch::Tensor shifts_c =
      periodic ? shifts_opt.value().contiguous() : torch::Tensor();
  const int32_t* shifts_ptr = periodic ? shifts_c.data_ptr<int32_t>() : nullptr;

  const int n_atoms = static_cast<int>(n_atoms_i64);
  const int cap = static_cast<int>(nm_c.size(1));
  const int64_t e_total = e_valid + 2;

  const auto i64_opts = cn_c.options().dtype(torch::kInt64);
  const auto i32_opts = cn_c.options().dtype(torch::kInt32);
  const auto bool_opts = cn_c.options().dtype(torch::kBool);

  auto edge_index = at::empty({2, e_total}, i64_opts);
  auto edge_mask = at::empty({e_total}, bool_opts);
  at::Tensor edge_vec = !write_grad_meta
                            ? at::empty({e_total, 3}, cn_c.options())
                            : at::empty({0}, cn_c.options());
  at::Tensor shift_out = (write_grad_meta && periodic)
                             ? at::empty({e_valid, 3}, i32_opts)
                             : at::empty({0}, i32_opts);
  at::Tensor edge_frame_out = (write_grad_meta && periodic)
                                  ? at::empty({e_valid}, i64_opts)
                                  : at::empty({0}, i64_opts);

  int64_t* src_ptr = edge_index.data_ptr<int64_t>();
  int64_t* dst_ptr = src_ptr + e_total;
  bool* mask_ptr = edge_mask.data_ptr<bool>();
  int32_t* shift_out_ptr =
      (write_grad_meta && periodic) ? shift_out.data_ptr<int32_t>() : nullptr;
  int64_t* frame_out_ptr = (write_grad_meta && periodic)
                               ? edge_frame_out.data_ptr<int64_t>()
                               : nullptr;

  const int blocks =
      std::max(1, (n_atoms + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);

  auto dispatch_scalar = [&](auto dummy) {
    using scalar_t = decltype(dummy);
    scalar_t* ev_ptr =
        (!write_grad_meta) ? edge_vec.data_ptr<scalar_t>() : nullptr;
    if (periodic) {
      const scalar_t* cell_ptr = cell_c.data_ptr<scalar_t>();
      if (write_grad_meta) {
        decode_nv_matrix_kernel<scalar_t, true, true>
            <<<blocks, SEARCH_BLOCK_THREADS, 0, stream>>>(
                nm_c.data_ptr<int32_t>(), nn_c.data_ptr<int32_t>(), shifts_ptr,
                rp_c.data_ptr<int64_t>(), cn_c.data_ptr<scalar_t>(), cell_ptr,
                bi_c.data_ptr<int32_t>(), n_atoms, cap, e_valid, src_ptr,
                dst_ptr, nullptr, mask_ptr, shift_out_ptr, frame_out_ptr);
      } else {
        decode_nv_matrix_kernel<scalar_t, true, false>
            <<<blocks, SEARCH_BLOCK_THREADS, 0, stream>>>(
                nm_c.data_ptr<int32_t>(), nn_c.data_ptr<int32_t>(), shifts_ptr,
                rp_c.data_ptr<int64_t>(), cn_c.data_ptr<scalar_t>(), cell_ptr,
                bi_c.data_ptr<int32_t>(), n_atoms, cap, e_valid, src_ptr,
                dst_ptr, ev_ptr, mask_ptr, nullptr, nullptr);
      }
    } else {
      if (write_grad_meta) {
        decode_nv_matrix_kernel<scalar_t, false, true>
            <<<blocks, SEARCH_BLOCK_THREADS, 0, stream>>>(
                nm_c.data_ptr<int32_t>(), nn_c.data_ptr<int32_t>(), nullptr,
                rp_c.data_ptr<int64_t>(), cn_c.data_ptr<scalar_t>(), nullptr,
                bi_c.data_ptr<int32_t>(), n_atoms, cap, e_valid, src_ptr,
                dst_ptr, nullptr, mask_ptr, nullptr, nullptr);
      } else {
        decode_nv_matrix_kernel<scalar_t, false, false>
            <<<blocks, SEARCH_BLOCK_THREADS, 0, stream>>>(
                nm_c.data_ptr<int32_t>(), nn_c.data_ptr<int32_t>(), nullptr,
                rp_c.data_ptr<int64_t>(), cn_c.data_ptr<scalar_t>(), nullptr,
                bi_c.data_ptr<int32_t>(), n_atoms, cap, e_valid, src_ptr,
                dst_ptr, ev_ptr, mask_ptr, nullptr, nullptr);
      }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  };

  if (cn_c.scalar_type() == torch::kFloat32) {
    dispatch_scalar(float{0});
  } else {
    dispatch_scalar(double{0});
  }

  return std::make_tuple(edge_index, edge_vec, edge_mask, shift_out,
                         edge_frame_out);
}

}  // namespace ragged_nv_graph
}  // namespace deepmd

TORCH_LIBRARY_IMPL(deepmd, CUDA, m) {
  m.impl("nv_matrix_to_canonical_into",
         &deepmd::ragged_nv_graph::convert_matrix_cuda);
  m.impl("verlet_displacements",
         &deepmd::ragged_nv_graph::verlet_displacements_cuda);
  m.impl("ragged_nv_prep_and_count",
         &deepmd::ragged_nv_graph::prep_and_count_cuda);
  m.impl("ragged_nv_fill_native", &deepmd::ragged_nv_graph::fill_native_cuda);
  m.impl("ragged_nv_scan_num_neighbors",
         &deepmd::ragged_nv_graph::scan_num_neighbors_cuda);
  m.impl("ragged_nv_decode_matrix",
         &deepmd::ragged_nv_graph::decode_nv_matrix_cuda);
}
