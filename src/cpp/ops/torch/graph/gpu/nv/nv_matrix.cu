// SPDX-License-Identifier: LGPL-3.0-or-later

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <algorithm>

#include "exclusive_scan.h"
#include "graph/nv_matrix.h"

namespace deepmd::nv_matrix {
namespace {

constexpr int WARP_SIZE = 32;
constexpr unsigned FULL_MASK = 0xffffffffu;
constexpr int WARPS_PER_BLOCK = 4;
constexpr int SEARCH_BLOCK_THREADS = WARPS_PER_BLOCK * WARP_SIZE;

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

void convert_cuda(const Tensor& pos,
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
  const auto view = Conversion(pos, batch, matrix, counts, shifts, cell, pbc,
                               types, keep, cutoff, row, source, vectors, total,
                               dst, mask, src_row, order);
  const Matrix in = view.input;
  const Storage out = view.output;
  const auto stream = at::cuda::getCurrentCUDAStream();
  const int blocks = (in.nodes + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
  if (in.nodes) {
    auto degrees = at::empty({in.nodes}, matrix.options());
    matrix_rows<false><<<blocks, SEARCH_BLOCK_THREADS, 0, stream>>>(
        in, out, degrees.data_ptr<int32_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    graph::exclusive_scan(degrees, row, total);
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

}  // namespace
}  // namespace deepmd::nv_matrix

TORCH_LIBRARY_IMPL(deepmd, CUDA, m) {
  m.impl("nv_matrix_to_canonical_into", &deepmd::nv_matrix::convert_cuda);
}
