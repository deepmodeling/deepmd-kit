// SPDX-License-Identifier: LGPL-3.0-or-later

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <algorithm>

#include "dpa4/gpu/nv/dispatch_types.h"
#include "launch_check.h"
#include "segment_sum.h"
#include "sezm_types.cuh"

namespace dpa4 {
namespace {

// One block per segment and feature tile. Each lane accumulates its
// features in stable edge order without atomics.
template <typename scalar_t>
__global__ void segment_sum_kernel(const scalar_t* __restrict__ rows,
                                   const long* __restrict__ order,
                                   const long* __restrict__ row_ptr,
                                   scalar_t* __restrict__ out,
                                   long feat) {
  using acc_t = typename acc_type<scalar_t>::type;
  const long seg = blockIdx.x;
  const long lo = row_ptr[seg];
  const long hi = row_ptr[seg + 1];
  for (long f = blockIdx.y * (long)blockDim.x + threadIdx.x; f < feat;
       f += (long)gridDim.y * blockDim.x) {
    acc_t acc = acc_t(0);
    for (long i = lo; i < hi; ++i) {
      acc += (acc_t)rows[order[i] * feat + f];
    }
    out[seg * feat + f] = (scalar_t)acc;
  }
}

}  // namespace

at::Tensor segment_sum_csr(const at::Tensor& rows_in,
                           const at::Tensor& order,
                           const at::Tensor& row_ptr) {
  TORCH_CHECK(rows_in.is_cuda() && rows_in.dim() >= 2,
              "sezm_segment_sum: rows must be at least 2D on CUDA");
  TORCH_CHECK(
      order.scalar_type() == at::kLong && row_ptr.scalar_type() == at::kLong,
      "sezm_segment_sum: CSR indices must be int64");
  TORCH_CHECK(order.is_cuda() && row_ptr.is_cuda(),
              "sezm_segment_sum: CSR indices must be on CUDA");
  TORCH_CHECK(order.device() == rows_in.device() &&
                  row_ptr.device() == rows_in.device(),
              "sezm_segment_sum: rows and CSR indices must share a device");
  TORCH_CHECK(order.numel() == rows_in.size(0),
              "sezm_segment_sum: order length must match the row count");
  TORCH_CHECK(row_ptr.numel() >= 1,
              "sezm_segment_sum: row_ptr must contain at least one offset");
  const c10::cuda::CUDAGuard guard(rows_in.device());
  const long n_seg = row_ptr.numel() - 1;
  auto sizes = rows_in.sizes().vec();
  sizes[0] = n_seg;
  if (rows_in.numel() == 0 || n_seg == 0) {
    return at::zeros(sizes, rows_in.options());
  }
  const at::Tensor rows = rows_in.contiguous();
  const at::Tensor order_contiguous = order.contiguous();
  const at::Tensor row_ptr_contiguous = row_ptr.contiguous();
  const long feat = rows.numel() / rows.size(0);
  auto out = at::empty(sizes, rows.options());
  auto stream = at::cuda::getCurrentCUDAStream();
  const int threads = 256;
  const int tiles = (int)std::min<long>((feat + threads - 1) / threads, 64);
  dim3 grid((unsigned)n_seg, (unsigned)tiles);
  DPA4_SEZM_DISPATCH_TYPES(rows.scalar_type(), "segment_sum_csr", [&] {
    segment_sum_kernel<scalar_t><<<grid, threads, 0, stream>>>(
        rows.data_ptr<scalar_t>(), order_contiguous.data_ptr<long>(),
        row_ptr_contiguous.data_ptr<long>(), out.data_ptr<scalar_t>(), feat);
  });
  dpa4::check_launch("sezm_segment_sum");
  return out;
}

}  // namespace dpa4
