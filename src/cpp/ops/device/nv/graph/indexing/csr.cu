// SPDX-License-Identifier: LGPL-3.0-or-later
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <algorithm>
#include <cstdint>

#include "csr.h"
#include "device/nv/graph/frames/frame.h"

namespace {
constexpr int kThreads = 256;

// The node extent fixes both histogram sizes. Check the physical prefix
// while counting it, without a device-to-host read of the largest endpoint.
__global__ void count_edges(std::int64_t valid_edge_count,
                            std::int64_t node_count,
                            const std::int64_t* __restrict__ source,
                            const std::int64_t* __restrict__ destination,
                            unsigned long long* __restrict__ counts) {
  for (std::int64_t edge =
           blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
       edge < valid_edge_count;
       edge += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
    const std::int64_t src = source[edge];
    const std::int64_t dst = destination[edge];
    CUDA_KERNEL_ASSERT(src >= 0 && src < node_count);
    CUDA_KERNEL_ASSERT(dst >= 0 && dst < node_count);
    CUDA_KERNEL_ASSERT(!edge || destination[edge - 1] <= dst);
    atomicAdd(counts + src, 1ULL);
    atomicAdd(counts + node_count + dst, 1ULL);
  }
}

__global__ void build_source_order_kernel(
    std::int64_t valid_edge_count,
    std::int64_t edge_count,
    const std::int64_t* __restrict__ source,
    std::int64_t* __restrict__ cursor,
    std::int64_t* __restrict__ source_order) {
  for (std::int64_t edge =
           blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
       edge < edge_count;
       edge += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
    if (edge < valid_edge_count) {
      const std::int64_t position = atomicAdd(
          reinterpret_cast<unsigned long long*>(cursor + source[edge]), 1ULL);
      source_order[position] = edge;
    } else {
      source_order[edge] = edge;
    }
  }
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
build_graph_csr(torch::Tensor edge_index,
                c10::SymInt node_count_symbol,
                c10::SymInt valid_edge_count_symbol) {
  const std::int64_t node_count = node_count_symbol.expect_int();
  const std::int64_t valid_edge_count = valid_edge_count_symbol.expect_int();
  TORCH_CHECK(edge_index.is_cuda() && edge_index.is_contiguous() &&
                  edge_index.scalar_type() == torch::kInt64 &&
                  edge_index.dim() == 2 && edge_index.size(0) == 2,
              "build_graph_csr: edge_index must be contiguous CUDA int64 "
              "with shape (2, E)");
  const std::int64_t edge_count = edge_index.size(1);
  TORCH_CHECK(node_count > 0, "build_graph_csr: node_count must be positive");
  TORCH_CHECK(valid_edge_count >= 0 && valid_edge_count <= edge_count,
              "build_graph_csr: valid_edge_count must lie in [0, E]");

  const c10::cuda::CUDAGuard guard(edge_index.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  const auto* source = edge_index.const_data_ptr<std::int64_t>();
  const int blocks =
      std::min((edge_count + kThreads - 1) / kThreads, std::int64_t{65535});
  auto counts = torch::zeros({2, node_count}, edge_index.options());
  if (valid_edge_count) {
    count_edges<<<blocks, kThreads, 0, stream>>>(
        valid_edge_count, node_count, source, source + edge_count,
        reinterpret_cast<unsigned long long*>(counts.data_ptr<std::int64_t>()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  auto source_row_ptr = counts_to_offsets(counts.select(0, 0));
  auto destination_row_ptr = counts_to_offsets(counts.select(0, 1));
  auto destination_order = torch::arange(edge_count, edge_index.options());
  auto source_order = torch::empty({edge_count}, edge_index.options());
  auto cursor = source_row_ptr.slice(0, 0, node_count).clone();

  if (blocks > 0) {
    build_source_order_kernel<<<blocks, kThreads, 0, stream>>>(
        valid_edge_count, edge_count, source, cursor.data_ptr<std::int64_t>(),
        source_order.data_ptr<std::int64_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {destination_order, destination_row_ptr, source_order, source_row_ptr};
}
