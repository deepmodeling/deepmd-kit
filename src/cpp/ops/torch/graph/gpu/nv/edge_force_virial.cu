// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Force and virial assembly for an edge graph with two CSR views.
//
// Both CSR views store permutations into the original edge payload. One warp
// owns one node and reduces both incidence lists:
//
//   force[node]       = sum(dst=node) g_e - sum(src=node) g_e
//   atom_virial[node] = sum(src=node) -g_e (x) edge_vec
//
// Every node therefore writes its force and atom virial exactly once; the hot
// path contains no global floating-point atomics. Per-frame virials are reduced
// from the per-node values through two FP64 stages and cast to the model
// precision only at the output boundary. A caller that assembles the force
// elsewhere reduces the source list alone for the atom virial.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <torch/library.h>
#include <torch/types.h>

#include <algorithm>
#include <cstdint>
#include <tuple>
#include <type_traits>

#include "canonical_reduction.cuh"
#include "edge_force_virial.h"
#include "frame.h"
#include "graph/tensor.h"

namespace {

constexpr int kThreads = 256;
constexpr int kWarpsPerBlock = kThreads / 32;
using deepmd::graph::check_tensor;

bool edge_index_type(at::ScalarType type) {
  return type == torch::kInt32 || type == torch::kUInt32 ||
         type == torch::kInt64;
}

// The producer owns the CSR contents. Checking only the tensor metadata
// keeps the reduction independent of host reads of the device buffers.
void check_source_inputs(const char* op,
                         long node_count,
                         const torch::Tensor& edge_gradient,
                         const torch::Tensor& edge_vec,
                         const torch::Tensor& source_order,
                         const torch::Tensor& source_row_ptr) {
  const auto device = edge_gradient.device();
  const auto dtype = edge_gradient.scalar_type();
  TORCH_CHECK(device.is_cuda() && edge_gradient.is_contiguous() &&
                  (dtype == torch::kFloat32 || dtype == torch::kFloat64) &&
                  edge_gradient.dim() == 2 && edge_gradient.size(1) == 3,
              op,
              ": edge_gradient must be contiguous CUDA fp32 or fp64 "
              "with shape (E, 3)");
  check_tensor(op, "edge_vec", edge_vec, device, dtype, edge_gradient.sizes());
  TORCH_CHECK(edge_index_type(source_order.scalar_type()), op,
              ": source_order must be int32, uint32, or int64");
  check_tensor(op, "source_order", source_order, device,
               source_order.scalar_type(), {edge_gradient.size(0)});
  TORCH_CHECK(node_count >= 0 && source_row_ptr.numel() - 1 == node_count, op,
              ": expected N + 1 source row pointers for N = ", node_count,
              ", got ", source_row_ptr.numel());
  check_tensor(op, "source_row_ptr", source_row_ptr, device, torch::kInt64,
               {node_count + 1});
}

#define FORCE_CHECK_LAUNCH(name)                                              \
  do {                                                                        \
    const cudaError_t error = cudaGetLastError();                             \
    TORCH_CHECK(error == cudaSuccess, name, ": ", cudaGetErrorString(error)); \
  } while (0)

// The node extent fixes both histogram sizes. Check the physical prefix
// while counting it, without a device-to-host read of the largest endpoint.
__global__ void count_edges(long valid_edge_count,
                            long node_count,
                            const long* __restrict__ source,
                            const long* __restrict__ destination,
                            unsigned long long* __restrict__ counts) {
  for (long edge = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
       edge < valid_edge_count;
       edge += static_cast<long>(blockDim.x) * gridDim.x) {
    const long src = source[edge];
    const long dst = destination[edge];
    CUDA_KERNEL_ASSERT(src >= 0 && src < node_count);
    CUDA_KERNEL_ASSERT(dst >= 0 && dst < node_count);
    CUDA_KERNEL_ASSERT(!edge || destination[edge - 1] <= dst);
    atomicAdd(counts + src, 1ULL);
    atomicAdd(counts + node_count + dst, 1ULL);
  }
}

__global__ void build_source_order_kernel(long valid_edge_count,
                                          long edge_count,
                                          const long* __restrict__ source,
                                          long* __restrict__ cursor,
                                          long* __restrict__ source_order) {
  for (long edge = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
       edge < edge_count; edge += static_cast<long>(blockDim.x) * gridDim.x) {
    if (edge < valid_edge_count) {
      const long position = atomicAdd(
          reinterpret_cast<unsigned long long*>(cursor + source[edge]), 1ULL);
      source_order[position] = edge;
    } else {
      source_order[edge] = edge;
    }
  }
}

template <typename scalar_t,
          typename index_t,
          bool HasSpin,
          typename Accumulator = scalar_t>
__global__ void edge_force_virial_kernel(
    long node_count,
    const scalar_t* __restrict__ edge_gradient,
    const scalar_t* __restrict__ edge_vec,
    const bool* __restrict__ edge_mask,
    const index_t* __restrict__ destination_order,
    const long* __restrict__ destination_row_ptr,
    const index_t* __restrict__ source_order,
    const long* __restrict__ source_row_ptr,
    const scalar_t* __restrict__ edge_spin_gradient,
    Accumulator* __restrict__ force,
    Accumulator* __restrict__ node_virial,
    scalar_t* __restrict__ magnetic_force) {
  using namespace deepmd::canonical;
  const long node =
      static_cast<long>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / 32;
  if (node >= node_count) {
    return;
  }
  const EdgeValues<scalar_t, scalar_t> in{edge_gradient, edge_vec, edge_mask,
                                          nullptr, edge_spin_gradient};
  RowSum<Accumulator> destination;
  if (force) {
    const Row row{node, destination_row_ptr[node],
                  destination_row_ptr[node + 1]};
    destination =
        sum_row<Endpoint::Destination, Accumulator>(row, destination_order, in);
  }
  const Row row{node, source_row_ptr[node], source_row_ptr[node + 1]};
  const auto source =
      sum_row<Endpoint::Source, Accumulator, HasSpin>(row, source_order, in);
  if (threadIdx.x % 32 == 0) {
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      if (force) {
        force[3 * node + j] = destination.force[j] - source.force[j];
      }
      if constexpr (HasSpin) {
        magnetic_force[3 * node + j] = source.spin[j];
      }
    }
#pragma unroll
    for (int j = 0; j < 9; ++j) {
      node_virial[9 * node + j] = source.virial[j];
    }
  }
}

template <typename scalar_t, typename index_t>
void launch_force_virial(long node_count,
                         const torch::Tensor& edge_gradient,
                         const torch::Tensor& edge_vec,
                         const torch::Tensor& edge_mask,
                         const torch::Tensor& destination_order,
                         const torch::Tensor& destination_row_ptr,
                         const torch::Tensor& source_order,
                         const torch::Tensor& source_row_ptr,
                         const torch::Tensor& edge_spin_gradient,
                         bool has_spin,
                         torch::Tensor& force,
                         torch::Tensor& node_virial,
                         torch::Tensor& magnetic_force,
                         cudaStream_t stream) {
  const int node_blocks =
      static_cast<int>((node_count + kWarpsPerBlock - 1) / kWarpsPerBlock);
  auto assemble = [&](auto spin_tag) {
    edge_force_virial_kernel<scalar_t, index_t, decltype(spin_tag)::value>
        <<<node_blocks, kThreads, 0, stream>>>(
            node_count, edge_gradient.data_ptr<scalar_t>(),
            edge_vec.data_ptr<scalar_t>(),
            edge_mask.defined() ? edge_mask.data_ptr<bool>() : nullptr,
            destination_order.defined() ? destination_order.data_ptr<index_t>()
                                        : nullptr,
            destination_row_ptr.data_ptr<long>(),
            source_order.data_ptr<index_t>(), source_row_ptr.data_ptr<long>(),
            has_spin ? edge_spin_gradient.data_ptr<scalar_t>() : nullptr,
            force.data_ptr<scalar_t>(), node_virial.data_ptr<scalar_t>(),
            has_spin ? magnetic_force.data_ptr<scalar_t>() : nullptr);
  };
  if (has_spin) {
    assemble(std::true_type{});
  } else {
    assemble(std::false_type{});
  }
  FORCE_CHECK_LAUNCH("edge_force_virial node reduction");
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
assemble_force_virial(const char* op,
                      long node_count,
                      const torch::Tensor& edge_gradient,
                      const torch::Tensor& edge_vec,
                      const torch::Tensor& edge_mask,
                      const torch::Tensor& destination_order,
                      const torch::Tensor& destination_row_ptr,
                      const torch::Tensor& source_order,
                      const torch::Tensor& source_row_ptr,
                      const torch::Tensor& n_node_per_frame,
                      const torch::Tensor& edge_spin_gradient,
                      bool want_atom_virial) {
  check_source_inputs(op, node_count, edge_gradient, edge_vec, source_order,
                      source_row_ptr);
  const auto device = edge_gradient.device();
  check_tensor(op, "destination_row_ptr", destination_row_ptr, device,
               torch::kInt64, {node_count + 1});
  deepmd::graph::check_frame_counts(op, n_node_per_frame, device);
  const bool has_spin =
      deepmd::graph::check_spin_gradient(op, edge_gradient, edge_spin_gradient);

  const c10::cuda::CUDAGuard guard(device);
  const long frame_count = n_node_per_frame.size(0);
  auto options = edge_gradient.options();
  auto force = torch::empty({node_count, 3}, options);
  auto atom_virial =
      torch::empty({want_atom_virial ? node_count : 0, 3, 3}, options);
  auto node_virial = want_atom_virial
                         ? atom_virial
                         : torch::empty({node_count, 3, 3}, options);
  auto virial = torch::zeros({frame_count, 3, 3}, options);
  auto magnetic_force = has_spin ? torch::empty({node_count, 3}, options)
                                 : torch::empty({0}, options);
  if (node_count == 0 || frame_count == 0) {
    if (node_count) {
      force.zero_();
      atom_virial.zero_();
      magnetic_force.zero_();
    }
    return {force, atom_virial, virial, magnetic_force};
  }

  auto frame_row_ptr = counts_to_offsets(n_node_per_frame);
  const auto stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      edge_gradient.scalar_type(), "edge_force_virial", [&] {
        const auto launch = [&](auto index) {
          launch_force_virial<scalar_t, decltype(index)>(
              node_count, edge_gradient, edge_vec, edge_mask, destination_order,
              destination_row_ptr, source_order, source_row_ptr,
              edge_spin_gradient, has_spin, force, node_virial, magnetic_force,
              stream);
        };
        deepmd::graph::dispatch_edge_index(source_order.scalar_type(), launch);
      });
  reduce_frame_virial(node_virial, frame_row_ptr, virial);
  return {force, atom_virial, virial, magnetic_force};
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
build_graph_csr(torch::Tensor edge_index,
                c10::SymInt node_count_symbol,
                c10::SymInt valid_edge_count_symbol) {
  const long node_count = node_count_symbol.expect_int();
  const long valid_edge_count = valid_edge_count_symbol.expect_int();
  TORCH_CHECK(edge_index.is_cuda() && edge_index.is_contiguous() &&
                  edge_index.scalar_type() == torch::kInt64 &&
                  edge_index.dim() == 2 && edge_index.size(0) == 2,
              "build_graph_csr: edge_index must be contiguous CUDA int64 "
              "with shape (2, E)");
  const long edge_count = edge_index.size(1);
  TORCH_CHECK(node_count > 0, "build_graph_csr: node_count must be positive");
  TORCH_CHECK(valid_edge_count >= 0 && valid_edge_count <= edge_count,
              "build_graph_csr: valid_edge_count must lie in [0, E]");

  const c10::cuda::CUDAGuard guard(edge_index.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  const auto* source = edge_index.const_data_ptr<long>();
  const int blocks = std::min((edge_count + kThreads - 1) / kThreads, 65535L);
  auto counts = torch::zeros({2, node_count}, edge_index.options());
  if (valid_edge_count) {
    count_edges<<<blocks, kThreads, 0, stream>>>(
        valid_edge_count, node_count, source, source + edge_count,
        reinterpret_cast<unsigned long long*>(counts.data_ptr<long>()));
    FORCE_CHECK_LAUNCH("build_graph_csr endpoint counts");
  }
  auto source_row_ptr = counts_to_offsets(counts.select(0, 0));
  auto destination_row_ptr = counts_to_offsets(counts.select(0, 1));
  auto destination_order = torch::arange(edge_count, edge_index.options());
  auto source_order = torch::empty({edge_count}, edge_index.options());
  auto cursor = source_row_ptr.slice(0, 0, node_count).clone();

  if (blocks > 0) {
    build_source_order_kernel<<<blocks, kThreads, 0, stream>>>(
        valid_edge_count, edge_count, source, cursor.data_ptr<long>(),
        source_order.data_ptr<long>());
    FORCE_CHECK_LAUNCH("build_graph_csr source order");
  }
  return {destination_order, destination_row_ptr, source_order, source_row_ptr};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
edge_force_virial(torch::Tensor edge_gradient,
                  torch::Tensor edge_vec,
                  torch::Tensor edge_index,
                  torch::Tensor edge_mask,
                  torch::Tensor destination_order,
                  torch::Tensor destination_row_ptr,
                  torch::Tensor source_order,
                  torch::Tensor source_row_ptr,
                  torch::Tensor n_node_per_frame,
                  torch::Tensor edge_spin_gradient,
                  c10::SymInt node_capacity,
                  bool want_atom_virial) {
  constexpr auto op = "edge_force_virial";
  const auto device = edge_gradient.device();
  const long edges = edge_gradient.size(0);
  // Only the metadata of edge_index is checked. The CSR rows determine
  // the endpoints used in the reduction.
  TORCH_CHECK(edge_index_type(edge_index.scalar_type()), op,
              ": edge_index must be int32, uint32, or int64");
  check_tensor(op, "edge_index", edge_index, device, edge_index.scalar_type(),
               {2, edges});
  check_tensor(op, "edge_mask", edge_mask, device, torch::kBool, {edges});
  if (destination_order.dim() == 1 && destination_order.numel() == 0) {
    // An empty permutation denotes destination-major storage, including
    // empty views backed by a nonempty allocation.
    destination_order = torch::Tensor{};
  } else {
    check_tensor(op, "destination_order", destination_order, device,
                 source_order.scalar_type(), {edges});
  }
  return assemble_force_virial(
      op, node_capacity.expect_int(), edge_gradient, edge_vec, edge_mask,
      destination_order, destination_row_ptr, source_order, source_row_ptr,
      n_node_per_frame, edge_spin_gradient, want_atom_virial);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
canonical_edge_force_virial(torch::Tensor edge_gradient,
                            torch::Tensor edge_vec,
                            torch::Tensor destination_row_ptr,
                            torch::Tensor source_row_ptr,
                            torch::Tensor source_order,
                            torch::Tensor n_node_per_frame,
                            torch::Tensor edge_spin_gradient,
                            c10::SymInt node_capacity,
                            bool want_atom_virial) {
  return assemble_force_virial(
      "canonical_edge_force_virial", node_capacity.expect_int(), edge_gradient,
      edge_vec, {}, {}, destination_row_ptr, source_order, source_row_ptr,
      n_node_per_frame, edge_spin_gradient, want_atom_virial);
}

void canonical_source_virial(const torch::Tensor& edge_gradient,
                             const torch::Tensor& edge_vec,
                             const torch::Tensor& source_row_ptr,
                             const torch::Tensor& source_order,
                             torch::Tensor& atom_virial) {
  constexpr auto op = "canonical_source_virial";
  const long node_count = atom_virial.size(0);
  check_source_inputs(op, node_count, edge_gradient, edge_vec, source_order,
                      source_row_ptr);
  TORCH_CHECK(edge_gradient.scalar_type() == torch::kFloat32 &&
                  source_order.scalar_type() == torch::kInt64,
              op, ": expected fp32 edges and int64 positions");
  const auto device = edge_gradient.device();
  TORCH_CHECK(atom_virial.scalar_type() == torch::kFloat32 ||
                  atom_virial.scalar_type() == torch::kFloat64,
              op, ": atom_virial must be fp32 or fp64");
  check_tensor(op, "atom_virial", atom_virial, device,
               atom_virial.scalar_type(), {node_count, 3, 3});
  const c10::cuda::CUDAGuard guard(device);
  if (!node_count) {
    return;
  }
  const int node_blocks =
      static_cast<int>((node_count + kWarpsPerBlock - 1) / kWarpsPerBlock);
  AT_DISPATCH_FLOATING_TYPES(
      atom_virial.scalar_type(), "canonical_source_virial", [&] {
        edge_force_virial_kernel<float, long, false, scalar_t>
            <<<node_blocks, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
                node_count, edge_gradient.data_ptr<float>(),
                edge_vec.data_ptr<float>(), nullptr, nullptr, nullptr,
                source_order.data_ptr<long>(), source_row_ptr.data_ptr<long>(),
                nullptr, nullptr, atom_virial.data_ptr<scalar_t>(), nullptr);
      });
  FORCE_CHECK_LAUNCH("canonical_source_virial");
}

TORCH_LIBRARY_FRAGMENT(deepmd, library) {
  library.impl("build_graph_csr", torch::kCUDA, &build_graph_csr);
  library.impl("edge_force_virial", torch::kCUDA, &edge_force_virial);
  library.impl("canonical_edge_force_virial", torch::kCUDA,
               &canonical_edge_force_virial);
}
