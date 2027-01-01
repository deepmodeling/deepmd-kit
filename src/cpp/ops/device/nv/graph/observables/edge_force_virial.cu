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

#include "device/nv/graph/frames/frame.h"
#include "device/nv/graph/indexing/csr.h"
#include "device/nv/registration/operators.h"
#include "edge_force_virial.h"
#include "graph/edge_response.h"
#include "row_reduction.cuh"

namespace {

constexpr int kThreads = 256;
constexpr int kWarpsPerBlock = kThreads / 32;
using deepmd::graph::check_source_inputs;
using deepmd::graph::check_tensor;

#define FORCE_CHECK_LAUNCH(name)                                              \
  do {                                                                        \
    const cudaError_t error = cudaGetLastError();                             \
    TORCH_CHECK(error == cudaSuccess, name, ": ", cudaGetErrorString(error)); \
  } while (0)

// A compact graph has no explicit destination indices. Its contiguous
// destination rows identify self images during the source traversal.
template <typename index_t>
__global__ void compact_force_mask(std::int64_t nodes,
                                   const std::int64_t* __restrict__ destination,
                                   const std::int64_t* __restrict__ source,
                                   const index_t* __restrict__ order,
                                   bool* __restrict__ active) {
  const auto node =
      static_cast<std::int64_t>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / 32;
  if (node < nodes) {
    const auto end = source[node + 1];
    const auto first = destination[node], last = destination[node + 1];
    for (auto p = source[node] + threadIdx.x % 32; p < end; p += 32) {
      const std::int64_t edge = order[p];
      active[edge] = edge < first || edge >= last;
    }
  }
}

template <typename scalar_t,
          typename index_t,
          bool HasSpin,
          typename Accumulator = scalar_t>
__global__ void edge_force_virial_kernel(
    std::int64_t node_count,
    const scalar_t* __restrict__ edge_gradient,
    const scalar_t* __restrict__ edge_vec,
    const bool* __restrict__ edge_mask,
    deepmd::graph::ForceEdges positional,
    const index_t* __restrict__ destination_order,
    const std::int64_t* __restrict__ destination_row_ptr,
    const index_t* __restrict__ source_order,
    const std::int64_t* __restrict__ source_row_ptr,
    const scalar_t* __restrict__ edge_spin_gradient,
    Accumulator* __restrict__ force,
    Accumulator* __restrict__ node_virial,
    scalar_t* __restrict__ magnetic_force) {
  using namespace deepmd::canonical;
  const std::int64_t node =
      static_cast<std::int64_t>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / 32;
  if (node >= node_count) {
    return;
  }
  const EdgeValues<scalar_t, scalar_t> in{edge_gradient, edge_vec, edge_mask,
                                          nullptr, edge_spin_gradient};
  RowSum<Accumulator> destination;
  if (force) {
    const Row row{node, destination_row_ptr[node],
                  destination_row_ptr[node + 1]};
    destination = sum_row<Endpoint::Destination, Accumulator>(
        row, destination_order, in, positional);
  }
  const Row row{node, source_row_ptr[node], source_row_ptr[node + 1]};
  const auto source = sum_row<Endpoint::Source, Accumulator, HasSpin>(
      row, source_order, in, positional);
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
void launch_force_virial(std::int64_t node_count,
                         const torch::Tensor& edge_gradient,
                         const torch::Tensor& edge_vec,
                         const torch::Tensor& edge_index,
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
  auto indices = edge_index;
  if (!indices.defined()) {
    indices = at::empty({edge_gradient.size(0)},
                        edge_gradient.options().dtype(at::kBool));
    compact_force_mask<<<node_blocks, kThreads, 0, stream>>>(
        node_count, destination_row_ptr.const_data_ptr<std::int64_t>(),
        source_row_ptr.const_data_ptr<std::int64_t>(),
        source_order.const_data_ptr<index_t>(), indices.data_ptr<bool>());
    FORCE_CHECK_LAUNCH("canonical_edge_force_virial positional mask");
  }
  const auto positional = deepmd::graph::force_edges(
      indices, destination_row_ptr, destination_order);
  auto assemble = [&](auto spin_tag) {
    edge_force_virial_kernel<scalar_t, index_t, decltype(spin_tag)::value>
        <<<node_blocks, kThreads, 0, stream>>>(
            node_count, edge_gradient.data_ptr<scalar_t>(),
            edge_vec.data_ptr<scalar_t>(),
            edge_mask.defined() ? edge_mask.data_ptr<bool>() : nullptr,
            positional,
            destination_order.defined() && destination_order.numel()
                ? destination_order.data_ptr<index_t>()
                : nullptr,
            destination_row_ptr.data_ptr<std::int64_t>(),
            source_order.data_ptr<index_t>(),
            source_row_ptr.data_ptr<std::int64_t>(),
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
                      std::int64_t node_count,
                      const torch::Tensor& edge_gradient,
                      const torch::Tensor& edge_vec,
                      const torch::Tensor& edge_index,
                      const torch::Tensor& edge_mask,
                      const torch::Tensor& destination_order,
                      const torch::Tensor& destination_row_ptr,
                      const torch::Tensor& source_order,
                      const torch::Tensor& source_row_ptr,
                      const torch::Tensor& n_node_per_frame,
                      const torch::Tensor& edge_spin_gradient,
                      bool want_atom_virial) {
  TORCH_CHECK(edge_gradient.is_cuda(), op, ": expected CUDA tensors");
  const c10::cuda::CUDAGuard guard(edge_gradient.device());
  auto outputs = deepmd::graph::prepare_assembly(
      op, node_count, edge_gradient, edge_vec, edge_index, edge_mask,
      destination_order, destination_row_ptr, source_order, source_row_ptr,
      n_node_per_frame, edge_spin_gradient, want_atom_virial);
  if (node_count == 0 || !n_node_per_frame.numel()) {
    return outputs.result();
  }
  auto frame_row_ptr = counts_to_offsets(n_node_per_frame);
  const auto stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      edge_gradient.scalar_type(), "edge_force_virial", [&] {
        const auto launch = [&](auto index) {
          launch_force_virial<scalar_t, decltype(index)>(
              node_count, edge_gradient, edge_vec, edge_index, edge_mask,
              destination_order, destination_row_ptr, source_order,
              source_row_ptr, edge_spin_gradient, outputs.has_spin,
              outputs.force, outputs.node_virial, outputs.magnetic, stream);
        };
        deepmd::graph::dispatch_edge_index(source_order.scalar_type(), launch);
      });
  reduce_frame_virial(outputs.node_virial, frame_row_ptr, outputs.virial);
  return outputs.result();
}

}  // namespace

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
  return assemble_force_virial("edge_force_virial", node_capacity.expect_int(),
                               edge_gradient, edge_vec, edge_index, edge_mask,
                               destination_order, destination_row_ptr,
                               source_order, source_row_ptr, n_node_per_frame,
                               edge_spin_gradient, want_atom_virial);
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
                            bool want_atom_virial,
                            std::optional<torch::Tensor> source) {
  return assemble_force_virial(
      "canonical_edge_force_virial", node_capacity.expect_int(), edge_gradient,
      edge_vec, deepmd::graph::compact_source(source, edge_gradient), {}, {},
      destination_row_ptr, source_order, source_row_ptr, n_node_per_frame,
      edge_spin_gradient, want_atom_virial);
}

void canonical_source_virial(const torch::Tensor& edge_gradient,
                             const torch::Tensor& edge_vec,
                             const torch::Tensor& source_row_ptr,
                             const torch::Tensor& source_order,
                             torch::Tensor& atom_virial) {
  constexpr auto op = "canonical_source_virial";
  const std::int64_t node_count = atom_virial.size(0);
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
        edge_force_virial_kernel<float, std::int64_t, false, scalar_t>
            <<<node_blocks, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
                node_count, edge_gradient.data_ptr<float>(),
                edge_vec.data_ptr<float>(), nullptr, {}, nullptr, nullptr,
                source_order.data_ptr<std::int64_t>(),
                source_row_ptr.data_ptr<std::int64_t>(), nullptr, nullptr,
                atom_virial.data_ptr<scalar_t>(), nullptr);
      });
  FORCE_CHECK_LAUNCH("canonical_source_virial");
}

void deepmd::register_cuda_graph(torch::Library& cuda) {
  cuda.impl("build_graph_csr", &build_graph_csr);
  cuda.impl("edge_force_virial", &edge_force_virial);
  cuda.impl("canonical_edge_force_virial", &canonical_edge_force_virial);
}
