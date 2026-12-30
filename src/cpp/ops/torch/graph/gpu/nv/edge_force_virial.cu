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
#include "math/gpu/nv/reduction.cuh"

namespace {

constexpr int kThreads = 256;
constexpr int kWarpsPerBlock = kThreads / 32;
constexpr int kMaximumVirialPartials = 1024;

bool edge_index_type(at::ScalarType type) {
  return type == torch::kInt32 || type == torch::kUInt32 ||
         type == torch::kInt64;
}

void check_tensor(const char* op,
                  const char* name,
                  const torch::Tensor& tensor,
                  torch::Device device,
                  at::ScalarType dtype,
                  at::IntArrayRef shape) {
  TORCH_CHECK(tensor.device() == device && tensor.is_contiguous() &&
                  tensor.scalar_type() == dtype && tensor.sizes() == shape,
              op, ": expected contiguous ", name, " of type ", dtype,
              " with shape ", shape, " on ", device, ", got ",
              tensor.scalar_type(), " ", tensor.sizes(), " on ",
              tensor.device());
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

void check_frame_counts(const char* op,
                        const torch::Tensor& counts,
                        torch::Device device) {
  TORCH_CHECK(counts.device() == device && counts.dim() == 1 &&
                  (counts.scalar_type() == torch::kInt32 ||
                   counts.scalar_type() == torch::kInt64),
              op, ": n_node_per_frame must be an int32 or int64 vector on ",
              device);
}

#define FORCE_CHECK_LAUNCH(name)                                              \
  do {                                                                        \
    const cudaError_t error = cudaGetLastError();                             \
    TORCH_CHECK(error == cudaSuccess, name, ": ", cudaGetErrorString(error)); \
  } while (0)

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
  const NodeValues<Accumulator> out{force, node_virial};
  RowSum<Accumulator> destination;
  if (force) {
    const Row row{node, destination_row_ptr[node],
                  destination_row_ptr[node + 1]};
    destination =
        sum_row<Endpoint::Destination>(row, destination_order, {}, in, out);
  }
  const Row row{node, source_row_ptr[node], source_row_ptr[node + 1]};
  const auto source =
      sum_row<Endpoint::Source, false, HasSpin>(row, source_order, {}, in, out);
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

// Partial pass of a segment sum over the node axis. Each frame owns a
// contiguous span of that axis, so a block can reduce a strided slice of one
// (frame, component) pair without any atomic, and the reduction order follows
// the launch geometry alone and is therefore reproducible. Accumulation is
// fp64 whatever the stored type.
template <typename scalar_t, int kComponents>
__global__ void reduce_frame_segment_kernel(
    long node_count,
    long frame_count,
    int partial_count,
    const long* __restrict__ frame_row_ptr,
    const scalar_t* __restrict__ node_values,
    double* __restrict__ partial) {
  __shared__ double values[kThreads];
  const long task_count =
      static_cast<long>(frame_count) * kComponents * partial_count;
  for (long task = blockIdx.x; task < task_count; task += gridDim.x) {
    const int partial_index = task % partial_count;
    const long output = task / partial_count;
    const long frame = output / kComponents;
    const int component = output % kComponents;
    // Frames are bounded by the node axis, so frame counts that sum past it
    // never read beyond the values.
    const long begin = min(frame_row_ptr[frame], node_count);
    const long end = min(frame_row_ptr[frame + 1], node_count);
    double sum = 0.0;
    for (long node = begin + partial_index * static_cast<long>(blockDim.x) +
                     threadIdx.x;
         node < end; node += static_cast<long>(partial_count) * blockDim.x) {
      sum += static_cast<double>(node_values[node * kComponents + component]);
    }
    values[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
      if (threadIdx.x < stride) {
        values[threadIdx.x] += values[threadIdx.x + stride];
      }
      __syncthreads();
    }
    if (threadIdx.x == 0) {
      partial[output * partial_count + partial_index] = values[0];
    }
    __syncthreads();
  }
}

// Final pass of a segment sum: fold the per-block partials of each output.
template <typename scalar_t>
__global__ void finalize_frame_segment_kernel(
    long output_count,
    int partial_count,
    const double* __restrict__ partial,
    scalar_t* __restrict__ out) {
  __shared__ double values[kThreads];
  for (long output = blockIdx.x; output < output_count; output += gridDim.x) {
    double sum = 0.0;
    for (int index = threadIdx.x; index < partial_count; index += blockDim.x) {
      sum += partial[output * partial_count + index];
    }
    values[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
      if (threadIdx.x < stride) {
        values[threadIdx.x] += values[threadIdx.x + stride];
      }
      __syncthreads();
    }
    if (threadIdx.x == 0) {
      out[output] = static_cast<scalar_t>(values[0]);
    }
    __syncthreads();
  }
}

// Slices per frame that the partial pass reduces in parallel. Bounding it
// keeps the partial buffer small for a single large frame, which is the
// molecular dynamics case.
int frame_segment_partials(long node_count, long frame_count) {
  const long average_node_count = (node_count + frame_count - 1) / frame_count;
  return static_cast<int>(
      std::min((average_node_count + kThreads - 1) / kThreads,
               static_cast<long>(kMaximumVirialPartials)));
}

// Sum ``node_values``, laid out as (node, component), over the node segment of
// each frame into a flat (frame * kComponents) buffer of ``output_t``.
template <typename scalar_t, int kComponents, typename output_t = scalar_t>
void launch_frame_segment_sum(long node_count,
                              long frame_count,
                              const torch::Tensor& frame_row_ptr,
                              const scalar_t* node_values,
                              torch::Tensor& partial,
                              output_t* out,
                              cudaStream_t stream) {
  const int partial_count = static_cast<int>(partial.size(1));
  const long output_count = frame_count * kComponents;

  const int partial_blocks = std::min(output_count * partial_count, 65535L);
  reduce_frame_segment_kernel<scalar_t, kComponents>
      <<<partial_blocks, kThreads, 0, stream>>>(
          node_count, frame_count, partial_count,
          frame_row_ptr.data_ptr<long>(), node_values,
          partial.data_ptr<double>());
  FORCE_CHECK_LAUNCH("frame segment sum partial reduction");

  const int final_blocks = std::min(output_count, 65535L);
  finalize_frame_segment_kernel<output_t>
      <<<final_blocks, kThreads, 0, stream>>>(output_count, partial_count,
                                              partial.data_ptr<double>(), out);
  FORCE_CHECK_LAUNCH("frame segment sum final reduction");
}

template <typename scalar_t, typename index_t>
void launch_force_virial(long node_count,
                         long frame_count,
                         const torch::Tensor& edge_gradient,
                         const torch::Tensor& edge_vec,
                         const torch::Tensor& edge_mask,
                         const torch::Tensor& destination_order,
                         const torch::Tensor& destination_row_ptr,
                         const torch::Tensor& source_order,
                         const torch::Tensor& source_row_ptr,
                         const torch::Tensor& frame_row_ptr,
                         const torch::Tensor& edge_spin_gradient,
                         bool has_spin,
                         torch::Tensor& force,
                         torch::Tensor& node_virial,
                         torch::Tensor& magnetic_force,
                         torch::Tensor& virial_partial,
                         torch::Tensor& virial,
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

  launch_frame_segment_sum<scalar_t, 9>(
      node_count, frame_count, frame_row_ptr, node_virial.data_ptr<scalar_t>(),
      virial_partial, virial.data_ptr<scalar_t>(), stream);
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
  check_frame_counts(op, n_node_per_frame, device);
  const bool has_spin = edge_spin_gradient.dim() == 2;
  if (has_spin) {
    check_tensor(op, "edge_spin_gradient", edge_spin_gradient, device,
                 edge_gradient.scalar_type(), edge_gradient.sizes());
  } else {
    TORCH_CHECK(
        edge_spin_gradient.device() == device &&
            edge_spin_gradient.dim() == 1 && edge_spin_gradient.numel() == 0,
        op, ": absent edge_spin_gradient must have shape (0,) on ", device);
  }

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
    return {force, atom_virial, virial, magnetic_force};
  }

  auto frame_row_ptr = frame_row_pointer(n_node_per_frame);
  const int partial_count = frame_segment_partials(node_count, frame_count);
  auto virial_partial = torch::empty({frame_count * 9, partial_count},
                                     options.dtype(torch::kFloat64));
  const auto stream = at::cuda::getCurrentCUDAStream();

  AT_DISPATCH_FLOATING_TYPES(
      edge_gradient.scalar_type(), "edge_force_virial", [&] {
        if (source_order.scalar_type() == torch::kInt32) {
          launch_force_virial<scalar_t, int>(
              node_count, frame_count, edge_gradient, edge_vec, edge_mask,
              destination_order, destination_row_ptr, source_order,
              source_row_ptr, frame_row_ptr, edge_spin_gradient, has_spin,
              force, node_virial, magnetic_force, virial_partial, virial,
              stream);
        } else if (source_order.scalar_type() == torch::kUInt32) {
          launch_force_virial<scalar_t, std::uint32_t>(
              node_count, frame_count, edge_gradient, edge_vec, edge_mask,
              destination_order, destination_row_ptr, source_order,
              source_row_ptr, frame_row_ptr, edge_spin_gradient, has_spin,
              force, node_virial, magnetic_force, virial_partial, virial,
              stream);
        } else {
          launch_force_virial<scalar_t, long>(
              node_count, frame_count, edge_gradient, edge_vec, edge_mask,
              destination_order, destination_row_ptr, source_order,
              source_row_ptr, frame_row_ptr, edge_spin_gradient, has_spin,
              force, node_virial, magnetic_force, virial_partial, virial,
              stream);
        }
      });
  return {force, atom_virial, virial, magnetic_force};
}

__global__ void count_owned_atoms(const long* types,
                                  const long* offsets,
                                  const long* local,
                                  const long* global,
                                  long capacity,
                                  long* counts) {
  const auto frame = blockIdx.x;
  const long supplied = global ? global[frame] : 0;
  if (supplied > 0) {
    if (!threadIdx.x) {
      counts[frame] = supplied;
    }
    return;
  }
  const long first = offsets ? offsets[frame] : 0;
  const long owned = local[frame];
  CUDA_KERNEL_ASSERT(first >= 0 && owned >= 0 && owned <= capacity - first);
  long count = 0;
  for (long i = threadIdx.x; i < owned; i += blockDim.x) {
    count += types[first + i] >= 0;
  }
  count = deepmd::block_sum(count);
  if (!threadIdx.x) {
    counts[frame] = count;
  }
}

__global__ void single_frame_offsets(const long* count, long* offsets) {
  offsets[0] = 0;
  offsets[1] = count[0];
}

}  // namespace

torch::Tensor frame_row_pointer(const torch::Tensor& n_node_per_frame,
                                std::optional<int64_t> node_capacity) {
  const auto frames = n_node_per_frame.numel();
  auto offsets = torch::empty({frames + 1},
                              n_node_per_frame.options().dtype(torch::kInt64));
  if (n_node_per_frame.is_cuda() && frames == 1 &&
      n_node_per_frame.scalar_type() == torch::kInt64) {
    const c10::cuda::CUDAGuard guard(n_node_per_frame.device());
    single_frame_offsets<<<1, 1, 0, at::cuda::getCurrentCUDAStream()>>>(
        n_node_per_frame.data_ptr<long>(), offsets.data_ptr<long>());
    FORCE_CHECK_LAUNCH("single frame offsets");
  } else {
    offsets.narrow(0, 0, 1).zero_();
    auto ends = offsets.slice(0, 1);
    at::cumsum_out(ends, n_node_per_frame, 0, at::kLong);
  }
  if (node_capacity) {
    offsets.clamp_(0, *node_capacity);
  }
  return offsets;
}

torch::Tensor frame_atom_counts(const torch::Tensor& types,
                                const torch::Tensor& offsets,
                                const torch::Tensor& local,
                                const torch::Tensor& global) {
  const auto frames = local.numel();
  if (global.defined()) {
    check_tensor("frame_atom_counts", "n_global", global, local.device(),
                 torch::kInt64, local.sizes());
  }
  auto counts = torch::empty_like(local);
  if (frames) {
    count_owned_atoms<<<frames, kThreads, 0,
                        at::cuda::getCurrentCUDAStream()>>>(
        types.data_ptr<long>(),
        offsets.defined() ? offsets.data_ptr<long>() : nullptr,
        local.data_ptr<long>(),
        global.defined() ? global.data_ptr<long>() : nullptr, types.numel(),
        counts.data_ptr<long>());
    FORCE_CHECK_LAUNCH("frame atom counts");
  }
  return counts;
}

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
  const auto valid_source =
      edge_index.select(0, 0).slice(0, 0, valid_edge_count);
  const auto valid_destination =
      edge_index.select(0, 1).slice(0, 0, valid_edge_count);
  const auto source_counts = torch::bincount(valid_source, {}, node_count);
  const auto destination_counts =
      torch::bincount(valid_destination, {}, node_count);
  TORCH_CHECK(source_counts.numel() == node_count &&
                  destination_counts.numel() == node_count,
              "build_graph_csr: edge endpoints must be in [0, node_count)");
  const auto zero = torch::zeros({1}, source_counts.options());
  auto source_row_ptr = torch::cat({zero, torch::cumsum(source_counts, 0)})
                            .to(torch::kInt64)
                            .contiguous();
  auto destination_row_ptr =
      torch::cat({zero, torch::cumsum(destination_counts, 0)})
          .to(torch::kInt64)
          .contiguous();
  auto destination_order = torch::arange(edge_count, edge_index.options());
  auto source_order = torch::empty({edge_count}, edge_index.options());
  auto cursor = source_row_ptr.slice(0, 0, node_count).clone();

  const int blocks =
      std::min(static_cast<int>((edge_count + kThreads - 1) / kThreads), 65535);
  if (blocks > 0) {
    const auto stream = at::cuda::getCurrentCUDAStream();
    build_source_order_kernel<<<blocks, kThreads, 0, stream>>>(
        valid_edge_count, edge_count, edge_index.select(0, 0).data_ptr<long>(),
        cursor.data_ptr<long>(), source_order.data_ptr<long>());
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

// The frame boundaries exclude padding past the final offset. Checking
// their contents would synchronize the device, so the caller owns that
// invariant. The scalar and optional virial reductions share the partial
// buffer on one stream and accumulate in FP64.
std::pair<torch::Tensor, torch::Tensor> frame_energy_virial(
    const torch::Tensor& energy,
    const torch::Tensor& virial,
    const torch::Tensor& offsets) {
  constexpr auto op = "frame_energy_virial";
  TORCH_CHECK(energy.is_cuda() && energy.dim() > 0 && offsets.numel() > 0, op,
              ": expected CUDA node energies and at least one offset");
  const auto device = energy.device();
  const long nodes = energy.size(0), frames = offsets.numel() - 1;
  const auto check_values = [&](const char* name, const torch::Tensor& values,
                                long width) {
    const auto dtype = values.scalar_type();
    TORCH_CHECK(dtype == torch::kFloat32 || dtype == torch::kFloat64, op, ": ",
                name, " must be fp32 or fp64, got ", dtype);
    check_tensor(op, name, values, device, dtype, {nodes, width});
  };
  check_values("energy", energy, 1);
  check_tensor(op, "offsets", offsets, device, torch::kInt64, {frames + 1});
  const bool stress = virial.defined();
  if (stress) {
    check_values("virial", virial, 9);
  }
  const c10::cuda::CUDAGuard guard(device);
  const auto fp64 = energy.options().dtype(torch::kFloat64);
  auto e = torch::empty({frames, 1}, energy.options());
  auto v = stress ? torch::empty({frames, 9}, fp64) : torch::Tensor();
  if (!nodes || !frames) {
    return {e.zero_(), stress ? v.zero_() : v};
  }
  const auto stream = at::cuda::getCurrentCUDAStream();
  auto partial = torch::empty(
      {frames * (stress ? 9 : 1), frame_segment_partials(nodes, frames)}, fp64);
  AT_DISPATCH_FLOATING_TYPES(energy.scalar_type(), "frame_energy", [&] {
    launch_frame_segment_sum<scalar_t, 1>(nodes, frames, offsets,
                                          energy.data_ptr<scalar_t>(), partial,
                                          e.data_ptr<scalar_t>(), stream);
  });
  if (stress) {
    AT_DISPATCH_FLOATING_TYPES(virial.scalar_type(), "frame_virial", [&] {
      launch_frame_segment_sum<scalar_t, 9, double>(
          nodes, frames, offsets, virial.data_ptr<scalar_t>(), partial,
          v.data_ptr<double>(), stream);
    });
  }
  return {e, v};
}

// A segment reduction avoids a node-length frame index and a contended
// atomic add per node in the single-frame molecular dynamics case.
torch::Tensor frame_scalar_sum(torch::Tensor node_scalar,
                               torch::Tensor n_node_per_frame) {
  check_frame_counts("frame_scalar_sum", n_node_per_frame,
                     node_scalar.device());
  return frame_energy_virial(node_scalar, {},
                             frame_row_pointer(n_node_per_frame))
      .first;
}

TORCH_LIBRARY_FRAGMENT(deepmd, library) {
  library.impl("build_graph_csr", torch::kCUDA, &build_graph_csr);
  library.impl("edge_force_virial", torch::kCUDA, &edge_force_virial);
  library.impl("canonical_edge_force_virial", torch::kCUDA,
               &canonical_edge_force_virial);
  library.impl("frame_scalar_sum", torch::kCUDA, &frame_scalar_sum);
}
