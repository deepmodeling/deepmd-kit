// SPDX-License-Identifier: LGPL-3.0-or-later

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <algorithm>
#include <cstdint>

#include "device/nv/math/scalar/reduction.cuh"
#include "device/nv/registration/operators.h"
#include "frame.h"
#include "graph/edge_response.h"

namespace {

using deepmd::graph::check_tensor;

constexpr int kThreads = 256;
constexpr int kMaximumPartials = 1024;

// The caller synchronizes after reading values[0] before starting another task.
__device__ __forceinline__ void reduce_block(double* values, double sum) {
  values[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      values[threadIdx.x] += values[threadIdx.x + stride];
    }
    __syncthreads();
  }
}

// Partial pass of a segment sum over the node axis. Each frame owns a
// contiguous span of that axis, so a block can reduce a strided slice of one
// (frame, component) pair without any atomic, and the reduction order follows
// the launch geometry alone and is therefore reproducible. Accumulation is
// fp64 whatever the stored type.
template <typename scalar_t, int kComponents, typename output_t>
__global__ void reduce_frame_segment_kernel(
    std::int64_t node_count,
    std::int64_t frame_count,
    int partial_count,
    const std::int64_t* __restrict__ frame_row_ptr,
    const scalar_t* __restrict__ node_values,
    output_t* __restrict__ partial) {
  __shared__ double values[kThreads];
  const std::int64_t task_count =
      static_cast<std::int64_t>(frame_count) * kComponents * partial_count;
  for (std::int64_t task = blockIdx.x; task < task_count; task += gridDim.x) {
    const int partial_index = task % partial_count;
    const std::int64_t output = task / partial_count;
    const std::int64_t frame = output / kComponents;
    const int component = output % kComponents;
    const std::int64_t begin = frame_row_ptr[frame];
    const std::int64_t end = frame_row_ptr[frame + 1];
    CUDA_KERNEL_ASSERT(begin >= 0 && begin <= end && end <= node_count);
    double sum = 0.0;
    for (std::int64_t node =
             begin + partial_index * static_cast<std::int64_t>(blockDim.x) +
             threadIdx.x;
         node < end;
         node += static_cast<std::int64_t>(partial_count) * blockDim.x) {
      sum += static_cast<double>(node_values[node * kComponents + component]);
    }
    reduce_block(values, sum);
    if (threadIdx.x == 0) {
      partial[output * partial_count + partial_index] =
          static_cast<output_t>(values[0]);
    }
    __syncthreads();
  }
}

// Final pass of a segment sum: fold the per-block partials of each output.
template <typename scalar_t>
__global__ void finalize_frame_segment_kernel(
    std::int64_t output_count,
    int partial_count,
    const double* __restrict__ partial,
    scalar_t* __restrict__ out) {
  __shared__ double values[kThreads];
  for (std::int64_t output = blockIdx.x; output < output_count;
       output += gridDim.x) {
    double sum = 0.0;
    for (int index = threadIdx.x; index < partial_count; index += blockDim.x) {
      sum += partial[output * partial_count + index];
    }
    reduce_block(values, sum);
    if (threadIdx.x == 0) {
      out[output] = static_cast<scalar_t>(values[0]);
    }
    __syncthreads();
  }
}

// Slices per frame that the partial pass reduces in parallel. Bounding it
// keeps the partial buffer small for a single large frame, which is the
// molecular dynamics case.
torch::Tensor frame_partials(const torch::Tensor& values,
                             std::int64_t frame_count,
                             int components) {
  const auto node_count = values.size(0);
  const std::int64_t average_node_count =
      (node_count + frame_count - 1) / frame_count;
  if (average_node_count <= kThreads) {
    return {};
  }
  const auto count = std::min((average_node_count + kThreads - 1) / kThreads,
                              static_cast<std::int64_t>(kMaximumPartials));
  return torch::empty({frame_count * components, count},
                      values.options().dtype(torch::kFloat64));
}

// Sum ``node_values``, laid out as (node, component), over the node segment of
// each frame into a flat (frame * kComponents) buffer of ``output_t``.
template <typename scalar_t, int kComponents, typename output_t = scalar_t>
void launch_frame_segment_sum(std::int64_t node_count,
                              std::int64_t frame_count,
                              const torch::Tensor& frame_row_ptr,
                              const scalar_t* node_values,
                              const torch::Tensor& partial,
                              output_t* out,
                              cudaStream_t stream) {
  const std::int64_t output_count = frame_count * kComponents;
  const int final_blocks = std::min(output_count, std::int64_t{65535});
  if (!partial.defined()) {
    reduce_frame_segment_kernel<scalar_t, kComponents>
        <<<final_blocks, kThreads, 0, stream>>>(
            node_count, frame_count, 1, frame_row_ptr.data_ptr<std::int64_t>(),
            node_values, out);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  const int partial_count = static_cast<int>(partial.size(1));

  const int partial_blocks =
      std::min(output_count * partial_count, std::int64_t{65535});
  reduce_frame_segment_kernel<scalar_t, kComponents>
      <<<partial_blocks, kThreads, 0, stream>>>(
          node_count, frame_count, partial_count,
          frame_row_ptr.data_ptr<std::int64_t>(), node_values,
          partial.data_ptr<double>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  finalize_frame_segment_kernel<output_t>
      <<<final_blocks, kThreads, 0, stream>>>(output_count, partial_count,
                                              partial.data_ptr<double>(), out);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__global__ void count_owned_atoms(const std::int64_t* types,
                                  const std::int64_t* offsets,
                                  const std::int64_t* local,
                                  const std::int64_t* global,
                                  std::int64_t capacity,
                                  std::int64_t* counts) {
  const auto frame = blockIdx.x;
  const std::int64_t first = offsets ? offsets[frame] : 0;
  const std::int64_t end = offsets ? offsets[frame + 1] : capacity;
  const std::int64_t owned = local[frame];
  CUDA_KERNEL_ASSERT(first >= 0 && first <= end && end <= capacity);
  CUDA_KERNEL_ASSERT(owned >= 0 && owned <= end - first);
  const std::int64_t supplied = global ? global[frame] : 0;
  if (supplied > 0) {
    if (!threadIdx.x) {
      counts[frame] = supplied;
    }
    return;
  }
  std::int64_t count = 0;
  for (std::int64_t i = threadIdx.x; i < owned; i += blockDim.x) {
    count += types[first + i] >= 0;
  }
  count = deepmd::block_sum(count);
  if (!threadIdx.x) {
    counts[frame] = count;
  }
}

__global__ void single_row_offsets(const std::int64_t* count,
                                   std::int64_t* offsets) {
  offsets[0] = 0;
  offsets[1] = count[0];
}

}  // namespace

torch::Tensor counts_to_offsets(const torch::Tensor& counts,
                                std::optional<int64_t> capacity) {
  const auto rows = counts.numel();
  auto offsets =
      torch::empty({rows + 1}, counts.options().dtype(torch::kInt64));
  if (counts.is_cuda() && rows == 1 && counts.scalar_type() == torch::kInt64) {
    const c10::cuda::CUDAGuard guard(counts.device());
    single_row_offsets<<<1, 1, 0, at::cuda::getCurrentCUDAStream()>>>(
        counts.data_ptr<std::int64_t>(), offsets.data_ptr<std::int64_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  } else {
    offsets.narrow(0, 0, 1).zero_();
    auto ends = offsets.slice(0, 1);
    at::cumsum_out(ends, counts, 0, at::kLong);
  }
  if (capacity) {
    offsets.clamp_(0, *capacity);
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
        types.data_ptr<std::int64_t>(),
        offsets.defined() ? offsets.data_ptr<std::int64_t>() : nullptr,
        local.data_ptr<std::int64_t>(),
        global.defined() ? global.data_ptr<std::int64_t>() : nullptr,
        types.numel(), counts.data_ptr<std::int64_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return counts;
}

void reduce_frame_virial(const torch::Tensor& node_virial,
                         const torch::Tensor& offsets,
                         torch::Tensor& virial) {
  const auto nodes = node_virial.size(0);
  const auto frames = virial.size(0);
  auto partial = frame_partials(node_virial, frames, 9);
  AT_DISPATCH_FLOATING_TYPES(node_virial.scalar_type(), "frame_virial", [&] {
    launch_frame_segment_sum<scalar_t, 9>(
        nodes, frames, offsets, node_virial.data_ptr<scalar_t>(), partial,
        virial.data_ptr<scalar_t>(), at::cuda::getCurrentCUDAStream());
  });
}

// The frame boundaries exclude padding past the final offset. The scalar
// and optional virial reductions share the partial buffer on one stream
// and accumulate in FP64.
std::pair<torch::Tensor, torch::Tensor> frame_energy_virial(
    const torch::Tensor& energy,
    const torch::Tensor& virial,
    const torch::Tensor& offsets) {
  constexpr auto op = "frame_energy_virial";
  TORCH_CHECK(energy.is_cuda() && energy.dim() > 0 && offsets.numel() > 0, op,
              ": expected CUDA node energies and at least one offset");
  const auto device = energy.device();
  const std::int64_t nodes = energy.size(0), frames = offsets.numel() - 1;
  const auto check_values = [&](const char* name, const torch::Tensor& values,
                                std::int64_t width) {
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
  auto partial = frame_partials(energy, frames, stress ? 9 : 1);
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
  deepmd::graph::check_frame_counts("frame_scalar_sum", n_node_per_frame,
                                    node_scalar.device());
  return frame_energy_virial(node_scalar.contiguous(), {},
                             counts_to_offsets(n_node_per_frame))
      .first;
}

void deepmd::register_cuda_frame_sum(torch::Library& cuda) {
  cuda.impl("frame_scalar_sum", &frame_scalar_sum);
}
