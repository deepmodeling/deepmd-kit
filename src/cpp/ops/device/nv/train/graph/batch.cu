// SPDX-License-Identifier: LGPL-3.0-or-later
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include "batch.h"
#include "device/nv/graph/frames/frame.h"
#include "device/nv/registration/operators.h"
#include "graph/frame_rows.h"

namespace deepmd::training {
namespace {
constexpr int threads = 256;
int grid(Index size) {
  return std::min<Index>((size + threads - 1) / threads, 65535);
}

// One padding frame separates the true frame axis from the isolated
// reference sites. The same frame lookup resolves output ownership.
__global__ void prepare_nodes(const Index* types,
                              const Index* ptr,
                              const Index* owned,
                              Index real,
                              Index frames,
                              Index ntypes,
                              Index references,
                              Index* type,
                              Index* frame,
                              float* live) {
  for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x;
       i < real + references; i += Index(blockDim.x) * gridDim.x) {
    if (i >= real) {
      type[i] = i - real;
      frame[i] = frames + 1 + i - real;
      continue;
    }
    if (i >= ptr[frames]) {
      type[i] = 0;
      frame[i] = references ? frames : frames - 1;
      live[i] = 0.f;
      continue;
    }
    const auto span = resolve_node_frame_span(i, frames, ptr);
    const Index t = types[i];
    // Halo atoms retain their type even when their energy weight is zero.
    CUDA_KERNEL_ASSERT(t < ntypes);
    type[i] = t < 0 ? 0 : t;
    frame[i] = span.frame;
    live[i] = owned ? node_is_local_owned(i, span, owned, t >= 0) : t >= 0;
  }
}

__global__ void reference_frames(const Index* counts,
                                 const float* state,
                                 const float* reference,
                                 Index frames,
                                 Index total,
                                 Index* global,
                                 float* charge) {
  for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += Index(blockDim.x) * gridDim.x) {
    global[i] = i < frames ? counts[i] : Index(i > frames);
    if (charge) {
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        charge[2 * i + c] = i < frames    ? state[2 * i + c]
                            : i == frames ? 0.f
                                          : reference[2 * (i - frames - 1) + c];
      }
    }
  }
}

std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor> nodes(
    const Tensor& types,
    const Tensor& counts,
    const Optional& local,
    const Optional& global,
    const Tensor& state,
    const Optional& reference,
    Index ntypes,
    Index references) {
  const auto device = types.device();
  const c10::cuda::CUDAGuard guard(device);
  const auto stream = at::cuda::getCurrentCUDAStream();
  const Index n = types.numel(), nf = counts.numel();
  TORCH_CHECK(nf > 0 && ntypes > 0 &&
                  (references == 0 || references == ntypes) &&
                  (!local || local->numel() == nf),
              "Inconsistent CUDA training node or frame counts");
  check_tensor(types, device);
  check_tensor(counts, device);
  check_charge(state, device, nf);
  if (local) {
    check_tensor(*local, device);
  }
  if (references && state.numel()) {
    TORCH_CHECK(reference, "Expected CUDA training reference charge and spin");
    graph::check_tensor("CUDA training", "reference charge and spin",
                        *reference, device, at::kFloat, {references, 2});
  } else if (reference) {
    check_tensor(*reference, device);
  }
  const auto ptr = counts_to_offsets(counts);
  auto type = at::empty({n + references}, types.options());
  auto frame = at::empty_like(type);
  auto live = at::empty({n}, types.options().dtype(at::kFloat));
  if (n + references) {
    prepare_nodes<<<grid(n + references), threads, 0, stream>>>(
        types.const_data_ptr<Index>(), ptr.const_data_ptr<Index>(),
        local ? local->const_data_ptr<Index>() : nullptr, n, nf, ntypes,
        references, type.data_ptr<Index>(), frame.data_ptr<Index>(),
        live.data_ptr<float>());
  }
  auto count = frame_atom_counts(types, ptr, local ? *local : counts,
                                 global ? *global : Tensor{});
  Tensor charge = state;
  if (references) {
    const Index total = nf + 1 + references;
    auto expanded = at::empty({total}, count.options());
    if (state.numel()) {
      charge = at::empty({total, 2}, state.options());
    }
    reference_frames<<<grid(total), threads, 0, stream>>>(
        count.const_data_ptr<Index>(), state.const_data_ptr<float>(),
        reference ? reference->const_data_ptr<float>() : nullptr, nf, total,
        expanded.data_ptr<Index>(),
        charge.numel() ? charge.data_ptr<float>() : nullptr);
    count = std::move(expanded);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {type, frame, count, live, charge};
}

}  // namespace

void register_cuda_batch(torch::Library& training) {
  // Without reference rows the frame conditions remain a read-only alias.
  training.def(
      "nodes(Tensor types, Tensor counts, Tensor? n_local, Tensor? n_global, "
      "Tensor(a) state, Tensor? reference, int ntypes, int references) -> "
      "(Tensor, Tensor, Tensor, Tensor, Tensor(a))",
      torch::dispatch(c10::kCUDA, TORCH_FN(nodes)));
}

}  // namespace deepmd::training
