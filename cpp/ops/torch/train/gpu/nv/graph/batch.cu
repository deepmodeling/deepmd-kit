// SPDX-License-Identifier: LGPL-3.0-or-later
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include "batch.h"
#include "graph/gpu/nv/edge_force_virial.h"
#include "train/gpu/nv/engine.h"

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
    Index lo = 0, hi = frames;
    while (lo < hi) {
      const Index m = lo + (hi - lo) / 2;
      if (ptr[m + 1] <= i) {
        lo = m + 1;
      } else {
        hi = m;
      }
    }
    const Index t = types[i];
    // Rows outside the logical frame prefix are padding. A halo row
    // still supplies its true type even when it carries zero energy weight.
    CUDA_KERNEL_ASSERT(lo == frames || t < ntypes);
    type[i] = t < 0 || lo == frames ? 0 : t;
    frame[i] = lo == frames && !references ? frames - 1 : lo;
    live[i] = t >= 0 && lo < frames && (!owned || (i - ptr[lo]) < owned[lo]);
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
                  (!local || local->numel() == nf) &&
                  (!state.numel() ||
                   (state.numel() == 2 * nf &&
                    (!references ||
                     (reference && reference->numel() == 2 * references)))),
              "Inconsistent CUDA training node or frame counts");
  for (auto* t : {&types, &counts, &state}) {
    check_tensor(*t, device);
  }
  if (local) {
    check_tensor(*local, device);
  }
  if (reference) {
    check_tensor(*reference, device);
  }
  const auto ptr = frame_row_pointer(counts);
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

// The output channels share one reduction. Only an intensive head counts
// valid nodes, independently of the number of feature channels.
struct Statistics {
  const double *bias, *shift, *scale, *parent;
  const double* extra;
  bool per_type;
};

__global__ void collect_values(const float* values,
                               const Index* types,
                               const Index* frame,
                               const float* weight,
                               Statistics stats,
                               bool vacuum,
                               bool pair,
                               Index real,
                               Index width,
                               double* atomic,
                               double* total,
                               double* counts) {
  for (Index j = Index(blockIdx.x) * blockDim.x + threadIdx.x; j < real * width;
       j += Index(gridDim.x) * blockDim.x) {
    const Index i = j / width;
    double value = 0.;
    if (weight[i]) {
      const Index c = j % width, k = types[i] * width + c;
      const Index stat = stats.per_type ? k : c;
      const float raw = values[j] - (vacuum ? values[real * width + k] : 0.f);
      value = double(raw + float(stats.bias[k]));
      if (stats.scale) {
        value *= stats.scale[stat];
      }
      value += stats.shift[stat];
      if (stats.extra) {
        value += stats.extra[j];
      }
      if (stats.parent) {
        value += stats.parent[k];
      }
      if (pair) {
        value += atomic[j];
      }
      if (total) {
        atomicAdd(total + frame[i] * width + c, value);
      }
      if (counts && !c) {
        atomicAdd(counts + frame[i], 1.);
      }
    }
    if (atomic) {
      atomic[j] = value;
    }
  }
}

__global__ void mean(double* total,
                     const double* counts,
                     Index n,
                     Index width) {
  for (Index j = Index(blockIdx.x) * blockDim.x + threadIdx.x; j < n;
       j += Index(gridDim.x) * blockDim.x) {
    total[j] /= fmax(1., counts[j / width]);
  }
}

template <class T>
const T* optional_data(const Optional& t, const Batch& b, Index size) {
  if (!t) {
    return nullptr;
  }
  check_tensor(*t, b.device);
  TORCH_CHECK(t->numel() == size, "Inconsistent CUDA output extent");
  return t->const_data_ptr<T>();
}

// The pair contribution accumulates directly into fresh physical outputs
// before autograd receives them. Value-only calls never allocate those outputs.
std::tuple<Optional, Optional, Optional> assemble(TensorList graph,
                                                  const Tensor& raw,
                                                  Optional force,
                                                  Optional virial,
                                                  const Tensor& bias,
                                                  const Tensor& shift,
                                                  const Optional& stddev,
                                                  const Optional& parent,
                                                  const Optional& table,
                                                  const Optional& extra,
                                                  bool per_type,
                                                  bool intensive,
                                                  bool atom_output,
                                                  bool frame_output) {
  const Batch b(graph);
  const c10::cuda::CUDAGuard guard(b.device);
  const auto stream = at::cuda::getCurrentCUDAStream();
  const bool values = atom_output || frame_output;
  const Index width = raw.size(1), ntypes = bias.size(0),
              frames = b.frame_count();
  for (auto* t : {&raw, &bias, &shift}) {
    check_tensor(*t, b.device);
  }
  TORCH_CHECK(width > 0 && raw.numel() == b.n * width &&
                  bias.numel() == ntypes * width &&
                  (b.real == b.n || b.n - b.real == ntypes) &&
                  shift.numel() >= (per_type ? ntypes : 1) * width &&
                  (!table || width == 1),
              "Inconsistent CUDA training outputs");
  auto options = graph[Vector].options();
  Optional atomic, total, counts;
  if (atom_output || (table && values)) {
    atomic = at::empty({b.real, width}, options);
  }
  if (frame_output) {
    total = at::zeros({frames, width}, options);
    if (intensive) {
      counts = at::zeros({frames}, options);
    }
  }
  const auto* type = graph[Type].const_data_ptr<Index>();
  const auto* frame = graph[Frame].const_data_ptr<Index>();
  const auto* weight = graph[Weight].const_data_ptr<float>();
  if (table) {
    check_tensor(*table, b.device);
    const Index stride = std::llround(std::sqrt(table->size(0)));
    TORCH_CHECK(table->dim() == 2 && table->size(0) == stride * stride &&
                    table->size(1) == 16 && stride >= ntypes,
                "Invalid pair coefficient table");
    if (atomic) {
      atomic->zero_();
    }
    if (force) {
      check_tensor(*force, b.device);
    }
    if (virial) {
      check_tensor(*virial, b.device);
    }
    TORCH_CHECK((!force || force->numel() == 3 * b.real) &&
                    (!virial || virial->numel() == 9 * frames),
                "Invalid physical output dimensions");
    short_range(type, frame, graph[Endpoints].const_data_ptr<Index>(),
                graph[Vector].const_data_ptr<double>(),
                graph[Mask].const_data_ptr<bool>(), weight,
                table->const_data_ptr<float>(), stride, b.e,
                atomic ? atomic->data_ptr<double>() : nullptr,
                {force ? force->data_ptr<double>() : nullptr,
                 virial ? virial->data_ptr<double>() : nullptr},
                stream);
  }
  if (b.real && values) {
    const Statistics stats{bias.const_data_ptr<double>(),
                           shift.const_data_ptr<double>(),
                           optional_data<double>(stddev, b, shift.numel()),
                           optional_data<double>(parent, b, ntypes * width),
                           optional_data<double>(extra, b, b.real * width),
                           per_type};
    collect_values<<<grid(b.real * width), threads, 0, stream>>>(
        raw.const_data_ptr<float>(), type, frame, weight, stats, b.real < b.n,
        table.has_value(), b.real, width,
        atomic ? atomic->data_ptr<double>() : nullptr,
        total ? total->data_ptr<double>() : nullptr,
        counts ? counts->data_ptr<double>() : nullptr);
    if (counts) {
      mean<<<grid(frames * width), threads, 0, stream>>>(
          total->data_ptr<double>(), counts->const_data_ptr<double>(),
          frames * width, width);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (!atom_output) {
    atomic.reset();
  }
  return {atomic, total, counts};
}

__global__ void scatter_seeds(Index real,
                              Index width,
                              const Index* type,
                              const Index* frame,
                              const float* weight,
                              const double* atomic,
                              const double* total,
                              const double* counts,
                              const double* scale,
                              bool per_type,
                              float* values,
                              float* reference,
                              double* extra) {
  for (Index j = Index(blockIdx.x) * blockDim.x + threadIdx.x; j < real * width;
       j += Index(blockDim.x) * gridDim.x) {
    const Index i = j / width, c = j % width, k = type[i] * width + c;
    double v = 0.;
    if (weight[i]) {
      if (total) {
        v = total[frame[i] * width + c] /
            (counts ? fmax(1., counts[frame[i]]) : 1.);
      }
      if (atomic) {
        v += atomic[j];
      }
    }
    // The additive energy enters after the short-range statistics. Its
    // cotangent retains the output precision even when the fitting uses FP32.
    if (extra) {
      extra[j] = v;
    }
    if (scale && weight[i]) {
      v *= scale[per_type ? k : c];
    }
    values[j] = float(v);
    if (reference && weight[i]) {
      atomicAdd(reference + k, -float(v));
    }
  }
}

std::tuple<Tensor, Optional> output_seed(TensorList graph,
                                         const Optional& atomic,
                                         const Optional& total,
                                         const Optional& counts,
                                         const Optional& scale,
                                         bool per_type,
                                         bool coupled) {
  const Batch b(graph, Saved);
  const c10::cuda::CUDAGuard guard(b.device);
  TORCH_CHECK(atomic || total, "An output gradient is required");
  const Index width = (atomic ? *atomic : *total).size(1);
  TORCH_CHECK(width > 0, "Invalid training output width");
  auto result = at::empty({b.n, width}, graph[Weight].options());
  Optional extra;
  if (coupled) {
    extra = at::empty({b.real, width}, graph[Vector].options());
  }
  if (b.n > b.real) {
    result.narrow(0, b.real, b.n - b.real).zero_();
  }
  if (scale) {
    check_tensor(*scale, b.device);
  }
  if (b.real) {
    scatter_seeds<<<grid(b.real * width), threads, 0,
                    at::cuda::getCurrentCUDAStream()>>>(
        b.real, width, graph[Type].const_data_ptr<Index>(),
        graph[Frame].const_data_ptr<Index>(),
        graph[Weight].const_data_ptr<float>(),
        optional_data<double>(atomic, b, b.real * width),
        optional_data<double>(total, b, b.frame_count() * width),
        optional_data<double>(counts, b, b.frame_count()),
        scale ? scale->const_data_ptr<double>() : nullptr, per_type,
        result.data_ptr<float>(),
        b.n > b.real ? result.data_ptr<float>() + b.real * width : nullptr,
        extra ? extra->data_ptr<double>() : nullptr);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {result, extra};
}

TORCH_LIBRARY(deepmd_train, m) {
  m.def("nodes", torch::dispatch(c10::kCUDA, TORCH_FN(nodes)));
  m.def(
      "assemble(Tensor[] graph, Tensor raw, Tensor(a!)? force, Tensor(b!)? "
      "virial, "
      "Tensor bias, Tensor shift, Tensor? stddev, Tensor? parent, Tensor? "
      "table, Tensor? extra, "
      "bool per_type, bool intensive, bool atom_output, bool frame_output) -> "
      "(Tensor?, Tensor?, Tensor?)",
      torch::dispatch(c10::kCUDA, TORCH_FN(assemble)));
  m.def("output_seed", torch::dispatch(c10::kCUDA, TORCH_FN(output_seed)));
}

}  // namespace
}  // namespace deepmd::training
