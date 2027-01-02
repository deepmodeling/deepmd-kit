// SPDX-License-Identifier: LGPL-3.0-or-later
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include "device/nv/registration/operators.h"
#include "device/nv/train/graph/batch.h"
#include "graph/pair_potential.h"

namespace deepmd::training {
namespace {
constexpr int threads = 256;
int grid(Index size) {
  return std::min<Index>((size + threads - 1) / threads, 65535);
}

__constant__ float zero_residual[kPairRow];

template <bool Physical>
__global__ void pair_energy(const Index* type,
                            const Index* frame,
                            const Index* index,
                            const double* vector,
                            const bool* mask,
                            const float* weight,
                            const float* table,
                            Index stride,
                            Index count,
                            double* energy,
                            double* force,
                            double* virial) {
  for (Index e = Index(blockIdx.x) * blockDim.x + threadIdx.x; e < count;
       e += Index(gridDim.x) * blockDim.x) {
    if (!mask[e]) {
      continue;
    }
    const Index src = index[e], dst = index[count + e];
    const float* row = table + (type[dst] * stride + type[src]) * kPairRow;
    float r[3];
    float r2 = 0.f;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      r[j] = static_cast<float>(vector[3 * e + j]);
      r2 += r[j] * r[j];
    }
    double u, scale;
    if (!pair_components(row, zero_residual, r, r2, u, scale)) {
      continue;
    }
    if (energy) {
      atomicAdd(energy + dst, 0.5 * u);
    }
    if constexpr (Physical) {
#pragma unroll
      for (int a = 0; a < 3; ++a) {
        const double grad = 0.5 * weight[dst] * scale * r[a];
        if (force && src != dst) {
          atomicAdd(force + 3 * dst + a, grad);
          atomicAdd(force + 3 * src + a, -grad);
        }
        if (virial) {
#pragma unroll
          for (int j = 0; j < 3; ++j) {
            atomicAdd(virial + 9 * frame[src] + 3 * a + j,
                      -grad * vector[3 * e + j]);
          }
        }
      }
    }
  }
}

// A statistics table contains one complete channel row per active type
// or a single row shared by all types.
Index statistic_rows(const Tensor& table,
                     Index width,
                     bool per_type,
                     Index types) {
  TORCH_CHECK(
      table.numel() % width == 0 &&
          table.numel() / width >= (per_type ? std::max<Index>(1, types) : 1),
      "Expected output statistics with ", width, " channels covering ",
      per_type ? types : 1, " rows, got ", table.sizes());
  return table.numel() / width;
}

struct Statistics {
  const double *bias, *shift, *scale, *parent;
  const double* extra;
  bool per_type;
  Index ntypes;
};

// The output channels share one reduction. Only an intensive head counts
// valid nodes, independently of the number of feature channels.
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
      CUDA_KERNEL_ASSERT(types[i] >= 0 && types[i] < stats.ntypes);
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
                  (!table || width == 1),
              "Inconsistent CUDA training outputs");
  statistic_rows(shift, width, per_type, ntypes);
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
    TORCH_CHECK(table->dim() == 2 && table->size(1) == kPairRow,
                "Expected a pair coefficient matrix with ", kPairRow,
                " columns, got shape ", table->sizes());
    const Index stride = std::llround(std::sqrt(table->size(0)));
    TORCH_CHECK(table->size(0) == stride * stride && stride >= ntypes,
                "Expected a square number of type pairs covering ", ntypes,
                " types, got ", table->size(0), " pairs");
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
    if (b.e) {
      auto launch = [&](auto kernel) {
        kernel<<<grid(b.e), threads, 0, stream>>>(
            type, frame, graph[Endpoints].const_data_ptr<Index>(),
            graph[Vector].const_data_ptr<double>(),
            graph[Mask].const_data_ptr<bool>(), weight,
            table->const_data_ptr<float>(), stride, b.e,
            atomic ? atomic->data_ptr<double>() : nullptr,
            force ? force->data_ptr<double>() : nullptr,
            virial ? virial->data_ptr<double>() : nullptr);
      };
      if (force || virial) {
        launch(pair_energy<true>);
      } else if (atomic) {
        launch(pair_energy<false>);
      }
    }
  }
  if (b.real && values) {
    const Statistics stats{
        bias.const_data_ptr<double>(),
        shift.const_data_ptr<double>(),
        optional_data<double>(stddev, b, shift.numel(), "stddev"),
        optional_data<double>(parent, b, ntypes * width, "parent"),
        optional_data<double>(extra, b, b.real * width, "extra"),
        per_type,
        ntypes};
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
                              Index types,
                              float* values,
                              float* reference,
                              double* extra) {
  for (Index j = Index(blockIdx.x) * blockDim.x + threadIdx.x; j < real * width;
       j += Index(blockDim.x) * gridDim.x) {
    const Index i = j / width, c = j % width;
    if (weight[i] && types) {
      CUDA_KERNEL_ASSERT(type[i] >= 0 && type[i] < types);
    }
    const Index k = type[i] * width + c;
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
  if (atomic) {
    graph::check_tensor("output_seed", "atomic", *atomic, b.device, at::kDouble,
                        {b.real, width});
  }
  if (total) {
    graph::check_tensor("output_seed", "total", *total, b.device, at::kDouble,
                        {b.frame_count(), width});
  }
  auto result = at::empty({b.n, width}, graph[Weight].options());
  Optional extra;
  if (coupled) {
    extra = at::empty({b.real, width}, graph[Vector].options());
  }
  if (b.n > b.real) {
    result.narrow(0, b.real, b.n - b.real).zero_();
  }
  Index types = b.n - b.real;
  if (scale) {
    check_tensor(*scale, b.device);
    const Index rows = statistic_rows(*scale, width, per_type, types);
    if (per_type && !types) {
      types = rows;
    }
  }
  if (b.real) {
    scatter_seeds<<<grid(b.real * width), threads, 0,
                    at::cuda::getCurrentCUDAStream()>>>(
        b.real, width, graph[Type].const_data_ptr<Index>(),
        graph[Frame].const_data_ptr<Index>(),
        graph[Weight].const_data_ptr<float>(),
        atomic ? atomic->const_data_ptr<double>() : nullptr,
        total ? total->const_data_ptr<double>() : nullptr,
        optional_data<double>(counts, b, b.frame_count(), "counts"),
        scale ? scale->const_data_ptr<double>() : nullptr, per_type, types,
        result.data_ptr<float>(),
        b.n > b.real ? result.data_ptr<float>() + b.real * width : nullptr,
        extra ? extra->data_ptr<double>() : nullptr);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {result, extra};
}

}  // namespace

void register_cuda_outputs(torch::Library& training) {
  training.def(
      "assemble(Tensor[] graph, Tensor raw, Tensor(a!)? force, Tensor(b!)? "
      "virial, "
      "Tensor bias, Tensor shift, Tensor? stddev, Tensor? parent, Tensor? "
      "table, Tensor? extra, "
      "bool per_type, bool intensive, bool atom_output, bool frame_output) -> "
      "(Tensor?, Tensor?, Tensor?)",
      torch::dispatch(c10::kCUDA, TORCH_FN(assemble)));
  training.def("output_seed",
               torch::dispatch(c10::kCUDA, TORCH_FN(output_seed)));
}

}  // namespace deepmd::training
