// SPDX-License-Identifier: LGPL-3.0-or-later
#include <c10/cuda/CUDAException.h>

#include "constraint.h"
#include "device/nv/long_range/charge/weighted.cuh"
#include "device/nv/long_range/frames/frame_sums.cuh"
#include "device/nv/long_range/train/electrostatics/jet.cuh"

namespace deepmd::long_range::training {
namespace {

template <bool Transpose, int Planes>
__global__ void projection_slices(const int64_t* offsets,
                                  const bool* mask,
                                  JetView<double> weight,
                                  JetView<double> source,
                                  double* partial) {
  const NodeRange rows = slice_of_frame(offsets);
  Dual<double> sum(0.), mass(0.);
  for (int64_t i = rows.begin + threadIdx.x; i < rows.end; i += kFrameThreads) {
    if (!mask[i]) {
      continue;
    }
    const auto w = weight.v ? weight.load(i) : Dual<double>(1.);
    const auto q = source.load(4 * i);
    if constexpr (Transpose) {
      sum += w * q;
    } else {
      sum += q;
      mass += w;
    }
  }
  double values[(Transpose ? 1 : 2) * Planes] = {sum.v};
  if constexpr (Planes == 2) {
    values[1] = sum.d;
  }
  if constexpr (!Transpose) {
    values[Planes] = mass.v;
    if constexpr (Planes == 2) {
      values[3] = mass.d;
    }
  }
  write_slice_sum(values, partial);
}

template <int Planes>
__device__ Dual<double> frame_total(const double* sums, int64_t i) {
  return {sums[Planes * i], Planes == 2 ? sums[Planes * i + 1] : 0.};
}

template <bool Transpose, int Planes>
__global__ void project_rows(int64_t rows,
                             const bool* mask,
                             const int64_t* frame,
                             const double* target,
                             const double* sums,
                             const double* weighted_sum,
                             JetView<double> weight,
                             JetView<double> source) {
  const int64_t i = int64_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i >= rows) {
    return;
  }
  if (!mask[i]) {
    source.store(4 * i, 0.);
    if (Transpose && weight.v) {
      weight.store(i, 0.);
    }
    return;
  }
  const int64_t f = frame[i];
  const WeightedCharge<Dual<double>> constraint(
      frame_total<Planes>(sums, 2 * f), target[f],
      frame_total<Planes>(sums, 2 * f + 1));
  auto q = source.load(4 * i);
  if constexpr (Transpose) {
    const auto dw =
        constraint.pullback(q, frame_total<Planes>(weighted_sum, f));
    if (weight.v) {
      weight.store(i, dw);
    }
  } else {
    q = constraint.project(q, weight.v ? weight.load(i) : Dual<double>(1.));
  }
  source.store(4 * i, q);
}

template <bool Transpose, int Planes>
void project(const FieldBatch& field,
             const at::Tensor& target,
             Jet& source,
             Constraint& constraint) {
  const auto rows = field.mask.numel();
  if (!target.defined() || !target.numel()) {
    return;
  }
  const auto frames = field.counts.numel();
  TORCH_CHECK(target.device() == field.mask.device() &&
                  target.scalar_type() == at::kDouble &&
                  target.is_contiguous() && target.numel() == frames,
              "Expected one contiguous float64 target charge per frame on ",
              field.mask.device(), ", got ", target.sizes(), " ",
              target.options(), " for ", frames, " frames");
  if (!rows) {
    return;
  }
  source.check(target, {rows, 4}, Planes == 2, "charge projection input");
  if (constraint.weight.v.defined()) {
    const auto& w = constraint.weight;
    TORCH_CHECK(w.v.numel() == rows, "Expected one charge weight per row");
    w.check(target, w.v.sizes(), Planes == 2, "charge projection weights");
  }
  const auto slices = frame_slices(rows, frames);
  constexpr int width = (Transpose ? 1 : 2) * Planes;
  if constexpr (Transpose) {
    check_tensor(constraint.sums, target.device(), at::kDouble,
                 {3 * frames, Planes}, "saved charge projection sums");
  } else {
    constraint.sums = at::empty({3 * frames, Planes}, target.options());
  }
  auto* sums = constraint.sums.data_ptr<double>();
  auto* weighted_sum = sums + 2 * frames * Planes;
  auto* totals = Transpose ? weighted_sum : sums;
  at::Tensor scratch;
  if (slices > 1) {
    scratch = at::empty({frames, slices, width}, target.options());
  }
  auto* partial = slices > 1 ? scratch.data_ptr<double>() : totals;
  const auto* mask = field.mask.data_ptr<bool>();
  projection_slices<Transpose, Planes>
      <<<dim3(frames, slices), kFrameThreads, 0, field.stream>>>(
          field.offsets.data_ptr<int64_t>(), mask, constraint.weight, source,
          partial);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (slices > 1) {
    collect_slices<width>
        <<<frames, 32, 0, field.stream>>>(partial, slices, totals);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  const auto blocks = (rows + kFrameThreads - 1) / kFrameThreads;
  project_rows<Transpose, Planes><<<blocks, kFrameThreads, 0, field.stream>>>(
      rows, mask, field.frame.data_ptr<int64_t>(), target.data_ptr<double>(),
      sums, weighted_sum, constraint.weight, source);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

void constrain(const FieldBatch& field,
               const at::Tensor& target,
               Jet& state,
               Constraint& constraint) {
  if (state.d.defined()) {
    project<false, 2>(field, target, state, constraint);
  } else {
    project<false, 1>(field, target, state, constraint);
  }
}

void constrain_backward(const FieldBatch& field,
                        const at::Tensor& target,
                        Jet& adjoint,
                        Constraint& constraint) {
  if (adjoint.d.defined()) {
    project<true, 2>(field, target, adjoint, constraint);
  } else {
    project<true, 1>(field, target, adjoint, constraint);
  }
}

}  // namespace deepmd::long_range::training
