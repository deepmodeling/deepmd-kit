// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <c10/cuda/CUDAException.h>

#include "charge_sum.h"
#include "frame_sums.cuh"
#include "workspace.h"

namespace deepmd::long_range {
namespace {

// Writes the offsets of the frames on the node axis: frame_ptr[f] counts the
// nodes of the frames before f, for f in [0, frame_count]. One block scans
// the counts, each thread a contiguous run of frames. Direct sums also
// need the first active position in each nonempty frame as a local origin.
constexpr int kOffsetThreads = 256;

__global__ void __launch_bounds__(kOffsetThreads)
    frame_offsets(const int64_t* __restrict__ n_node_per_frame,
                  int frame_count,
                  int64_t capacity,
                  int64_t* __restrict__ frame_ptr,
                  const bool* __restrict__ node_mask = nullptr,
                  int64_t* __restrict__ origin = nullptr) {
  __shared__ int64_t run_total[kOffsetThreads];
  const int run = 1 + (frame_count - 1) / kOffsetThreads;
  const int begin = min(frame_count, static_cast<int>(threadIdx.x) * run);
  const int end = min(frame_count, begin + run);
  int64_t total = 0;
  for (int f = begin; f < end; ++f) {
    const int64_t count = n_node_per_frame[f];
    CUDA_KERNEL_ASSERT(count >= 0 && count <= capacity);
    total += count;
  }
  run_total[threadIdx.x] = total;
  __syncthreads();
  // Inclusive scan of the run totals.
  for (int stride = 1; stride < kOffsetThreads; stride *= 2) {
    const int64_t addend =
        threadIdx.x >= stride ? run_total[threadIdx.x - stride] : 0;
    __syncthreads();
    run_total[threadIdx.x] += addend;
    __syncthreads();
  }
  // Trailing padding is valid, but every frame must fit the node axis
  // before the direct sum searches its mask for a local origin.
  const int64_t run_end = run_total[threadIdx.x];
  CUDA_KERNEL_ASSERT(run_end <= capacity);
  int64_t offset = run_end - total;
  for (int f = begin; f < end; ++f) {
    frame_ptr[f] = offset;
    int64_t first = offset;
    offset += n_node_per_frame[f];
    if (origin) {
      while (first < offset && !node_mask[first]) {
        ++first;
      }
      origin[f] = first;
    }
  }
  if (threadIdx.x == kOffsetThreads - 1) {
    frame_ptr[frame_count] = run_end;
  }
}

// A partial owner range has one local frame, regardless of its offset
// within the global frame. The caller retains its offsets on the stream.
inline const int64_t* owner_frame_offsets(const ChargeRows& rows,
                                          const int64_t* frame_ptr,
                                          torch::Tensor& storage) {
  if (rows.all_owned()) {
    return frame_ptr;
  }
  const auto options = rows.n_node_per_frame.options().dtype(torch::kInt64);
  storage = torch::full({2}, int64_t{rows.owner_count}, options);
  storage.select(0, 0).zero_();
  return storage.data_ptr<int64_t>();
}

// Per-frame statistics of the charge constraint: the shift of the
// constrained channel, the number of charged nodes, and the potential of the
// charged nodes in that channel summed over them.
constexpr int kStatShift = 0;
constexpr int kStatCount = 1;
constexpr int kStatPotential = 2;
constexpr int kStatWidth = 3;

// Sums, over one slice of one frame, the number of charged nodes and their raw
// charges in the constrained channel.
__global__ void __launch_bounds__(kFrameThreads)
    charge_slices(const float* __restrict__ charge,
                  const bool* __restrict__ node_mask,
                  const int64_t* __restrict__ frame_ptr,
                  int channels,
                  int channel,
                  double* __restrict__ slice_sum) {
  const NodeRange slice = slice_of_frame(frame_ptr);
  double value[2] = {0.0, 0.0};
  for (int64_t node = slice.begin + threadIdx.x; node < slice.end;
       node += kFrameThreads) {
    if (node_mask[node]) {
      value[0] += 1.0;
      value[1] += charge[node * channels + channel];
    }
  }
  write_slice_sum<2>(value, slice_sum);
}

// The shift s_f = (sum_f c - Q_f) / max(n_f, 1) of the constrained channel of
// every frame, from the slice sums of charge_slices.
__global__ void charge_shift(const double* __restrict__ slice_sum,
                             int slice_count,
                             int frame_count,
                             const double* __restrict__ total_charge,
                             double* __restrict__ frame_stat) {
  const int f = blockIdx.x * blockDim.x + threadIdx.x;
  if (f >= frame_count) {
    return;
  }
  double count = 0.0;
  double sum = 0.0;
  for (int slice = 0; slice < slice_count; ++slice) {
    const double* entry =
        slice_sum + (static_cast<int64_t>(f) * slice_count + slice) * 2;
    count += entry[0];
    sum += entry[1];
  }
  // A frame without a charged node has nothing to shift.
  count = fmax(count, 1.0);
  frame_stat[f * kStatWidth + kStatShift] = (sum - total_charge[f]) / count;
  frame_stat[f * kStatWidth + kStatCount] = count;
}

// Frame offsets are required even when no charge channel is constrained.
// Only direct sums request the first active row of each frame.
struct ChargeFrames {
  const Workspace& storage;
  const ChargeRows& rows;
  int channel, frames, slices;
  int64_t offsets_at, stats_at, partial_at;

  ChargeFrames(Workspace& workspace, const ChargeRows& input, int constrained)
      : storage(workspace),
        rows(input),
        channel(constrained),
        frames(static_cast<int>(rows.n_node_per_frame.size(0))),
        slices(channel < 0 ? 0 : frame_slices(rows.coord.size(0), frames)),
        offsets_at(workspace.reserve<int64_t>(frames + 1)),
        stats_at(workspace.reserve<double>(slices ? int64_t{frames} * kStatWidth
                                                  : 0)),
        partial_at(workspace.reserve<double>(int64_t{frames} * slices * 2)) {}

  struct View {
    const int64_t* offsets;
    double* stats;
  };

  View prepare(cudaStream_t stream, int64_t* origin = nullptr) const {
    const auto counts = rows.n_node_per_frame.to(torch::kInt64).contiguous();
    auto* offsets = storage.at<int64_t>(offsets_at);
    const auto* mask = rows.node_mask.data_ptr<bool>();
    frame_offsets<<<1, kOffsetThreads, 0, stream>>>(counts.data_ptr<int64_t>(),
                                                    frames, rows.coord.size(0),
                                                    offsets, mask, origin);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (!slices) {
      return {offsets, nullptr};
    }
    auto* partial = storage.at<double>(partial_at);
    auto* stats = storage.at<double>(stats_at);
    charge_slices<<<dim3(frames, slices), kFrameThreads, 0, stream>>>(
        rows.charge.data_ptr<float>(), mask, offsets,
        static_cast<int>(rows.charge.size(1)), channel, partial);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    charge_shift<<<(frames + kFrameThreads - 1) / kFrameThreads, kFrameThreads,
                   0, stream>>>(partial, slices, frames,
                                rows.total_charge.data_ptr<double>(), stats);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {offsets, stats};
  }
};

// Round once after subtracting the frame shift in double precision.
// Masked rows do not participate, even when their raw charge is nonfinite.
__device__ __forceinline__ void store_charges(const float* charge,
                                              float* output,
                                              int64_t node,
                                              int frame,
                                              bool active,
                                              int channels,
                                              int channel,
                                              const double* stats) {
  const double shift =
      active && stats ? stats[frame * kStatWidth + kStatShift] : 0.0;
  for (int c = 0; c < channels; ++c) {
    const int64_t index = node * channels + c;
    const double value = active ? charge[index] : 0.0;
    output[index] = static_cast<float>(c == channel ? value - shift : value);
  }
}

}  // namespace
}  // namespace deepmd::long_range
