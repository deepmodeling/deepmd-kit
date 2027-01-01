// SPDX-License-Identifier: LGPL-3.0-or-later

#include <c10/cuda/CUDAException.h>
#include <math_constants.h>

#include <type_traits>
#include <utility>

#include "device/nv/dpa4c/first/launch.h"
#include "device/nv/graph/frames/frame.h"
#include "device/nv/graph/observables/edge_force_virial.h"
#include "results.h"

namespace deepmd_dpa4c {

namespace {

__device__ __forceinline__ double fixed_point_value(unsigned long long word) {
  return static_cast<double>(static_cast<long long>(word)) *
         (1.0 / static_cast<double>(deepmd_dpa4c::kForceFixedScale));
}

// Frame totals the single-frame epilogue reduces: the energy and the nine
// virial components.
constexpr int kEpilogueTotals = 10;

// Long-range energy and explicit derivatives cover owned rows only.
struct ExplicitTerms {
  long count;
  const double* energy;
  const float* force;
  const double* frame_virial;
};

__device__ __forceinline__ bool out_of_range(const unsigned long long* words,
                                             long node) {
  if (!words) {
    return false;
  }
  const auto* carry = words + node * kForceWords + kForceCarry;
  return (carry[0] | carry[1] | carry[2]) != 0;
}

// A force outside the fixed-point range invalidates the entire frame.
__device__ __forceinline__ double node_energy(
    long node,
    const double* raw_energy,
    const double* seed,
    const unsigned long long* force_fixed,
    const unsigned long long* spin_fixed,
    ExplicitTerms extra) {
  if (out_of_range(force_fixed, node) || out_of_range(spin_fixed, node)) {
    return CUDART_NAN;
  }
  const double value = raw_energy[node] * seed[node];
  return node < extra.count ? value + extra.energy[node] : value;
}

__device__ __forceinline__ void write_force(
    long node,
    int component,
    const unsigned long long* force_fixed,
    const unsigned long long* spin_fixed,
    const float* spin_gradient,
    ExplicitTerms extra,
    double* force,
    double* force_mag) {
  const long entry = node * 3 + component;
  const long word = node * kForceWords + component;
  double value = fixed_point_value(force_fixed[word]);
  if (node < extra.count) {
    value += static_cast<double>(extra.force[entry]);
  }
  force[entry] = value;
  if (force_mag) {
    // The magnetic force negates both on-site and source moment gradients.
    force_mag[entry] = -(static_cast<double>(spin_gradient[entry]) +
                         fixed_point_value(spin_fixed[word]));
  }
}

// A fixed-point word cannot represent a nonfinite force. If a frame total
// is nonfinite, invalidate all forces in that frame and leave padding alone.
__device__ __forceinline__ void invalidate_forces(long begin,
                                                  long end,
                                                  double* force,
                                                  double* force_mag) {
  for (long i = 3 * begin + threadIdx.x; i < 3 * end; i += blockDim.x) {
    force[i] = CUDART_NAN;
    if (force_mag) {
      force_mag[i] = CUDART_NAN;
    }
  }
}

// Each block reduces its fixed slice in node order. A warp per total reduces
// the same logical thread indices by a fixed butterfly. The last block to
// arrive folds the partials in block order, independent of completion order.
template <int Totals>
__global__ void __launch_bounds__(kEpilogueThreads* Totals)
    energy_force_epilogue_kernel(
        long node_count,
        const long* __restrict__ n_node,
        const unsigned long long* __restrict__ force_fixed,
        const unsigned long long* __restrict__ spin_fixed,
        const float* __restrict__ spin_gradient,
        const double* __restrict__ raw_energy,
        const double* __restrict__ seed,
        const float* __restrict__ node_virial,
        ExplicitTerms extra,
        double* __restrict__ force,
        double* __restrict__ force_mag,
        double* __restrict__ atom_energy,
        double* __restrict__ partial,
        unsigned int* __restrict__ arrivals,
        double* __restrict__ energy,
        double* __restrict__ virial) {
  constexpr int kWarps = kEpilogueThreads / 32;
  const long frame_end = n_node[0];
  const int total = threadIdx.x / kEpilogueThreads;
  const int logical = threadIdx.x % kEpilogueThreads;
  const int lane = threadIdx.x % 32;
  const int warp = logical / 32;
  // Total 0 is the energy and total 1 + c the virial component c; the warps
  // of totals 1 to 3 also write force component total - 1.
  const int component = total - 1;
  double sum = 0.0;
  for (long node = blockIdx.x * static_cast<long>(kEpilogueThreads) + logical;
       node < node_count;
       node += static_cast<long>(kEpilogueThreads) * gridDim.x) {
    if (Totals == 1 || total == 0) {
      const double value =
          node_energy(node, raw_energy, seed, force_fixed, spin_fixed, extra);
      atom_energy[node] = value;
      if (node < frame_end) {
        sum += value;
      }
      continue;
    }
    if (component < 3) {
      write_force(node, component, force_fixed, spin_fixed, spin_gradient,
                  extra, force, force_mag);
    }
    if (node < frame_end) {
      sum += static_cast<double>(node_virial[node * 9 + component]);
    }
  }

  // === Block totals in a fixed order ===
  __shared__ double warp_totals[kWarps][Totals];
  __shared__ bool last_block;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum += __shfl_down_sync(0xffffffffu, sum, offset);
  }
  if (lane == 0) {
    warp_totals[warp][total] = sum;
  }
  __syncthreads();
  if (threadIdx.x < Totals) {
    double value = 0.0;
    for (int w = 0; w < kWarps; ++w) {
      value += warp_totals[w][threadIdx.x];
    }
    partial[blockIdx.x * Totals + threadIdx.x] = value;
  }
  // === The last block to arrive folds the block totals ===
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    last_block = atomicAdd(arrivals, 1u) == gridDim.x - 1;
  }
  __syncthreads();
  if (!last_block) {
    return;
  }
  __threadfence();
  // Warp k of the block folds total k.
  __shared__ double totals[Totals];
  const int fold = threadIdx.x / 32;
  if (fold < Totals) {
    double value = 0.0;
    for (int block = lane; block < static_cast<int>(gridDim.x); block += 32) {
      value += __ldcg(partial + block * Totals + fold);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    if (lane == 0) {
      if (fold && extra.frame_virial) {
        value += extra.frame_virial[fold - 1];
      }
      totals[fold] = value;
      if (fold == 0) {
        energy[0] = value;
      } else {
        virial[fold - 1] = value;
      }
    }
  }
  if constexpr (Totals == 1) {
    return;
  }
  __syncthreads();
  // A fixed-point force word cannot hold a non-finite value. A non-finite
  // descriptor makes the energy non-finite, and a non-finite edge gradient,
  // from which every force follows, the virial of its destination, so a
  // frame whose totals are not finite reports every force of its nodes as
  // not a number. Nodes past the frame belong to none and keep their forces,
  // as in the multi-frame path.
  bool finite = true;
#pragma unroll
  for (int index = 0; index < Totals; ++index) {
    finite = finite && isfinite(totals[index]);
  }
  if (!finite) {
    invalidate_forces(0, min(frame_end, node_count), force, force_mag);
  }
}

// Per-node results of a batch of several frames; the frame totals follow
// from the segment reductions of the caller.
__global__ void energy_force_nodes_kernel(
    long node_count,
    const unsigned long long* __restrict__ force_fixed,
    const unsigned long long* __restrict__ spin_fixed,
    const float* __restrict__ spin_gradient,
    const double* __restrict__ raw_energy,
    const double* __restrict__ seed,
    ExplicitTerms extra,
    double* __restrict__ force,
    double* __restrict__ force_mag,
    double* __restrict__ atom_energy) {
  for (long node = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
       node < node_count; node += static_cast<long>(blockDim.x) * gridDim.x) {
#pragma unroll
    for (int component = 0; component < 3; ++component) {
      write_force(node, component, force_fixed, spin_fixed, spin_gradient,
                  extra, force, force_mag);
    }
    atom_energy[node] =
        node_energy(node, raw_energy, seed, force_fixed, spin_fixed, extra);
  }
}

// One warp checks the final energy and virial of a frame after any
// long-range contribution. Only a broken frame needs a pass over its nodes.
__global__ void mark_broken_frames(const double* energy,
                                   const double* virial,
                                   const long* frame_row_ptr,
                                   double* force,
                                   double* force_mag) {
  const long frame = blockIdx.x;
  const int lane = threadIdx.x;
  const bool broken =
      lane == 0 ? !isfinite(energy[frame])
                : lane <= 9 && !isfinite(virial[9 * frame + lane - 1]);
  if (__any_sync(0xffffffffu, broken)) {
    invalidate_forces(frame_row_ptr[frame], frame_row_ptr[frame + 1], force,
                      force_mag);
  }
}

}  // namespace

void finish_energy_force(cudaStream_t stream,
                         long node_count,
                         int blocks,
                         const EpilogueInputs& step,
                         const SpinTerms* spin,
                         const SourceVirialTerms* source_virial,
                         const deepmd::long_range::InteractionTerms* long_range,
                         torch::Tensor& energy,
                         torch::Tensor& atom_energy,
                         torch::Tensor& force,
                         torch::Tensor& virial,
                         torch::Tensor& atom_virial_output) {
  const auto* force_words = step.force_fixed.numel()
                                ? reinterpret_cast<const unsigned long long*>(
                                      step.force_fixed.data_ptr<int64_t>())
                                : nullptr;
  const auto* spin_words = spin != nullptr && spin->fixed.numel()
                               ? reinterpret_cast<const unsigned long long*>(
                                     spin->fixed.data_ptr<int64_t>())
                               : nullptr;
  const float* spin_gradient = spin != nullptr && spin->gradient.numel()
                                   ? spin->gradient.data_ptr<float>()
                                   : nullptr;
  double* force_mag = spin != nullptr && spin->force_mag.numel()
                          ? spin->force_mag.data_ptr<double>()
                          : nullptr;
  ExplicitTerms extra{};
  if (long_range) {
    extra.count = long_range->atom_energy.size(0);
    extra.energy = long_range->atom_energy.data_ptr<double>();
    if (long_range->force.defined()) {
      extra.force = long_range->force.data_ptr<float>();
    }
    if (long_range->frame_virial.defined()) {
      extra.frame_virial = long_range->frame_virial.data_ptr<double>();
    }
  }
  const auto frames = step.n_node.size(0);
  if (frames == 1) {
    energy = torch::empty({1, 1}, atom_energy.options());
    virial = torch::empty({1, 3, 3}, atom_energy.options());
    const auto launch = [&](auto totals) {
      constexpr int count = decltype(totals)::value;
      auto partial = torch::empty({blocks, count}, energy.options());
      energy_force_epilogue_kernel<count>
          <<<blocks, kEpilogueThreads * count, 0, stream>>>(
              node_count, step.n_node.data_ptr<long>(), force_words, spin_words,
              spin_gradient, step.raw_energy.data_ptr<double>(),
              step.seed.data_ptr<double>(), step.node_virial.data_ptr<float>(),
              extra, force.data_ptr<double>(), force_mag,
              atom_energy.data_ptr<double>(), partial.data_ptr<double>(),
              step.arrivals, energy.data_ptr<double>(),
              virial.data_ptr<double>());
    };
    if (force_words) {
      launch(std::integral_constant<int, kEpilogueTotals>{});
    } else {
      launch(std::integral_constant<int, 1>{});
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  } else {
    if (!force_words) {
      auto values = atom_energy.view({node_count});
      at::mul_out(values, step.raw_energy, step.seed);
      virial = torch::empty({frames, 3, 3}, atom_energy.options());
      if (long_range) {
        atom_energy.narrow(0, 0, extra.count).add_(long_range->atom_energy);
      }
      energy = frame_energy_virial(atom_energy, {}, step.frame_row_ptr).first;
      return;
    }
    energy_force_nodes_kernel<<<blocks, kEpilogueThreads, 0, stream>>>(
        node_count, force_words, spin_words, spin_gradient,
        step.raw_energy.data_ptr<double>(), step.seed.data_ptr<double>(), extra,
        force.data_ptr<double>(), force_mag, atom_energy.data_ptr<double>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    auto totals =
        frame_energy_virial(atom_energy, step.node_virial, step.frame_row_ptr);
    energy = std::move(totals.first);
    virial = totals.second.view({-1, 3, 3});
    if (extra.frame_virial) {
      virial.view({-1, 9}).add_(long_range->frame_virial);
    }
    mark_broken_frames<<<frames, kWarpSize, 0, stream>>>(
        energy.data_ptr<double>(), virial.data_ptr<double>(),
        step.frame_row_ptr.data_ptr<long>(), force.data_ptr<double>(),
        force_mag);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  if (source_virial != nullptr) {
    canonical_source_virial(source_virial->edge_gradient,
                            source_virial->edge_vec, source_virial->row_ptr,
                            source_virial->order, atom_virial_output);
    if (long_range && long_range->atom_virial.defined()) {
      auto virial_slice = atom_virial_output.narrow(0, 0, extra.count);
      virial_slice.add_(long_range->atom_virial.reshape(virial_slice.sizes()));
    }
  }
}

}  // namespace deepmd_dpa4c
