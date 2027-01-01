// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "device/nv/dpa4c/descriptor/moments.cuh"
#include "device/nv/dpa4c/descriptor/scan_schedule.cuh"

namespace deepmd_dpa4c {

// === Native spin block accessors ===
//
// Channel zero of each spin block is the node-local on-site channel, which is
// stored outside the reduced region because it carries no neighborhood
// normalizer. Reading both through one accessor keeps the Gram loops free of
// that distinction.

/// Flat moment coordinate of one entry of the joint degree-one spin block.
///
/// Channel zero holds the on-site moment, followed by Cs isotropic
/// neighbor channels. Orbit mode adds Cs bond-projected channels.
template <int Channels, int Lmax, int SpinMode>
__device__ __forceinline__ int spin_vector_offset(int component, int channel) {
  using P = Profile<Channels, Lmax, SpinMode>;
  if (channel == 0) {
    return P::SpinOnsiteVector + component;
  }
  const int neighbor = channel - 1;
  return neighbor < P::Cs
             ? P::SpinVector + component * P::Cs + neighbor
             : P::SpinBond + component * P::Cs + (neighbor - P::Cs);
}

template <int Channels, int Lmax, int SpinMode>
__device__ __forceinline__ float spin_vector_value(const float* moments,
                                                   int component,
                                                   int channel) {
  return moments[spin_vector_offset<Channels, Lmax, SpinMode>(component,
                                                              channel)];
}

template <int Channels, int Lmax, int SpinMode>
__device__ __forceinline__ float spin_tensor_value(const float* moments,
                                                   int component,
                                                   int channel) {
  using P = Profile<Channels, Lmax, SpinMode>;
  return channel == 0 ? moments[P::SpinOnsiteTensor + component]
                      : moments[P::SpinTensor + component];
}

/// The retained quadrupole Gram entries are (0, 1) and (1, 1).
__device__ __forceinline__ void decode_spin_tensor_pair(int entry,
                                                        int& row,
                                                        int& column) {
  row = entry;
  column = 1;
}

/// Project the Cartesian components of both angular degrees onto their
/// alignment and probe channels. Lanes share the component-channel products
/// of each degree. Each dot product traverses the inputs in channel order.
template <int Channels, int Lmax, int Width>
__device__ __forceinline__ void project_readout(int lane,
                                                const float* matrices,
                                                const float* moments,
                                                float* aligned,
                                                float* probes) {
  using P = Profile<Channels, Lmax, 0>;
  const auto project = [&](const float* input, float* output, int matrix,
                           int components, int inputs, int outputs) {
    for (int index = lane; index < components * outputs; index += Width) {
      const int component = index / outputs;
      const int channel = index % outputs;
      float value = 0.0f;
      for (int k = 0; k < inputs; ++k) {
        value =
            fmaf(input[component * inputs + k],
                 readout_weight<Channels, Lmax>(matrices, matrix, k, channel),
                 value);
      }
      output[index] = value;
    }
  };
  project(moments + P::VectorOffset, aligned,
          matrix_slot(Projection::Alignment, 1), 3, P::C1, P::C1);
  project(moments + P::TensorOffset, aligned + 3 * P::C1,
          matrix_slot(Projection::Alignment, 2), 5, P::C2, P::C2);
  __syncthreads();
  project(aligned, probes, matrix_slot(Projection::Probe, 1), 3, P::C1, P::K1);
  project(aligned + 3 * P::C1, probes + 3 * P::K1,
          matrix_slot(Projection::Probe, 2), 5, P::C2, P::K2);
  __syncthreads();
}

/// Upper-triangular isometric Gram coordinates of one aligned degree.
template <class P, int Components, int Width>
__device__ __forceinline__ void store_gram(const Arguments& args,
                                           long node,
                                           int thread,
                                           const float* aligned,
                                           int base) {
  for (int pair = thread; pair < triangular(Width); pair += P::Threads) {
    int row, column;
    decode_upper_pair(pair, Width, row, column);
    float value = 0.0f;
#pragma unroll
    for (int component = 0; component < Components; ++component) {
      value = fmaf(aligned[component * Width + row],
                   aligned[component * Width + column], value);
    }
    store_descriptor(args.descriptor, args.output_mean, args.output_inv_std,
                     node, P::OutputStride, base + pair,
                     (row == column ? 1.0f : kSqrtTwo) * value);
  }
}

/// The Gram and probe projections both contribute to the aligned moments.
template <class P, int Lmax, int Degree, int Width, int Rank>
__device__ __forceinline__ void gram_gradient(const Arguments& args,
                                              long node,
                                              int lane,
                                              int base,
                                              const float* aligned,
                                              const float* d_probes,
                                              float* d_aligned) {
  constexpr int Components = 2 * Degree + 1;
  for (int channel = lane; channel < Width; channel += P::NodeWidth) {
    float gradient[Components] = {};
    for (int other = 0; other < Width; ++other) {
      const float upstream =
          (channel == other ? 2.0f : kSqrtTwo) *
          load_output_gradient(
              args.descriptor_gradient, args.output_inv_std, node,
              P::OutputStride,
              base + gram_pair_position(channel, other, Width));
#pragma unroll
      for (int component = 0; component < Components; ++component) {
        gradient[component] = fmaf(upstream, aligned[component * Width + other],
                                   gradient[component]);
      }
    }
    for (int probe = 0; probe < Rank; ++probe) {
      const float weight = readout_weight<P::C0, Lmax>(
          args.readout_matrices, matrix_slot(Projection::Probe, Degree, true),
          probe, channel);
#pragma unroll
      for (int component = 0; component < Components; ++component) {
        gradient[component] = fmaf(weight, d_probes[component * Rank + probe],
                                   gradient[component]);
      }
    }
#pragma unroll
    for (int component = 0; component < Components; ++component) {
      d_aligned[component * Width + channel] = gradient[component];
    }
  }
}

// === Forward readout ===

// The invariant readout of the nodes whose moments the edge scan published:
// the degree alignment, the probe projections and every invariant block of
// the descriptor except the two divisors, which the scan emits itself, or
// which the readout copies from ``divisors`` when it is launched apart from
// the scan. One warp owns one node, as in the scan. The readout is a launch of
// its own because the radial table rows that bound the scan are served by L1,
// whose capacity follows the carveout the scan's shared memory selects; the
// readout buffers of a resident node would double that carveout at full
// occupancy.
template <int Channels, int Lmax, int SpinMode>
__global__ __launch_bounds__(kWarpSize) void forward_readout_kernel(
    Arguments args) {
  using P = Profile<Channels, Lmax, SpinMode>;
  const int thread = threadIdx.x;
  const long node = blockIdx.x;
  if (node >= args.node_count) {
    return;
  }
  const int center_type = static_cast<int>(args.atype[args.node_begin + node]);
  __shared__ float moments[P::MomentWidth];
  stage_shared<P::MomentWidth, P::Threads>(
      moments, args.state_out + node * P::StateStride, thread);
  __syncthreads();

  // === Step 1. Align and project the wide degrees ===
  __shared__ float aligned[P::AlignedWidth];
  __shared__ float probes[P::ProbeWidth];
  project_readout<Channels, Lmax, P::Threads>(thread, args.readout_matrices,
                                              moments, aligned, probes);

  // === Step 2. Emit the invariant blocks ===
  if (args.divisors != nullptr && thread < 2) {
    args.descriptor[node * P::OutputStride + P::OutputDivisor + thread] =
        args.divisors[node * 2 + thread];
  }
  if constexpr (P::OutputStride > P::OutputWidth) {
    if (thread < P::OutputStride - P::OutputWidth) {
      args.descriptor[node * P::OutputStride + P::OutputWidth + thread] = 0.0f;
    }
  }
  for (int channel = thread; channel < Channels; channel += P::Threads) {
    store_descriptor(args.descriptor, args.output_mean, args.output_inv_std,
                     node, P::OutputStride, P::OutputScalar + channel,
                     moments[P::ScalarOffset + channel]);
    store_descriptor(
        args.descriptor, args.output_mean, args.output_inv_std, node,
        P::OutputStride, P::OutputType + channel,
        __ldg(args.type_embedding + static_cast<long>(center_type) * Channels +
              channel));
  }

  store_gram<P, 3, P::C1>(args, node, thread, aligned, P::OutputGram1);
  store_gram<P, 5, P::C2>(args, node, thread, aligned + 3 * P::C1,
                          P::OutputGram2);
  if constexpr (Lmax >= 3) {
    if (thread < Lmax - 2) {
      const int offset = P::HighOffset + (thread == 0 ? 0 : P::High3);
      const int count = 2 * (3 + thread) + 1;
      float value = 0.0f;
      for (int component = 0; component < count; ++component) {
        const float moment = moments[offset + component];
        value = fmaf(moment, moment, value);
      }
      store_descriptor(args.descriptor, args.output_mean, args.output_inv_std,
                       node, P::OutputStride, P::OutputGram3 + thread, value);
    }
  }

  for (int output = thread; output < P::Bis112; output += P::Threads) {
    const int tensor_index = output % P::K2;
    int first, second;
    decode_upper_pair(output / P::K2, P::K1, first, second);
    float packed[5];
    float left[3];
    float right[3];
#pragma unroll
    for (int component = 0; component < 5; ++component) {
      packed[component] = probes[3 * P::K1 + component * P::K2 + tensor_index];
    }
#pragma unroll
    for (int component = 0; component < 3; ++component) {
      left[component] = probes[component * P::K1 + first];
      right[component] = probes[component * P::K1 + second];
    }
    float product[3];
    matrix_vector(packed_to_stf(packed), right, product);
    const float value =
        -kInvSqrtFive *
        (left[0] * product[0] + left[1] * product[1] + left[2] * product[2]);
    store_descriptor(args.descriptor, args.output_mean, args.output_inv_std,
                     node, P::OutputStride, P::OutputBis112 + output,
                     (first == second ? 1.0f : kSqrtTwo) * value);
  }

  if (thread < P::Bis222) {
    constexpr int entries[4][3] = {{0, 0, 0}, {0, 0, 1}, {0, 1, 1}, {1, 1, 1}};
    constexpr float scales[4] = {1.0f, kSqrtThree, kSqrtThree, 1.0f};
    Matrix3 matrices[3];
#pragma unroll
    for (int axis = 0; axis < 3; ++axis) {
      float packed[5];
#pragma unroll
      for (int component = 0; component < 5; ++component) {
        packed[component] =
            probes[3 * P::K1 + component * P::K2 + entries[thread][axis]];
      }
      matrices[axis] = packed_to_stf(packed);
    }
    const float value =
        kBis222Scale *
        matrix_trace(matrix_product(matrix_product(matrices[0], matrices[1]),
                                    matrices[2]));
    store_descriptor(args.descriptor, args.output_mean, args.output_inv_std,
                     node, P::OutputStride, P::OutputBis222 + thread,
                     scales[thread] * value);
  }

  if constexpr (Lmax >= 3) {
    // The terms of one output are dealt to the lanes of the warp, and one
    // reduction per output completes it.
    for (int record = 0; record < args.coupling_count; ++record) {
      const auto [degrees, nonzero_begin, nonzero_count, probe_begin,
                  probe_count, coordinate] =
          coupling_record(args.coupling_meta, record);
      for (int output = 0; output < probe_count; ++output) {
        const Triple indices =
            decode_triple(__ldg(args.coupling_entry + probe_begin + output));
        float value = 0.0f;
        for (int term = thread; term < nonzero_count; term += P::Threads) {
          const Triple component =
              decode_triple(__ldg(args.coupling_entry + nonzero_begin + term));
          const float weight =
              __ldg(args.coupling_value + nonzero_begin + term);
          const float first =
              probe_value<Channels, Lmax>(probes, moments, degrees[0],
                                          component.index[0], indices.index[0]);
          const float second =
              probe_value<Channels, Lmax>(probes, moments, degrees[1],
                                          component.index[1], indices.index[1]);
          const float third =
              probe_value<Channels, Lmax>(probes, moments, degrees[2],
                                          component.index[2], indices.index[2]);
          value = fmaf(weight * first * second, third, value);
        }
        value = warp_sum(value);
        if (thread == 0) {
          store_descriptor(
              args.descriptor, args.output_mean, args.output_inv_std, node,
              P::OutputStride, coordinate + output,
              value * __ldg(args.coupling_value + probe_begin + output));
        }
      }
    }
  }

  for (int output = thread; output < P::Quartic; output += P::Threads) {
    const int vector_index = output % P::K1;
    const int tensor_index = output / P::K1;
    float packed[5];
    float value[3];
#pragma unroll
    for (int component = 0; component < 5; ++component) {
      packed[component] = probes[3 * P::K1 + component * P::K2 + tensor_index];
    }
#pragma unroll
    for (int component = 0; component < 3; ++component) {
      value[component] = probes[component * P::K1 + vector_index];
    }
    float product[3];
    matrix_vector(packed_to_stf(packed), value, product);
    store_descriptor(args.descriptor, args.output_mean, args.output_inv_std,
                     node, P::OutputStride, P::OutputQuartic + output,
                     product[0] * product[0] + product[1] * product[1] +
                         product[2] * product[2]);
  }

  // === Step 3. Emit the spin invariants of even spin order ===
  if constexpr (SpinMode) {
    for (int pair = thread; pair < P::SpinGramVector; pair += P::Threads) {
      int row, column;
      decode_upper_pair(pair, P::SpinVectorWidth, row, column);
      float value = 0.0f;
#pragma unroll
      for (int component = 0; component < 3; ++component) {
        value = fmaf(spin_vector_value<Channels, Lmax, SpinMode>(
                         moments, component, row),
                     spin_vector_value<Channels, Lmax, SpinMode>(
                         moments, component, column),
                     value);
      }
      store_descriptor(args.descriptor, args.output_mean, args.output_inv_std,
                       node, P::OutputStride, P::OutputSpinGramVector + pair,
                       (row == column ? 1.0f : kSqrtTwo) * value);
    }
    if (thread < P::SpinGramTensor) {
      int row, column;
      decode_spin_tensor_pair(thread, row, column);
      float value = 0.0f;
#pragma unroll
      for (int component = 0; component < 5; ++component) {
        value = fmaf(spin_tensor_value<Channels, Lmax, SpinMode>(
                         moments, component, row),
                     spin_tensor_value<Channels, Lmax, SpinMode>(
                         moments, component, column),
                     value);
      }
      store_descriptor(args.descriptor, args.output_mean, args.output_inv_std,
                       node, P::OutputStride, P::OutputSpinGramTensor + thread,
                       (row == column ? 1.0f : kSqrtTwo) * value);
    }
    // Cross Gram against the unaligned geometric degree-two moments. Both
    // factors have even spin order, and with a unit direction the on-site row
    // evaluates to the single-ion anisotropy sum over neighbours.
    for (int output = thread; output < P::SpinCross; output += P::Threads) {
      const int probe = output / P::C2;
      const int channel = output % P::C2;
      float value = 0.0f;
#pragma unroll
      for (int component = 0; component < 5; ++component) {
        value =
            fmaf(spin_tensor_value<Channels, Lmax, SpinMode>(moments, component,
                                                             probe),
                 moments[P::TensorOffset + component * P::C2 + channel], value);
      }
      store_descriptor(args.descriptor, args.output_mean, args.output_inv_std,
                       node, P::OutputStride, P::OutputSpinCross + output,
                       value);
    }
    for (int channel = thread; channel < P::Cs; channel += P::Threads) {
      store_descriptor(args.descriptor, args.output_mean, args.output_inv_std,
                       node, P::OutputStride, P::OutputSpinMagnitude + channel,
                       moments[P::SpinMagnitude + channel]);
      store_descriptor(args.descriptor, args.output_mean, args.output_inv_std,
                       node, P::OutputStride,
                       P::OutputSpinCoordination + channel,
                       moments[P::SpinCoordination + channel]);
    }
  }
}

// === Node readout backward ===

// The four symmetric 222 outputs are
//   k * {tr(Q0^3), sqrt(3) tr(Q0^2 Q1), sqrt(3) tr(Q0 Q1^2), tr(Q1^3)}.
// Their gradients need only Q0^2, Q1^2, and the symmetrized Q0 Q1 product, so
// evaluating this closed form inside the node backward avoids a second probe
// projection and the associated global gradient checkpoint.
template <int Channels, int Lmax, int SpinMode>
__device__ __forceinline__ void add_bis222_probe_gradient(
    int lane,
    long node,
    const Arguments& args,
    const float* __restrict__ probes,
    float (&d_tensor)[5]) {
  using P = Profile<Channels, Lmax, SpinMode>;
  float packed_0[5];
  float packed_1[5];
#pragma unroll
  for (int component = 0; component < 5; ++component) {
    packed_0[component] = probes[component * P::K2 + 0];
    packed_1[component] = probes[component * P::K2 + 1];
  }
  const Matrix3 matrix_0 = packed_to_stf(packed_0);
  const Matrix3 matrix_1 = packed_to_stf(packed_1);
  const float gradient_000 =
      kBis222Scale * load_output_gradient(args.descriptor_gradient,
                                          args.output_inv_std, node,
                                          P::OutputStride, P::OutputBis222 + 0);
  const float gradient_001 =
      kBis222Scale * kSqrtThree *
      load_output_gradient(args.descriptor_gradient, args.output_inv_std, node,
                           P::OutputStride, P::OutputBis222 + 1);
  const float gradient_011 =
      kBis222Scale * kSqrtThree *
      load_output_gradient(args.descriptor_gradient, args.output_inv_std, node,
                           P::OutputStride, P::OutputBis222 + 2);
  const float gradient_111 =
      kBis222Scale * load_output_gradient(args.descriptor_gradient,
                                          args.output_inv_std, node,
                                          P::OutputStride, P::OutputBis222 + 3);

  Matrix3 matrix_gradient{};
#pragma unroll
  for (int row = 0; row < 3; ++row) {
#pragma unroll
    for (int column = 0; column < 3; ++column) {
      float product_00 = 0.0f;
      float product_11 = 0.0f;
      float product_01 = 0.0f;
      float product_10 = 0.0f;
#pragma unroll
      for (int inner = 0; inner < 3; ++inner) {
        product_00 = fmaf(matrix_0.value[row][inner],
                          matrix_0.value[inner][column], product_00);
        product_11 = fmaf(matrix_1.value[row][inner],
                          matrix_1.value[inner][column], product_11);
        product_01 = fmaf(matrix_0.value[row][inner],
                          matrix_1.value[inner][column], product_01);
        product_10 = fmaf(matrix_1.value[row][inner],
                          matrix_0.value[inner][column], product_10);
      }
      matrix_gradient.value[row][column] =
          lane == 0 ? 3.0f * gradient_000 * product_00 +
                          gradient_001 * (product_01 + product_10) +
                          gradient_011 * product_11
                    : gradient_001 * product_00 +
                          gradient_011 * (product_01 + product_10) +
                          3.0f * gradient_111 * product_11;
    }
  }
  float packed_gradient[5];
  matrix_gradient_to_packed(matrix_gradient, packed_gradient);
#pragma unroll
  for (int component = 0; component < 5; ++component) {
    d_tensor[component] += packed_gradient[component];
  }
}

// Index of one coupling operand among the targets of the coupling VJP: the
// probe layout for degrees one and two, followed by the single-channel high
// degrees in the order of the moment layout.
template <int Channels, int Lmax, int SpinMode>
__device__ __forceinline__ int coupling_target(int degree,
                                               int component,
                                               int rank_index) {
  using P = Profile<Channels, Lmax, SpinMode>;
  if (degree == 1) {
    return component * P::K1 + rank_index;
  }
  if (degree == 2) {
    return 3 * P::K1 + component * P::K2 + rank_index;
  }
  return P::ProbeWidth + (degree == 3 ? 0 : P::High3) + component;
}

// VJP of every sparse coupling of one node, evaluated by the lanes of its node
// group together. Each (output, term) pair of a record contributes to the
// three operands it reads, and the pairs are dealt to the lanes in a fixed
// order. Every lane accumulates into a private shared-memory row indexed by
// `coupling_target`, and the rows are folded in lane order into `total`, so
// the result is deterministic while no lane walks more than its share of the
// pairs. Equal degrees occupy several operand slots of one record and receive
// one contribution per slot.
template <int Channels, int Lmax, int SpinMode, int NodeLanes>
__device__ __forceinline__ void coupling_gradient(
    int lane,
    long node,
    const Arguments& args,
    const float* __restrict__ probes,
    const float* __restrict__ moments,
    float* __restrict__ rows,
    float* __restrict__ total) {
  using P = Profile<Channels, Lmax, SpinMode, NodeLanes>;
  constexpr int Width = P::NodeWidth;
  constexpr int Targets = P::ProbeWidth + P::HighCount;
  float* row = rows + lane * Targets;
#pragma unroll
  for (int target = 0; target < Targets; ++target) {
    row[target] = 0.0f;
  }
  for (int record = 0; record < args.coupling_count; ++record) {
    const auto [degrees, nonzero_begin, nonzero_count, probe_begin, probe_count,
                coordinate] = coupling_record(args.coupling_meta, record);
    const int pairs = probe_count * nonzero_count;
    if (pairs == 0) {
      continue;
    }
    int output = lane / nonzero_count;
    int term = lane - output * nonzero_count;
    for (int pair = lane; pair < pairs; pair += Width) {
      const Triple indices =
          decode_triple(__ldg(args.coupling_entry + probe_begin + output));
      const Triple component =
          decode_triple(__ldg(args.coupling_entry + nonzero_begin + term));
      const float weight =
          __ldg(args.coupling_value + probe_begin + output) *
          __ldg(args.coupling_value + nonzero_begin + term) *
          load_output_gradient(args.descriptor_gradient, args.output_inv_std,
                               node, P::OutputStride, coordinate + output);
      float operand[3];
#pragma unroll
      for (int slot = 0; slot < 3; ++slot) {
        operand[slot] = probe_value<Channels, Lmax>(
            probes, moments, degrees[slot], component.index[slot],
            indices.index[slot]);
      }
#pragma unroll
      for (int slot = 0; slot < 3; ++slot) {
        row[coupling_target<Channels, Lmax, SpinMode>(
            degrees[slot], component.index[slot], indices.index[slot])] +=
            weight * operand[(slot + 1) % 3] * operand[(slot + 2) % 3];
      }
      term += Width;
      while (term >= nonzero_count) {
        term -= nonzero_count;
        ++output;
      }
    }
  }
  __syncthreads();
  for (int target = lane; target < Targets; target += Width) {
    float sum = 0.0f;
    for (int source = 0; source < Width; ++source) {
      sum += rows[source * Targets + target];
    }
    total[target] = sum;
  }
  __syncthreads();
}

// A warp processes one node per lane group. Inactive groups reuse the last
// valid node to reach every barrier and suppress their stores.
template <int Channels, int Lmax, int SpinMode, int NodeLanes>
__global__ __launch_bounds__(
    Profile<Channels, Lmax, SpinMode, NodeLanes>::Threads,
    2) void node_backward_kernel(Arguments args) {
  using P = Profile<Channels, Lmax, SpinMode, NodeLanes>;
  const int thread = threadIdx.x;
  const int group = thread / P::NodeWidth;
  const int lane = thread & (P::NodeWidth - 1);
  const long candidate = static_cast<long>(blockIdx.x) * P::NodeGroups + group;
  const bool active = candidate < args.node_count;
  const long node = active ? candidate : args.node_count - 1;
  const long state_offset = node * P::StateStride;
  if constexpr (Lmax >= 3) {
    // The stages below read the descriptor cotangent of the node many times,
    // mostly from loops whose loads feed the arithmetic of the same
    // iteration, so the first touch of each of its lines would otherwise wait
    // for the one before it. Degrees three and four hold a shared-memory
    // footprint that leaves few warps per multiprocessor to hide those waits,
    // so the node's lines are requested up front. The output scale and the
    // readout matrices are shared by every node and stay cached after the
    // first warp has read them.
    prefetch_lines<CacheLevel::L1>(
        args.descriptor_gradient + node * P::OutputStride, P::OutputWidth, lane,
        P::NodeWidth);
  }

  __shared__ float moments_storage[P::NodeGroups * P::MomentWidth];
  float* moments = moments_storage + group * P::MomentWidth;
  stage_shared<P::MomentWidth, P::NodeWidth>(moments, args.state + state_offset,
                                             lane);
  const float scalar_norm = __ldg(args.state + state_offset + P::MomentWidth);
  const float angular_norm =
      __ldg(args.state + state_offset + P::MomentWidth + 1);
  __syncthreads();

  __shared__ float aligned_storage[P::NodeGroups * P::AlignedWidth];
  float* aligned = aligned_storage + group * P::AlignedWidth;
  __shared__ float probes_storage[P::NodeGroups * P::ProbeWidth];
  float* probes = probes_storage + group * P::ProbeWidth;
  project_readout<Channels, Lmax, P::NodeWidth>(lane, args.readout_matrices,
                                                moments, aligned, probes);

  // Sparse-coupling VJP of the node, one private accumulation row per lane
  // and the folded total per node group.
  constexpr int CouplingTargets = P::ProbeWidth + P::HighCount;
  constexpr int PrivateCouplingWidth =
      Lmax >= 3 ? P::NodeWidth * CouplingTargets : 0;
  constexpr int ScratchWidth = PrivateCouplingWidth > P::MomentWidth
                                   ? PrivateCouplingWidth
                                   : P::MomentWidth;
  __shared__ float scratch[P::NodeGroups * ScratchWidth];
  float* node_scratch = scratch + group * ScratchWidth;
  __shared__ float
      coupling_storage[Lmax >= 3 ? P::NodeGroups * CouplingTargets : 1];
  float* coupling = nullptr;
  if constexpr (Lmax >= 3) {
    coupling = coupling_storage + group * CouplingTargets;
    coupling_gradient<Channels, Lmax, SpinMode, NodeLanes>(
        lane, node, args, probes, moments, node_scratch, coupling);
  }

  __shared__ float d_probes_storage[P::NodeGroups * P::ProbeWidth];
  float* d_probes = d_probes_storage + group * P::ProbeWidth;
  if (lane < P::K1) {
    float d_vector[3] = {};
    for (int output = 0; output < P::Bis112; ++output) {
      const int tensor_index = output % P::K2;
      int first, second;
      decode_upper_pair(output / P::K2, P::K1, first, second);
      if (lane != first && lane != second) {
        continue;
      }
      float packed[5];
      float other[3];
#pragma unroll
      for (int component = 0; component < 5; ++component) {
        packed[component] =
            probes[3 * P::K1 + component * P::K2 + tensor_index];
      }
      const int other_index = lane == first ? second : first;
#pragma unroll
      for (int component = 0; component < 3; ++component) {
        other[component] = probes[component * P::K1 + other_index];
      }
      const float gradient =
          -kInvSqrtFive * (first == second ? 2.0f : kSqrtTwo) *
          load_output_gradient(args.descriptor_gradient, args.output_inv_std,
                               node, P::OutputStride, P::OutputBis112 + output);
      float product[3];
      matrix_vector(packed_to_stf(packed), other, product);
#pragma unroll
      for (int component = 0; component < 3; ++component) {
        d_vector[component] =
            fmaf(gradient, product[component], d_vector[component]);
      }
    }
    for (int tensor_index = 0; tensor_index < P::K2; ++tensor_index) {
      const float gradient = load_output_gradient(
          args.descriptor_gradient, args.output_inv_std, node, P::OutputStride,
          P::OutputQuartic + tensor_index * P::K1 + lane);
      float packed[5];
      float value[3];
#pragma unroll
      for (int component = 0; component < 5; ++component) {
        packed[component] =
            probes[3 * P::K1 + component * P::K2 + tensor_index];
      }
#pragma unroll
      for (int component = 0; component < 3; ++component) {
        value[component] = probes[component * P::K1 + lane];
      }
      const Matrix3 matrix = packed_to_stf(packed);
      float first[3];
      float second[3];
      matrix_vector(matrix, value, first);
      matrix_vector(matrix, first, second);
#pragma unroll
      for (int component = 0; component < 3; ++component) {
        d_vector[component] =
            fmaf(2.0f * gradient, second[component], d_vector[component]);
      }
    }
    if constexpr (Lmax >= 3) {
#pragma unroll
      for (int component = 0; component < 3; ++component) {
        d_vector[component] += coupling[component * P::K1 + lane];
      }
    }
#pragma unroll
    for (int component = 0; component < 3; ++component) {
      d_probes[component * P::K1 + lane] = d_vector[component];
    }
  }

  if (lane < P::K2) {
    float d_tensor[5] = {};
    add_bis222_probe_gradient<Channels, Lmax, SpinMode>(
        lane, node, args, probes + 3 * P::K1, d_tensor);
    for (int output = lane; output < P::Bis112; output += P::K2) {
      int first, second;
      decode_upper_pair(output / P::K2, P::K1, first, second);
      float left[3];
      float right[3];
#pragma unroll
      for (int component = 0; component < 3; ++component) {
        left[component] = probes[component * P::K1 + first];
        right[component] = probes[component * P::K1 + second];
      }
      const float gradient =
          -kInvSqrtFive * (first == second ? 1.0f : kSqrtTwo) *
          load_output_gradient(args.descriptor_gradient, args.output_inv_std,
                               node, P::OutputStride, P::OutputBis112 + output);
      Matrix3 matrix{};
#pragma unroll
      for (int row = 0; row < 3; ++row) {
#pragma unroll
        for (int column = 0; column < 3; ++column) {
          matrix.value[row][column] = gradient * left[row] * right[column];
        }
      }
      float packed_gradient[5];
      matrix_gradient_to_packed(matrix, packed_gradient);
#pragma unroll
      for (int component = 0; component < 5; ++component) {
        d_tensor[component] += packed_gradient[component];
      }
    }
    for (int vector_index = 0; vector_index < P::K1; ++vector_index) {
      const float gradient = load_output_gradient(
          args.descriptor_gradient, args.output_inv_std, node, P::OutputStride,
          P::OutputQuartic + lane * P::K1 + vector_index);
      float packed[5];
      float value[3];
#pragma unroll
      for (int component = 0; component < 5; ++component) {
        packed[component] = probes[3 * P::K1 + component * P::K2 + lane];
      }
#pragma unroll
      for (int component = 0; component < 3; ++component) {
        value[component] = probes[component * P::K1 + vector_index];
      }
      float product[3];
      matrix_vector(packed_to_stf(packed), value, product);
      Matrix3 matrix{};
#pragma unroll
      for (int row = 0; row < 3; ++row) {
#pragma unroll
        for (int column = 0; column < 3; ++column) {
          matrix.value[row][column] =
              2.0f * gradient * product[row] * value[column];
        }
      }
      float packed_gradient[5];
      matrix_gradient_to_packed(matrix, packed_gradient);
#pragma unroll
      for (int component = 0; component < 5; ++component) {
        d_tensor[component] += packed_gradient[component];
      }
    }
    if constexpr (Lmax >= 3) {
#pragma unroll
      for (int component = 0; component < 5; ++component) {
        d_tensor[component] += coupling[3 * P::K1 + component * P::K2 + lane];
      }
    }
#pragma unroll
    for (int component = 0; component < 5; ++component) {
      d_probes[3 * P::K1 + component * P::K2 + lane] = d_tensor[component];
    }
  }
  __syncthreads();

  __shared__ float d_aligned_storage[P::NodeGroups * P::AlignedWidth];
  float* d_aligned = d_aligned_storage + group * P::AlignedWidth;
  gram_gradient<P, Lmax, 1, P::C1, P::K1>(args, node, lane, P::OutputGram1,
                                          aligned, d_probes, d_aligned);
  gram_gradient<P, Lmax, 2, P::C2, P::K2>(
      args, node, lane, P::OutputGram2, aligned + 3 * P::C1,
      d_probes + 3 * P::K1, d_aligned + 3 * P::C1);
  __syncthreads();

  // The barrier in coupling_gradient ends the lifetime of the private
  // rows. Only the folded totals are needed by the moment VJP.
  float* d_moments = node_scratch;
  for (int channel = lane; channel < Channels; channel += P::NodeWidth) {
    d_moments[P::ScalarOffset + channel] =
        load_output_gradient(args.descriptor_gradient, args.output_inv_std,
                             node, P::OutputStride, P::OutputScalar + channel);
  }
  for (int channel = lane; channel < P::C1; channel += P::NodeWidth) {
#pragma unroll
    for (int component = 0; component < 3; ++component) {
      float value = 0.0f;
      for (int output = 0; output < P::C1; ++output) {
        value = fmaf(
            d_aligned[component * P::C1 + output],
            readout_weight<Channels, Lmax>(
                args.readout_matrices,
                matrix_slot(Projection::Alignment, 1, true), output, channel),
            value);
      }
      d_moments[P::VectorOffset + component * P::C1 + channel] = value;
    }
  }
  if (lane < P::C2) {
    // The spin cross Gram contracts the spin quadrupoles against the
    // unaligned degree-two moments, so its cotangent joins this channel here
    // rather than passing through the alignment transpose above.
    float cross[P::HasOrbit ? 2 : 1];
    if constexpr (P::HasOrbit) {
#pragma unroll
      for (int probe = 0; probe < 2; ++probe) {
        cross[probe] = load_output_gradient(
            args.descriptor_gradient, args.output_inv_std, node,
            P::OutputStride, P::OutputSpinCross + probe * P::C2 + lane);
      }
    }
#pragma unroll
    for (int component = 0; component < 5; ++component) {
      float value = 0.0f;
      for (int output = 0; output < P::C2; ++output) {
        value =
            fmaf(d_aligned[3 * P::C1 + component * P::C2 + output],
                 readout_weight<Channels, Lmax>(
                     args.readout_matrices,
                     matrix_slot(Projection::Alignment, 2, true), output, lane),
                 value);
      }
      if constexpr (P::HasOrbit) {
#pragma unroll
        for (int probe = 0; probe < 2; ++probe) {
          value = fmaf(cross[probe],
                       spin_tensor_value<Channels, Lmax, SpinMode>(
                           moments, component, probe),
                       value);
        }
      }
      d_moments[P::TensorOffset + component * P::C2 + lane] = value;
    }
  }
  if constexpr (Lmax >= 3) {
    if (lane < Lmax - 2) {
      const int degree = 3 + lane;
      const int offset = P::HighOffset + (lane == 0 ? 0 : P::High3);
      const int count = 2 * degree + 1;
      const float gram =
          2.0f * load_output_gradient(args.descriptor_gradient,
                                      args.output_inv_std, node,
                                      P::OutputStride, P::OutputGram3 + lane);
      const float* high_coupling =
          coupling + P::ProbeWidth + (lane == 0 ? 0 : P::High3);
      for (int component = 0; component < count; ++component) {
        d_moments[offset + component] =
            fmaf(gram, moments[offset + component], high_coupling[component]);
      }
    }
  }

  // === Spin readout VJP and on-site magnetic gradient ===
  if constexpr (SpinMode) {
    float onsite_vector[3] = {0.0f, 0.0f, 0.0f};
    float onsite_tensor[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int channel = lane; channel < P::SpinVectorWidth;
         channel += P::NodeWidth) {
      float gradient[3] = {0.0f, 0.0f, 0.0f};
      for (int other = 0; other < P::SpinVectorWidth; ++other) {
        const float upstream =
            (channel == other ? 2.0f : kSqrtTwo) *
            load_output_gradient(
                args.descriptor_gradient, args.output_inv_std, node,
                P::OutputStride,
                P::OutputSpinGramVector +
                    gram_pair_position(channel, other, P::SpinVectorWidth));
#pragma unroll
        for (int component = 0; component < 3; ++component) {
          gradient[component] =
              fmaf(upstream,
                   spin_vector_value<Channels, Lmax, SpinMode>(
                       moments, component, other),
                   gradient[component]);
        }
      }
#pragma unroll
      for (int component = 0; component < 3; ++component) {
        if (channel == 0) {
          // The on-site family carries no normalizer, so its cotangent leaves
          // through the magnetic gradient below and must not reach the edge
          // scan or the mass VJP.
          onsite_vector[component] = gradient[component];
          d_moments[P::SpinOnsiteVector + component] = 0.0f;
        } else {
          const int coordinate =
              spin_vector_offset<Channels, Lmax, SpinMode>(component, channel);
          d_moments[coordinate] = gradient[component];
        }
      }
    }
    if (lane < 2) {
      float gradient[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      for (int entry = 0; entry < P::SpinGramTensor; ++entry) {
        int row, column;
        decode_spin_tensor_pair(entry, row, column);
        if (lane != row && lane != column) {
          continue;
        }
        const int other = lane == row ? column : row;
        const float upstream =
            (row == column ? 2.0f : kSqrtTwo) *
            load_output_gradient(args.descriptor_gradient, args.output_inv_std,
                                 node, P::OutputStride,
                                 P::OutputSpinGramTensor + entry);
#pragma unroll
        for (int component = 0; component < 5; ++component) {
          gradient[component] =
              fmaf(upstream,
                   spin_tensor_value<Channels, Lmax, SpinMode>(
                       moments, component, other),
                   gradient[component]);
        }
      }
      for (int channel = 0; channel < (P::HasOrbit ? P::C2 : 0); ++channel) {
        const float upstream = load_output_gradient(
            args.descriptor_gradient, args.output_inv_std, node,
            P::OutputStride, P::OutputSpinCross + lane * P::C2 + channel);
#pragma unroll
        for (int component = 0; component < 5; ++component) {
          gradient[component] = fmaf(
              upstream, moments[P::TensorOffset + component * P::C2 + channel],
              gradient[component]);
        }
      }
      if (lane == 0) {
#pragma unroll
        for (int component = 0; component < 5; ++component) {
          onsite_tensor[component] = gradient[component];
          d_moments[P::SpinOnsiteTensor + component] = 0.0f;
        }
      } else {
#pragma unroll
        for (int component = 0; component < 5; ++component) {
          d_moments[P::SpinTensor + component] = gradient[component];
        }
      }
    }
    for (int channel = lane; channel < P::Cs; channel += P::NodeWidth) {
      d_moments[P::SpinMagnitude + channel] = load_output_gradient(
          args.descriptor_gradient, args.output_inv_std, node, P::OutputStride,
          P::OutputSpinMagnitude + channel);
      d_moments[P::SpinCoordination + channel] = load_output_gradient(
          args.descriptor_gradient, args.output_inv_std, node, P::OutputStride,
          P::OutputSpinCoordination + channel);
    }
    // Lane zero owns both on-site cotangents, so the magnetic gradient of the
    // centre closes here without a shuffle.
    if (active && lane == 0) {
      const int center_type =
          static_cast<int>(args.atype[args.node_begin + node]);
      const SpinTypeWeights weights =
          load_spin_type(args.spin_type, center_type);
      float center_spin[3];
      load_conditioned_spin(args.spin, weights.scale, args.node_begin + node,
                            center_spin);
      float quadrupole[3];
      spin_quadrupole_vjp(onsite_tensor, 1.0f, center_spin, quadrupole);
#pragma unroll
      for (int component = 0; component < 3; ++component) {
        args.spin_gradient[node * 3 + component] =
            weights.scale * fmaf(weights.quadrupole, quadrupole[component],
                                 weights.vector * onsite_vector[component]);
      }
    }
  }
  __syncthreads();

  // === Normalizer VJPs ===
  // The scalar and non-scalar blocks carry independent envelope masses, so
  // each contributes its own smooth normalizer cotangent.
  float scalar_dot = 0.0f;
  float angular_dot = 0.0f;
  for (int coordinate = lane; coordinate < P::MomentWidth;
       coordinate += P::NodeWidth) {
    const float product = d_moments[coordinate] * moments[coordinate];
    if (coordinate < Channels) {
      scalar_dot += product;
    } else {
      angular_dot += product;
    }
  }
  const unsigned node_mask = subwarp_mask<P::NodeWidth>(group * P::NodeWidth);
  scalar_dot = subwarp_sum<P::NodeWidth>(scalar_dot, node_mask);
  angular_dot = subwarp_sum<P::NodeWidth>(angular_dot, node_mask);
  // Each mass reaches the output twice: through the moments it normalizes,
  // whose cotangent carries the factor -n^2/2, and through its own divisor
  // sqrt(mass + floor), whose derivative is n/2.
  const float scalar_mass_gradient =
      0.5f * scalar_norm *
      (load_output_gradient(args.descriptor_gradient, args.output_inv_std, node,
                            P::OutputStride, P::OutputDivisor + 0) -
       scalar_dot * scalar_norm);
  const float angular_mass_gradient =
      0.5f * angular_norm *
      (load_output_gradient(args.descriptor_gradient, args.output_inv_std, node,
                            P::OutputStride, P::OutputDivisor + 1) -
       angular_dot * angular_norm);
  for (int coordinate = lane; coordinate < P::MomentWidth;
       coordinate += P::NodeWidth) {
    const float value = d_moments[coordinate] *
                        (coordinate < Channels ? scalar_norm : angular_norm);
    if (active) {
      args.moment_gradient[node * P::StateStride + coordinate] = value;
    }
  }
  if (active && lane == 0) {
    args.moment_gradient[node * P::StateStride + P::MomentWidth] =
        scalar_mass_gradient;
    args.moment_gradient[node * P::StateStride + P::MomentWidth + 1] =
        angular_mass_gradient;
  }
  // Further blocks add key and carried gradients over the full aligned row.
  for (int column = P::StateWidth + lane; active && column < P::StateStride;
       column += P::NodeWidth) {
    args.moment_gradient[state_offset + column] = 0.0f;
  }
}

template <int Channels, int Lmax, int SpinMode>
struct NodeLauncher {
  static void readout(const Arguments& args, cudaStream_t stream) {
    using P = Profile<Channels, Lmax, SpinMode>;
    forward_readout_kernel<Channels, Lmax, SpinMode>
        <<<static_cast<int>(args.node_count), P::Threads, 0, stream>>>(args);
  }

  // Wider groups reduce shared memory at the cost of repeated loads. Use
  // them only if residency increases and narrow groups occupy less than
  // one quarter of the SM's warp capacity.
  static bool prefer_wide_nodes() {
    static DeviceMemo preferences;
    return preferences.get([](int device) {
      using Narrow = Profile<Channels, Lmax, SpinMode, kNodeLanesNarrow>;
      using Wide = Profile<Channels, Lmax, SpinMode, kNodeLanesWide>;
      int narrow_blocks = 0;
      int wide_blocks = 0;
      check_query(
          cudaOccupancyMaxActiveBlocksPerMultiprocessor(
              &narrow_blocks,
              node_backward_kernel<Channels, Lmax, SpinMode, kNodeLanesNarrow>,
              Narrow::Threads, 0),
          "the occupancy query of the node backward");
      check_query(
          cudaOccupancyMaxActiveBlocksPerMultiprocessor(
              &wide_blocks,
              node_backward_kernel<Channels, Lmax, SpinMode, kNodeLanesWide>,
              Wide::Threads, 0),
          "the occupancy query of the node backward");
      int threads_per_sm = 0;
      check_query(
          cudaDeviceGetAttribute(
              &threads_per_sm, cudaDevAttrMaxThreadsPerMultiProcessor, device),
          "the thread capacity of a multiprocessor");
      const int warps_per_sm = threads_per_sm / kWarpSize;
      const int narrow_warps = narrow_blocks * (Narrow::Threads / kWarpSize);
      return static_cast<long>(wide_blocks > narrow_blocks &&
                               narrow_warps * 4 < warps_per_sm);
    }) != 0;
  }

  template <int NodeLanes>
  static void launch_node_backward(const Arguments& args, cudaStream_t stream) {
    using NodeProfile = Profile<Channels, Lmax, SpinMode, NodeLanes>;
    const int node_blocks =
        static_cast<int>((args.node_count + NodeProfile::NodeGroups - 1) /
                         NodeProfile::NodeGroups);
    node_backward_kernel<Channels, Lmax, SpinMode, NodeLanes>
        <<<node_blocks, NodeProfile::Threads, 0, stream>>>(args);
  }

  /// The readout VJP of every node of the launch into its moment gradient.
  static void backward(const Arguments& args, cudaStream_t stream) {
    if (prefer_wide_nodes()) {
      launch_node_backward<kNodeLanesWide>(args, stream);
    } else {
      launch_node_backward<kNodeLanesNarrow>(args, stream);
    }
  }
};

}  // namespace deepmd_dpa4c
