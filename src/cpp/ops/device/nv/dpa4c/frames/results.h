// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cuda_runtime.h>
#include <torch/types.h>

#include "device/nv/long_range/field/response.h"

namespace deepmd_dpa4c {

// Threads of one block of the prologue and of the per-node results of a
// batch, and the logical threads whose nodes one block of the single-frame
// epilogue reduces. The epilogue reduces its totals in double precision,
// which most devices without a data-centre FP64 rate execute at a small
// fraction of the single-precision rate, so its node slices are kept to two
// warps and spread over as many multiprocessors as the node count allows.
constexpr int kEpilogueThreads = 64;
// Blocks of the epilogue reduction. The count follows the node count alone,
// so the summation order, and with it every rounding, is the same on every
// device.
constexpr long kEpilogueBlocks = 512;

inline int epilogue_blocks(long node_count) {
  return static_cast<int>(std::max<long>(
      1, std::min<long>((node_count + kEpilogueThreads - 1) / kEpilogueThreads,
                        kEpilogueBlocks)));
}

// The state of a fused energy-force evaluation that its epilogue reads.
struct EpilogueInputs {
  const torch::Tensor& n_node;
  const torch::Tensor& frame_row_ptr;
  const torch::Tensor& force_fixed;
  const torch::Tensor& raw_energy;
  const torch::Tensor& seed;
  torch::Tensor& node_virial;
  unsigned int* arrivals;
};

// The magnetic terms of a native-spin model: the fixed-point totals and the
// on-site gradient that forms the magnetic force.
struct SpinTerms {
  const torch::Tensor& fixed;
  const torch::Tensor& gradient;
  torch::Tensor& force_mag;
};

// The inputs of the per-atom virial, which the source CSR attributes to the
// source nodes of the edges.
struct SourceVirialTerms {
  const torch::Tensor& edge_gradient;
  const torch::Tensor& edge_vec;
  const torch::Tensor& row_ptr;
  const torch::Tensor& order;
};

// The node results and the frame totals of a fused energy-force evaluation
// (energy_force_epilogue_kernel for a single frame, energy_force_nodes_kernel
// and segment reductions for several), and the per-atom virial
// ``atom_virial_output``, which is zero without ``source_virial``. ``spin`` is
// null for a model without spin and ``long_range`` for a model without a
// long-range module.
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
                         torch::Tensor& atom_virial_output);

}  // namespace deepmd_dpa4c
