// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <torch/types.h>

#include <functional>
#include <vector>

#include "device/nv/dpa4c/attention/halo.h"
#include "device/nv/dpa4c/first/launch.h"
#include "device/nv/fitting/fitting_runs.h"

namespace deepmd_dpa4c {

/// Every width the host must reproduce to validate one operator invocation.
struct Dimensions {
  int moment_width;
  int state_stride;
  int output_width;
  int output_stride;
  int divisor_offset;
  int degree_one;
  int coupling_records;
  int spin_channels;
  int basis;
  int spin_mode;
};

/// Widths of the buffers and of the record of a further block.
struct BlockWidths {
  int source;
  int cotangent;
  int transport;
  int node;
  int record;
};

/// The further message-passing blocks of a call: their records, one row per
/// further block and none for a descriptor of one block, and the cutoff in Å
/// of every further block.
struct FurtherBlocks {
  torch::Tensor records;
  std::vector<double> cutoffs;
  BlockWidths widths;

  long count() const { return records.defined() ? records.size(0) : 0; }
};

/// A graph of compact rows: the row pointers, (rows + 1), the source of every
/// edge and its vector, (storage) and (storage, 3), whose storage may exceed
/// the edges of the rows.
struct EdgeGraph {
  IndexKind index_kind;
  torch::Tensor row_ptr;
  torch::Tensor source;
  torch::Tensor edge_vec;
};

// Local fitting consumes a descriptor tile and can overwrite it in place.
struct EnergyFitting {
  const deepmd::FittingRuns& runs;
  cudaStream_t stream;
  const Dimensions& widths;
  const long* types;
  const double* seed;
  double* energy;

  void operator()(long begin,
                  long count,
                  const float* rows,
                  float* gradient) const {
    runs.output_and_cotangent(stream, begin, count, rows,
                              seed ? gradient : nullptr, widths.output_width,
                              types + begin, seed ? seed + begin : nullptr,
                              energy + begin, widths.output_stride);
  }
};

// Local fitting consumes each run immediately. A charge head waits for all
// owned descriptors before solving the field.
struct BlockHead {
  const EnergyFitting& run;
  std::function<void()> all;
};

/// First-block inputs and output buffers shared by all runs of the graph.
struct GraphRuns {
  const Arguments& base;
  const torch::Tensor& descriptor;
  // A local head consumes a run immediately and reuses the same rows.
  // A field solve retains the full descriptor at its actual row stride.
  long descriptor_step;
  const torch::Tensor& state;
  unsigned long long* force;
  const torch::Tensor& node_virial;
  const torch::Tensor& edge_gradient;
  const torch::Tensor& spin_gradient;
  const torch::Tensor& spin_fixed;
  const torch::Tensor& pair_table;
  const torch::Tensor& seed;
  const torch::Tensor& raw_energy;

  Arguments window(long begin, long count) const {
    Arguments args = base;
    args.node_begin = begin;
    args.node_count = count;
    args.destination_row_ptr += begin;
    args.descriptor = descriptor.data_ptr<float>() + begin * descriptor_step;
    args.state_out = state.data_ptr<float>();
    return args;
  }

  // The edge backward assembles the forces and adds the analytical pair
  // energy to the fitting result. Only the last run owns the guard slots.
  void attach_force(Arguments& args) const {
    const long begin = args.node_begin;
    args.force = force;
    args.node_virial = node_virial.data_ptr<float>() + begin * 9;
    args.clear_padding = begin + args.node_count == base.system_node_count;
    if (edge_gradient.defined()) {
      args.edge_gradient = edge_gradient.data_ptr<float>();
    }
    if (spin_gradient.defined()) {
      args.spin_gradient = spin_gradient.data_ptr<float>() + begin * 3;
      args.spin_force =
          reinterpret_cast<unsigned long long*>(spin_fixed.data_ptr<int64_t>());
    }
    if (pair_table.defined() && pair_table.numel()) {
      args.pair_table = pair_table.data_ptr<float>();
      args.pair_seed = seed.data_ptr<double>() + begin;
      args.pair_energy = raw_energy.data_ptr<double>() + begin;
    }
  }
};

/// Persistent inputs and run buffers of a multi-block evaluation.
struct BlockPass {
  const FurtherBlocks& further;
  double rcut;
  const EdgeGraph& graph;
  const deepmd::HaloPlan& halo;
  int channels;
  long run;
  const BlockHead& head;
  const GraphRuns& first;
};

/// Run the compiled descriptor for a shape from the build's registry.
void dispatch(int channels,
              bool backward,
              const Arguments& arguments,
              cudaStream_t stream);

/// Return the source-attributed virial of all blocks after the first, or an
/// undefined tensor for energy-only evaluation.
torch::Tensor evaluate_further_blocks(const BlockPass& pass);

}  // namespace deepmd_dpa4c
