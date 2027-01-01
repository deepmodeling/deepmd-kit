// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <torch/types.h>

#include <cstdint>

#include "kernel.h"
#include "response.h"
#include "workspace/local_node_extent.h"

namespace deepmd::long_range {

constexpr int kMaxChannels = 8;

// Owner rows [owner_begin, owner_begin + owner_count) interact with all
// active partners in their frame. A partial owner range requires a single
// frame. Prepared partitions retain masked rows. Other distributed calls
// gather only active rows.
struct ChargeRows {
  const torch::Tensor& coord;
  const torch::Tensor& charge;
  const torch::Tensor& node_mask;
  const torch::Tensor& n_node_per_frame;
  const torch::Tensor& total_charge;
  int owner_begin, owner_count;
  const torch::Tensor* communicator;

  bool all_owned() const {
    return owner_begin == 0 && owner_count == coord.size(0);
  }
  bool empty() const { return !coord.size(0) || !n_node_per_frame.size(0); }
};

// The immutable conditions of one charge evaluation. Only periodic
// frames supply a CPU box. Coefficients reside on the coordinate device.
struct ChargeEvaluation {
  const torch::Tensor& box;
  const torch::Tensor& coefficient;
  int kernel, gaussians, channel;
  double prefactor;
  int64_t order;
  double spacing;
  LocalNodeExtent::Tally tally;
  CanonicalWorkspace* storage;

  FieldResponse operator()(const ChargeRows& rows) const;

 private:
  FieldResponse outputs(const ChargeRows& rows) const;
  FieldResponse direct_sum(const ChargeRows& rows) const;
  FieldResponse mesh_sum(const ChargeRows& rows) const;
};

// Atomic energy (owners, 1) and frame virial (F, 9) are float64. Charge
// gradients (owners, C), forces (owners, 3) and atomic virials (owners, 9)
// are float32. Unrequested fields remain undefined.
FieldResponse latent_charge_sum(
    torch::Tensor coord,
    torch::Tensor charge,
    torch::Tensor node_mask,
    torch::Tensor n_node_per_frame,
    torch::Tensor total_charge,
    c10::optional<torch::Tensor> box,
    torch::Tensor coefficient,
    torch::Tensor communicator,
    int64_t kernel,
    int64_t channel,
    double prefactor,
    int64_t order,
    double spacing,
    LocalNodeExtent::Tally tally = LocalNodeExtent::Tally::Atomic,
    CanonicalWorkspace* storage = nullptr);

}  // namespace deepmd::long_range
