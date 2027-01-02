// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "device/nv/long_range/readout/charge_readout.h"
#include "dpa4c/payload.h"
#include "graph/tally.h"

namespace deepmd_dpa4c {

using Tensor = torch::Tensor;
using Routes = std::optional<std::vector<int64_t>>;

/// A field solve consumes the complete descriptor of every owned real atom.
struct ChargeEvaluation {
  deepmd::long_range::ChargeHead& head;
  const deepmd::long_range::ChargeInteraction& interaction;
  const Tensor& coord;
  const std::optional<Tensor>& box;
  const Tensor& communicator;
  Routes routes;
};

struct EnergyOutputs {
  Tensor energy, atom_energy, force, virial, atom_virial, force_mag, mask;
};

EnergyOutputs evaluate_energy_force(
    const char* op,
    const Tensor& edge_vec,
    Payload payload,
    const Tensor& source_row_ptr,
    const Tensor& source_order,
    const Tensor& n_node,
    const Tensor& n_local,
    std::vector<Tensor>& ws,
    const std::vector<Tensor>& bs,
    const std::vector<int64_t>& resnets,
    const Tensor& w_head,
    const Tensor& b_head,
    const Tensor& bias_atom_e,
    int64_t act,
    int64_t tile,
    const Tensor& pair_table,
    Routes fitting_routes,
    const std::optional<Tensor>& blocks,
    const std::optional<Tensor>& halo_send,
    const std::optional<Tensor>& halo_swaps,
    const std::optional<Tensor>& halo_communicator,
    const std::optional<std::vector<double>>& block_rcut,
    ChargeEvaluation* charge,
    deepmd::Tally request);

}  // namespace deepmd_dpa4c
