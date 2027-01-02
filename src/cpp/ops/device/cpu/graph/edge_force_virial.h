// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <torch/types.h>

#include <tuple>

namespace deepmd::cpu {

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
canonical_edge_force_virial(torch::Tensor edge_gradient,
                            torch::Tensor edge_vec,
                            torch::Tensor destination_row_ptr,
                            torch::Tensor source_row_ptr,
                            torch::Tensor source_order,
                            torch::Tensor n_node_per_frame,
                            torch::Tensor edge_spin_gradient,
                            c10::SymInt node_capacity,
                            bool want_atom_virial,
                            std::optional<torch::Tensor> source);

}  // namespace deepmd::cpu
