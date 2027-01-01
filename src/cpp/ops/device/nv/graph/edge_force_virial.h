// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <torch/types.h>

#include <cstdint>
#include <optional>
#include <tuple>

// Source-attributed per-node virial of a canonical graph from stored edge
// cotangents, atom_virial[node] = sum(src=node) -g_e (x) edge_vec_e. The edge
// tensors are contiguous fp32 of shape (S, 3), the source CSR holds
// ``node_count + 1`` int64 row pointers and S int64 positions, and every
// tensor resides on the current CUDA device. The reduction accumulates
// in the precision of the contiguous (N, 3, 3) output.
void canonical_source_virial(const torch::Tensor& edge_gradient,
                             const torch::Tensor& edge_vec,
                             const torch::Tensor& source_row_ptr,
                             const torch::Tensor& source_order,
                             torch::Tensor& atom_virial);

// Scatter dE/d(edge_vec) into per-node force, per-frame virial and (optional)
// per-node virial. A rank-two ``edge_spin_gradient`` adds the per-source total
// of the magnetic cotangent, which shares the source grouping the force
// reduction already walks; a rank-one empty tensor denotes its absence.
// Returns (force (N, 3), atom_virial (N, 3, 3) or empty, virial (nf, 3, 3),
// magnetic_force (N, 3) or a rank-one empty sentinel).
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
edge_force_virial(torch::Tensor g_e,
                  torch::Tensor edge_vec,
                  torch::Tensor edge_index,
                  torch::Tensor edge_mask,
                  torch::Tensor destination_order,
                  torch::Tensor destination_row_ptr,
                  torch::Tensor source_order,
                  torch::Tensor source_row_ptr,
                  torch::Tensor n_node_per_frame,
                  torch::Tensor edge_spin_gradient,
                  c10::SymInt node_capacity,
                  bool want_atom_virial);

// Compact destination-major geometry carries no edge mask or permutation.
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

// Build both CSR views for a destination-major graph with a physical prefix.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
build_graph_csr(torch::Tensor edge_index,
                c10::SymInt node_count,
                c10::SymInt valid_edge_count);
