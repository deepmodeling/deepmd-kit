// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <torch/types.h>

#include <cstdint>
#include <optional>
#include <tuple>
#include <utility>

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

// Exclusive prefix of the per-frame node counts as int64, so that frame ``f``
// spans ``[row_ptr[f], row_ptr[f + 1])`` of the node axis. A supplied node
// capacity clips every boundary to the available rows.
torch::Tensor frame_row_pointer(
    const torch::Tensor& n_node_per_frame,
    std::optional<int64_t> node_capacity = std::nullopt);

// Physical frame sizes for intensive terms. Positive global counts take
// precedence. The local prefix can include virtual types and the single
// frame case needs no offset table.
torch::Tensor frame_atom_counts(const torch::Tensor& types,
                                const torch::Tensor& offsets,
                                const torch::Tensor& local,
                                const torch::Tensor& global);

// Reduce node energy (N, 1) and optional virial (N, 9) over shared frame
// offsets. Both accept FP32 or FP64 and accumulate in FP64. The energy
// totals retain their input dtype. The virial totals are FP64 with shape
// (F, 9), or undefined when the node virial is undefined.
std::pair<torch::Tensor, torch::Tensor> frame_energy_virial(
    const torch::Tensor& energy,
    const torch::Tensor& virial,
    const torch::Tensor& offsets);

// Per-frame total of a node scalar with shape (N, 1), with shape (nf, 1).
torch::Tensor frame_scalar_sum(torch::Tensor node_scalar,
                               torch::Tensor n_node_per_frame);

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
                            bool want_atom_virial);
