// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <torch/types.h>

#include <cstdint>
#include <optional>
#include <utility>

// Convert counts into int64 offsets with a leading zero and a terminal total.
// A supplied capacity clips all offsets to the available rows.
torch::Tensor counts_to_offsets(const torch::Tensor& counts,
                                std::optional<int64_t> capacity = std::nullopt);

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

// Sum node scalars of shape (N, 1) into frame totals of shape (nf, 1).
torch::Tensor frame_scalar_sum(torch::Tensor node_scalar,
                               torch::Tensor n_node_per_frame);

// Reduce contiguous (N, 3, 3) virials in FP64 into (nf, 3, 3) totals
// of the input dtype. The caller supplies nonempty frame and node axes.
void reduce_frame_virial(const torch::Tensor& node_virial,
                         const torch::Tensor& offsets,
                         torch::Tensor& virial);
