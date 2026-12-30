// SPDX-License-Identifier: LGPL-3.0-or-later
//
// The two evaluations behind deepmd::latent_charge_sum (schema and formulas in
// ops.cc): the direct sum over the pairs of non-periodic frames
// (direct_sum.cu) and the smooth particle-mesh Ewald sum of periodic frames
// (mesh_sum.cu). Both take float64 positions and float32 raw charges of the
// nodes of the frames on one CUDA device, apply the constraint, and evaluate
// the owner nodes [owner_begin, owner_begin + owner_count) against every node
// of their frames. Owners other than every node lie in a single frame, whose
// nodes are then the charged nodes of every domain of ``communicator``, over
// which the per-frame sums of the owners are added.

#pragma once

#include <torch/types.h>

#include <cstdint>
#include <tuple>

#include "domain_exchange.h"
#include "local_node_extent.h"

namespace deepmd {
namespace long_range {

// The channel count and the Gaussian count that the kernels are instantiated
// for; the Gaussians of a kernel are staged in shared memory.
constexpr int kMaxChannels = 8;
constexpr int kMaxGaussians = 32;

// The interaction kernel: erf(alpha r) / r (LES) or a sum of Gaussians (SOG).
enum KernelKind : int { kLes = 0, kSog = 1 };

// The atomic energy (owners, 1) and frame virial (F, 9) are float64.
// The charge gradient (owners, C), force (owners, 3) and atomic virial
// (owners, 9) are float32. Unrequested outputs are undefined.
using ChargeSumOutputs = std::tuple<torch::Tensor,
                                    torch::Tensor,
                                    torch::Tensor,
                                    torch::Tensor,
                                    torch::Tensor>;

// Allocate only the tensors requested by the calling readout.
ChargeSumOutputs charge_outputs(const torch::Tensor& charge,
                                int64_t owners,
                                int64_t frames,
                                LocalNodeExtent::Tally tally);

// Frozen kernel coefficients and the cell convention apply to both kinds
// of boundary condition. A batch contains either open or periodic frames.
bool periodic_frames(const c10::optional<torch::Tensor>& box);
void validate_kernel(const torch::Tensor& coefficient, int64_t kernel);

// The direct sum, of at least one node and one frame. ``coefficient`` holds
// the float64 coefficients of the kernel on the device.
ChargeSumOutputs direct_sum(const torch::Tensor& coord,
                            const torch::Tensor& charge,
                            const torch::Tensor& node_mask,
                            const torch::Tensor& n_node_per_frame,
                            const torch::Tensor& total_charge,
                            const torch::Tensor& coefficient,
                            int64_t kernel,
                            int64_t channel,
                            double prefactor,
                            int owner_begin,
                            int owner_count,
                            const torch::Tensor* communicator,
                            LocalNodeExtent::Tally tally,
                            CanonicalWorkspace* storage);

// The mesh sum, of at least one node and one frame. ``box`` holds the cell of
// every frame, float64 on the host;
// ``coefficient`` the float64 coefficients of the kernel on the device.
ChargeSumOutputs mesh_sum(const torch::Tensor& coord,
                          const torch::Tensor& charge,
                          const torch::Tensor& node_mask,
                          const torch::Tensor& n_node_per_frame,
                          const torch::Tensor& total_charge,
                          const torch::Tensor& box,
                          const torch::Tensor& coefficient,
                          int64_t kernel,
                          int64_t channel,
                          double prefactor,
                          int64_t order,
                          double spacing,
                          int owner_begin,
                          int owner_count,
                          const torch::Tensor* communicator,
                          LocalNodeExtent::Tally tally,
                          CanonicalWorkspace* storage);

// deepmd::latent_charge_sum (schema and formulas in ops.cc): validates the
// inputs and evaluates the frames by the direct or the mesh sum, across the
// domains of ``communicator`` when it holds several ranks.
ChargeSumOutputs latent_charge_sum(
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

}  // namespace long_range
}  // namespace deepmd
