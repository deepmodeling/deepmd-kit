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
#include <string>
#include <tuple>

#include "domain_exchange.h"

namespace deepmd {
namespace long_range {

// The channel count and the Gaussian count that the kernels are instantiated
// for; the Gaussians of a kernel are staged in shared memory.
constexpr int kMaxChannels = 8;
constexpr int kMaxGaussians = 32;

// The interaction kernel: erf(alpha r) / r (LES) or a sum of Gaussians (SOG).
enum KernelKind : int { kLes = 0, kSog = 1 };

// The atomic energy (owners, 1) float64, the charge gradient (owners, C), the
// force (owners, 3), the atomic virial (owners, 9) and the virial of the
// owners of every frame (F, 9), float32.
using ChargeSumOutputs = std::tuple<torch::Tensor,
                                    torch::Tensor,
                                    torch::Tensor,
                                    torch::Tensor,
                                    torch::Tensor>;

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
                            const torch::Tensor* communicator);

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
                          const torch::Tensor* communicator);

// The mesh sum of the midtown backend: the CubeS2 / QuadS splines and cuFFT of
// the SOG library, with the same arguments and outputs as ``mesh_sum``.  The
// first version serves the SOG kernel, one channel, orthogonal cells and a
// single rank, and raises on every other combination.
ChargeSumOutputs midtown_sum(const torch::Tensor& coord,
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
                             int64_t force_mode,
                             bool quads = false);

// The distributed midtown solve: every rank spreads its own atoms into the
// full mesh, the meshes are summed over the ranks, and each rank gathers its
// own atoms.  Takes one frame and an orthogonal cell.
// Scope guard that informs midtown_sum_slab of the exact single-frame row count
// when invoked from a fused caller that has already validated
// ``0 <= count == coord.size(0)`` on every rank. This avoids a per-step D2H
// readback of ``n_node_per_frame`` and a host MPI validation barrier before
// spreading.
//
// Collective contract: because midtown_sum_slab skips its blocking
// ``domain_allreduce_and`` validation when this hint matches ``coord.size(0)``,
// opting in (setting ``count == coord.size(0)`` vs ``-1``) MUST be strictly
// rank-uniform across every rank in the communicator — never conditioned on
// per-rank counts such as ``owned < node_count`` or ``node_count == 0``.
class ScopedSlabNodeCountHint {
 public:
  explicit ScopedSlabNodeCountHint(int64_t count);
  ~ScopedSlabNodeCountHint();
  ScopedSlabNodeCountHint(const ScopedSlabNodeCountHint&) = delete;
  ScopedSlabNodeCountHint& operator=(const ScopedSlabNodeCountHint&) = delete;

 private:
  int64_t prev_;
};

// The z-slab distributed solve (NCCL between the transform stages).  `quads`
// selects the QuadS separable spline, `bspline` the cardinal B-spline of order
// 4/5/6; both false is CubeS2.
ChargeSumOutputs midtown_sum_slab(const torch::Tensor& coord,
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
                                  const torch::Tensor* communicator,
                                  bool quads = false,
                                  bool bspline = false,
                                  int64_t force_mode = 0);

ChargeSumOutputs midtown_sum_local(const torch::Tensor& coord,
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
                                   const torch::Tensor* communicator);

// deepmd::latent_charge_sum (schema and formulas in ops.cc): validates the
// inputs and evaluates the frames by the direct or the mesh sum, across the
// domains of ``communicator`` when it holds several ranks.
ChargeSumOutputs latent_charge_sum(torch::Tensor coord,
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
                                   int64_t mesh_backend,
                                   int64_t force_mode);

}  // namespace long_range
}  // namespace deepmd
