// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Shared host entries of the SeZM training kernels.
//
// The fused SO(2) value-path operator composes these traversals inside its
// own backward and second order; they live in one named namespace so the
// composition is plain C++ calls rather than dispatcher round-trips.

#pragma once

#include <ATen/ATen.h>

#include <tuple>

#include "dpa4/gpu/nv/dispatch_types.h"
#include "sezm_train_rows.cuh"

namespace dpa4_sezm {

// The competition weight and its gradient are carried in accumulator
// precision rather than in the working precision of the (E, F, ROW) surfaces.
// Both are (E, F) scalars, so the storage is negligible, and the head's
// backward reconstructs the softmax from the weight -- p = (alpha - ls/F) /
// (1 - ls) -- and divides by it, a chain that loses about three decimal
// digits if the anchor is rounded to bfloat16.
at::ScalarType alpha_dtype(at::ScalarType working);

// The traversal may overwrite the private rotation buffer u0.
// Schedule its other reads before this call.
std::tuple<at::Tensor, at::Tensor, at::Tensor> mixing_fwd(
    at::Tensor u0,
    const at::Tensor& alpha,
    const at::Tensor& w0_all,
    const at::Tensor& w1_all,
    const at::Tensor& gw_all,
    int64_t lmax,
    int64_t focus_dim,
    bool apply_alpha);

// Both backward orders use the same strided weight views. Only the
// transposed views feed the input-gradient contractions.
struct MixingWeights {
  at::Tensor w0, w1, gw;
  at::Tensor w0t, w1t, gwt;

  MixingWeights(const at::Tensor& w0_in,
                const at::Tensor& w1_in,
                const at::Tensor& gw_in)
      : w0(w0_in),
        w1(w1_in),
        gw(gw_in.contiguous()),
        w0t(w0.transpose(2, 3)),
        w1t(w1.transpose(2, 3)),
        gwt(gw.transpose(2, 3)) {}
};

struct MixingState {
  at::Tensor grad_u0, upstream, grad_z, gate_logit;
};

struct MixingGradients {
  MixingState state;
  at::Tensor grad_alpha, grad_w0, grad_w1, grad_gw;
};

struct MixingCurvature {
  at::Tensor grad_grad_out, grad_z, grad_alpha;
  at::Tensor grad_w0, grad_w1, grad_gw, grad_x_local;
};

// Only a following second differentiation needs the per-layer state.
MixingGradients mixing_bwd(const at::Tensor& grad_out_in,
                           const at::Tensor& x_local_in,
                           const at::Tensor& z_all_in,
                           const at::Tensor& u_final_in,
                           const at::Tensor& alpha_in,
                           const MixingWeights& weights,
                           const at::Tensor& u0,
                           const c10::optional<at::Tensor>& grad_z_up_in,
                           const c10::optional<at::Tensor>& grad_u_up_in,
                           int64_t lmax,
                           int64_t focus_dim,
                           bool apply_alpha,
                           bool with_weights,
                           bool keep_state);

// h is the private cotangent from the paired rotation. The adjoint
// overwrites it after the competition head consumes its gate slice.
MixingCurvature mixing_bwd2(const at::Tensor& grad_out_in,
                            const at::Tensor& x_local_in,
                            const at::Tensor& z_all_in,
                            const at::Tensor& alpha_in,
                            const MixingWeights& weights,
                            const MixingState& state,
                            at::Tensor h,
                            const c10::optional<at::Tensor>& ggout_scale,
                            int64_t lmax,
                            int64_t focus_dim,
                            bool apply_alpha);

// Both endpoints share an edge ordering. The paired second-order
// traversal gathers the cotangents with the same node indices.
struct EdgeOperand {
  at::Tensor x, index, destination, destination_index;
  at::Tensor h, h_destination;

  template <typename T>
  dpa4_sezm_kernels::RotationRows<T> rows(bool adjoint = false) const {
    using Table = dpa4_sezm_kernels::NodeRows<T>;
    const auto table = [](const at::Tensor& field, const at::Tensor& ids) {
      return Table{field.data_ptr<T>(), ids.data_ptr<long>(), field.stride(0),
                   field.stride(1)};
    };
    const auto& dst = adjoint ? h_destination : destination;
    return {table(adjoint ? h : x, index),
            dst.defined() ? table(dst, destination_index) : Table{}};
  }
};

// The enclosing value operator validates the grid, binds the node device
// and supplies contiguous runs, radial data and rotation cotangents.
// An undefined h_gruns or h_gkc denotes an absent cotangent.
//
// Fused gather + block-diagonal Wigner rotation + radial degree mixing,
// focus-major output (F, E, ROW).
at::Tensor rotate_mix_fwd(const EdgeOperand& operand,
                          const at::Tensor& runs,
                          const at::Tensor& kc,
                          const at::Tensor& cb,
                          int64_t lmax,
                          int64_t n_focus,
                          int64_t rank);

// Paired forward for the second order: one traversal produces the rotated
// input u0 and the upstream cotangent of the rotation backward,
// h_gu0 = M(kc) R(runs) h_e + M(kc) R(h_gruns) x +
// M(h_gkc) R(runs) x, with
// the node cotangent gathered onto edges in place.
std::tuple<at::Tensor, at::Tensor> rotate_mix_fwd_pair(
    const EdgeOperand& operand,
    const at::Tensor& runs,
    const at::Tensor& h_gruns,
    const at::Tensor& kc,
    const at::Tensor& h_gkc,
    const at::Tensor& cb,
    int64_t lmax,
    int64_t n_focus,
    int64_t rank);

// First-order backward of the fused front end: per-edge node gradient (the
// caller segment-sums it), packed-run gradient, degree-kernel gradient, and
// channel-basis gradient (zero-shaped for the basis-free rank-0 form).
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> rotate_mix_bwd(
    const at::Tensor& grad_u,
    const EdgeOperand& operand,
    const at::Tensor& runs,
    const at::Tensor& kc,
    const at::Tensor& cb,
    int64_t lmax,
    int64_t n_focus,
    int64_t rank);

// Rotation curvature for the second order: the three multilinear re-entries
// of the rotation backward against the shared upstream, merged into one
// traversal. Returns the per-edge node curvature (zero-shaped when neither
// the run nor the kernel cotangent is present), the run curvature, the kernel
// curvature, and the channel-basis curvature.
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> rotate_mix_bwd2(
    const at::Tensor& grad_u,
    const EdgeOperand& operand,
    const at::Tensor& runs,
    const at::Tensor& h_gruns,
    const at::Tensor& kc,
    const at::Tensor& h_gkc,
    const at::Tensor& cb,
    int64_t lmax,
    int64_t n_focus,
    int64_t rank);

}  // namespace dpa4_sezm
