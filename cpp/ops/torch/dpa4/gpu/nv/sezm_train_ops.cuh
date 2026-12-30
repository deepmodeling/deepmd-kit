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

#include "sezm_train_rows.cuh"

// Dispatches a body over the working types the build compiles: float32 and
// bfloat16 always, float64 when DEEPMD_ENABLE_DPA4_FP64 is enabled.
#if DEEPMD_ENABLE_DPA4_FP64
#define DPA4_SEZM_DISPATCH_CASE_FLOAT64(...) \
  AT_DISPATCH_CASE(at::ScalarType::Double, __VA_ARGS__)
#else
#define DPA4_SEZM_DISPATCH_CASE_FLOAT64(...)
#endif

#define DPA4_SEZM_DISPATCH_CASE_TYPES(...)                \
  AT_DISPATCH_CASE(at::ScalarType::Float, __VA_ARGS__)    \
  AT_DISPATCH_CASE(at::ScalarType::BFloat16, __VA_ARGS__) \
  DPA4_SEZM_DISPATCH_CASE_FLOAT64(__VA_ARGS__)

#define DPA4_SEZM_DISPATCH_TYPES(TYPE, NAME, ...) \
  AT_DISPATCH_SWITCH(TYPE, NAME, DPA4_SEZM_DISPATCH_CASE_TYPES(__VA_ARGS__))

namespace dpa4_sezm {

// The competition weight and its gradient are carried in accumulator
// precision rather than in the working precision of the (E, F, ROW) surfaces.
// Both are (E, F) scalars, so the storage is negligible, and the head's
// backward reconstructs the softmax from the weight -- p = (alpha - ls/F) /
// (1 - ls) -- and divides by it, a chain that loses about three decimal
// digits if the anchor is rounded to bfloat16.
at::ScalarType alpha_dtype(at::ScalarType working);

// Whole-stack gated-mixing forward: (x_local, z_all, u_final).
std::tuple<at::Tensor, at::Tensor, at::Tensor> mixing_fwd(
    at::Tensor u0,
    const at::Tensor& alpha,
    const at::Tensor& w0_all,
    const at::Tensor& w1_all,
    const at::Tensor& gw_all,
    int64_t lmax,
    int64_t focus_dim,
    bool apply_alpha);

// Whole-stack gated-mixing first-order backward; ``with_weights`` selects
// the weight-gradient contractions and ``keep_state`` retains the per-layer
// surfaces the second order linearizes around.
std::tuple<at::Tensor,
           at::Tensor,
           at::Tensor,
           at::Tensor,
           at::Tensor,
           at::Tensor,
           at::Tensor,
           at::Tensor,
           at::Tensor>
mixing_bwd(const at::Tensor& grad_out,
           const at::Tensor& x_local,
           const at::Tensor& z_all,
           const at::Tensor& u_final,
           const at::Tensor& alpha,
           const at::Tensor& w0t_all,
           const at::Tensor& w1t_all,
           const at::Tensor& gw_all,
           const at::Tensor& gwt_all,
           const c10::optional<at::Tensor>& u0,
           const c10::optional<at::Tensor>& grad_z_up,
           const c10::optional<at::Tensor>& grad_u_up,
           int64_t lmax,
           int64_t focus_dim,
           bool apply_alpha,
           bool with_weights,
           bool keep_state);

// Second order of the mixing traversal for the force-loss regime. When the
// first-order backward retained its per-layer surfaces they arrive through
// the ``kept_*`` slots and no replay runs; otherwise the traversal is
// replayed internally and its input gradient rides out as the trailing
// output, so a caller that needs both differentiations pays for one
// traversal either way.
std::tuple<at::Tensor,
           at::Tensor,
           at::Tensor,
           at::Tensor,
           at::Tensor,
           at::Tensor,
           at::Tensor,
           at::Tensor,
           at::Tensor,
           at::Tensor,
           at::Tensor,
           at::Tensor>
mixing_bwd2(const at::Tensor& grad_out,
            const at::Tensor& x_local,
            const at::Tensor& z_all,
            const at::Tensor& u_final,
            const at::Tensor& alpha,
            const at::Tensor& w0t_all,
            const at::Tensor& w1t_all,
            const at::Tensor& gw_all,
            const at::Tensor& gwt_all,
            const c10::optional<at::Tensor>& u0,
            const at::Tensor& h_u0,
            const c10::optional<at::Tensor>& h_alpha,
            const c10::optional<at::Tensor>& grad_z_up,
            const c10::optional<at::Tensor>& grad_u_up,
            const c10::optional<at::Tensor>& kept_upstream,
            const c10::optional<at::Tensor>& kept_grad_z,
            const c10::optional<at::Tensor>& kept_gate_logit,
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
    const c10::optional<at::Tensor>& h_gruns,
    const at::Tensor& kc,
    const c10::optional<at::Tensor>& h_gkc,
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
    const c10::optional<at::Tensor>& h_gruns,
    const at::Tensor& kc,
    const c10::optional<at::Tensor>& h_gkc,
    const at::Tensor& cb,
    int64_t lmax,
    int64_t n_focus,
    int64_t rank);

// Contention-free CSR segment sum over the leading axis.
at::Tensor segment_sum_csr(const at::Tensor& rows,
                           const at::Tensor& order,
                           const at::Tensor& row_ptr);

}  // namespace dpa4_sezm
