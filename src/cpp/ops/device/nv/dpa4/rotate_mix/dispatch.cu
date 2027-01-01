// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Fused rotate-to-local + radial degree mixing for SeZM / DPA4 training.
//
// The operator gathers the endpoint features of every edge, applies the
// block-diagonal Wigner-D rotation over its structural non-zeros only (the
// m-major reduced rows |m| <= 1), applies the edge-conditioned radial degree
// mixing, and stores straight into the focus-major layout (F, E, ROW) with
// ROW = (3 lmax + 1) Cf that the mixing stack consumes:
//
//   x_local[e, r, c] = sum_j D_e[row_sel(r), col(r, j)] x_e[col(r, j), c]
//   u[f, e, r, cf]   = mix(x_local)[e, r, c],  c = f Cf + cf
//
// Here x_e is the source row or the sum of both endpoint rows. The mixer is
//   RANK == 0:  x_local[e, r, c] * rad[e, deg(r), c]
//   RANK >= 1:  sum_i (sum_t k[e, i, o, t] cb[t, c]) x_local[e, i, c]
// where the degree kernel contracts the m = 0 rows over (L+1)^2 pairs and
// the |m| = 1 rows over L^2 pairs shared by the two signed halves.
//
// The backward recomputes the rotated rows in registers and emits one
// gradient per edge. The value operator reduces these over the CSR views.
// Block-wide channel reductions produce the Wigner and radial gradients.

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <tuple>
#include <type_traits>

#include "device/nv/dispatch/launch_check.h"
#include "device/nv/dpa4/so2_value/mixing.cuh"
#include "instantiate.cuh"

using namespace dpa4_sezm_kernels;

namespace {

// Each edge contributes a partial channel-basis gradient. The reduction
// over edges accumulates in float32 or float64 before restoring the layout.
struct RotationGradients {
  at::Tensor grad_x_edge, grad_runs, grad_kc, pcb;

  RotationGradients(const at::Tensor& x,
                    const at::Tensor& runs,
                    const at::Tensor& kc,
                    int64_t rank,
                    bool need_nodes)
      : grad_x_edge(
            at::empty({need_nodes ? runs.size(0) : 0, x.size(1), x.size(2)},
                      x.options())),
        grad_runs(at::empty_like(runs)),
        grad_kc(at::empty_like(kc)),
        pcb(at::empty(
            {runs.size(0), rank, x.size(2)},
            x.options().dtype(dpa4_sezm::alpha_dtype(x.scalar_type())))) {}

  auto finish(const at::Tensor& cb) const {
    auto grad_cb = pcb.size(1) == 0
                       ? at::empty({0}, grad_kc.options())
                       : pcb.sum(0).to(cb.scalar_type()).view_as(cb);
    return std::make_tuple(grad_x_edge, grad_runs, grad_kc, grad_cb);
  }
};

template <int L, typename F>
void dispatch_rank(int64_t rank, const F& f) {
  switch (rank) {
#define DPA4_RANK(R)                           \
  case R:                                      \
    return f(std::integral_constant<int, L>{}, \
             std::integral_constant<int, R>{});
#include "device/nv/dpa4/rows/ranks.def"
#undef DPA4_RANK
    default:
      TORCH_CHECK(false, "sezm_rotate_mix: unsupported rank ", rank);
  }
}

template <typename F>
void dispatch_l_rank(int64_t lmax, int64_t rank, const F& f) {
  switch (lmax) {
#define DPA4_DEGREE(L) \
  case L:              \
    return dispatch_rank<L>(rank, f);
#include "device/nv/dpa4/rows/degrees.def"
#undef DPA4_DEGREE
    default:
      TORCH_CHECK(false, "sezm_rotate_mix: unsupported lmax ", lmax);
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// Host entries, composed by the fused SO(2) value-path operator.
// ---------------------------------------------------------------------------
namespace dpa4_sezm {

at::Tensor rotate_mix_fwd(const EdgeOperand& operand,
                          const at::Tensor& runs,
                          const at::Tensor& kc,
                          const at::Tensor& cb,
                          int64_t lmax,
                          int64_t n_focus,
                          int64_t rank) {
  const auto& x = operand.x;
  const int64_t n_edge = operand.index.size(0);
  const int c_wide = (int)x.size(2);
  const int cf = c_wide / (int)n_focus;
  const int64_t row_w = (3 * lmax + 1) * cf;
  auto u = at::empty({n_focus, n_edge, row_w}, x.options());
  if (n_edge == 0) {
    return u;
  }
  auto stream = at::cuda::getCurrentCUDAStream();
  const int threads = lane_count(c_wide);
  DPA4_SEZM_DISPATCH_TYPES(x.scalar_type(), "rotate_mix_fwd", [&] {
    dispatch_l_rank(lmax, rank, [&](auto lc, auto rc) {
      launch_rotate_mix_fwd<scalar_t, decltype(lc)::value, decltype(rc)::value>(
          operand.rows<scalar_t>(), runs.data_ptr<scalar_t>(),
          kc.data_ptr<scalar_t>(), rank > 0 ? cb.data_ptr<scalar_t>() : nullptr,
          u.data_ptr<scalar_t>(), n_edge, cf, c_wide, threads, stream);
    });
  });
  dpa4::check_launch("sezm_rotate_mix_fwd");
  return u;
}

std::tuple<at::Tensor, at::Tensor> rotate_mix_fwd_pair(
    const EdgeOperand& operand,
    const at::Tensor& runs,
    const at::Tensor& h_gruns,
    const at::Tensor& kc,
    const at::Tensor& h_gkc,
    const at::Tensor& cb,
    int64_t lmax,
    int64_t n_focus,
    int64_t rank,
    bool need_head) {
  const auto& x = operand.x;
  const int64_t n_edge = operand.index.size(0);
  const int c_wide = (int)x.size(2);
  const int cf = c_wide / (int)n_focus;
  const int64_t row_w = (3 * lmax + 1) * cf;
  auto head = at::empty({need_head ? n_edge : 0, n_focus, cf}, x.options());
  auto hgu0 = at::empty({n_focus, n_edge, row_w}, x.options());
  if (n_edge == 0) {
    return {head, hgu0};
  }
  auto stream = at::cuda::getCurrentCUDAStream();
  const int threads = lane_count(c_wide);
  DPA4_SEZM_DISPATCH_TYPES(x.scalar_type(), "rotate_mix_fwd_pair", [&] {
    dispatch_l_rank(lmax, rank, [&](auto lc, auto rc) {
      launch_rotate_mix_fwd_pair<scalar_t, decltype(lc)::value,
                                 decltype(rc)::value>(
          operand.rows<scalar_t>(), operand.rows<scalar_t>(true),
          runs.data_ptr<scalar_t>(),
          h_gruns.defined() ? h_gruns.data_ptr<scalar_t>() : nullptr,
          kc.data_ptr<scalar_t>(),
          h_gkc.defined() ? h_gkc.data_ptr<scalar_t>() : nullptr,
          rank > 0 ? cb.data_ptr<scalar_t>() : nullptr,
          need_head ? head.data_ptr<scalar_t>() : nullptr,
          hgu0.data_ptr<scalar_t>(), n_edge, cf, c_wide, threads, stream);
    });
  });
  dpa4::check_launch("sezm_rotate_mix_fwd_pair");
  return {head, hgu0};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> rotate_mix_bwd(
    const at::Tensor& grad_u_in,
    const EdgeOperand& operand,
    const at::Tensor& runs,
    const at::Tensor& kc,
    const at::Tensor& cb,
    int64_t lmax,
    int64_t n_focus,
    int64_t rank,
    bool with_basis) {
  const auto& x = operand.x;
  const at::Tensor grad_u = grad_u_in.contiguous();
  const int64_t n_edge = operand.index.size(0);
  const int c_wide = (int)x.size(2);
  const int cf = c_wide / (int)n_focus;
  RotationGradients grads(x, runs, kc, with_basis ? rank : 0, true);
  if (n_edge == 0) {
    return grads.finish(cb);
  }
  auto stream = at::cuda::getCurrentCUDAStream();
  const int threads = lane_count(c_wide);
  DPA4_SEZM_DISPATCH_TYPES(x.scalar_type(), "rotate_mix_bwd", [&] {
    dispatch_l_rank(lmax, rank, [&](auto lc, auto rc) {
      launch_rotate_mix_bwd<scalar_t, decltype(lc)::value, decltype(rc)::value>(
          grad_u.data_ptr<scalar_t>(), operand.rows<scalar_t>(),
          runs.data_ptr<scalar_t>(), kc.data_ptr<scalar_t>(),
          rank > 0 ? cb.data_ptr<scalar_t>() : nullptr,
          grads.grad_x_edge.data_ptr<scalar_t>(),
          grads.grad_runs.data_ptr<scalar_t>(),
          grads.grad_kc.data_ptr<scalar_t>(),
          with_basis ? grads.pcb.data_ptr<typename acc_type<scalar_t>::type>()
                     : nullptr,
          n_edge, cf, c_wide, threads, stream);
    });
  });
  dpa4::check_launch("sezm_rotate_mix_bwd");
  return grads.finish(cb);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> rotate_mix_bwd2(
    const at::Tensor& grad_u_in,
    const at::Tensor& head,
    const EdgeOperand& operand,
    const at::Tensor& runs,
    const at::Tensor& h_gruns,
    const at::Tensor& kc,
    const at::Tensor& h_gkc,
    const at::Tensor& cb,
    int64_t lmax,
    int64_t n_focus,
    int64_t rank) {
  const auto& x = operand.x;
  const at::Tensor grad_u = grad_u_in.contiguous();
  const bool wants_gxe = h_gruns.defined() || h_gkc.defined() || head.defined();
  const int64_t n_edge = operand.index.size(0);
  const int c_wide = (int)x.size(2);
  const int cf = c_wide / (int)n_focus;
  RotationGradients grads(x, runs, kc, rank, wants_gxe);
  if (n_edge == 0) {
    return grads.finish(cb);
  }
  auto stream = at::cuda::getCurrentCUDAStream();
  const int threads = lane_count(c_wide);
  DPA4_SEZM_DISPATCH_TYPES(x.scalar_type(), "rotate_mix_bwd2", [&] {
    dispatch_l_rank(lmax, rank, [&](auto lc, auto rc) {
      launch_rotate_mix_bwd2<scalar_t, decltype(lc)::value,
                             decltype(rc)::value>(
          grad_u.data_ptr<scalar_t>(),
          head.defined() ? head.data_ptr<scalar_t>() : nullptr,
          operand.rows<scalar_t>(), operand.rows<scalar_t>(true),
          runs.data_ptr<scalar_t>(),
          h_gruns.defined() ? h_gruns.data_ptr<scalar_t>() : nullptr,
          kc.data_ptr<scalar_t>(),
          h_gkc.defined() ? h_gkc.data_ptr<scalar_t>() : nullptr,
          rank > 0 ? cb.data_ptr<scalar_t>() : nullptr,
          wants_gxe ? grads.grad_x_edge.data_ptr<scalar_t>() : nullptr,
          grads.grad_runs.data_ptr<scalar_t>(),
          grads.grad_kc.data_ptr<scalar_t>(),
          grads.pcb.data_ptr<typename acc_type<scalar_t>::type>(), n_edge, cf,
          c_wide, threads, stream);
    });
  });
  dpa4::check_launch("sezm_rotate_mix_bwd2");
  return grads.finish(cb);
}

}  // namespace dpa4_sezm
