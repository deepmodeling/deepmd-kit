// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Host side of the fused DPA4 / SeZM SO(2) convolution: validation, topology,
// and the PyTorch operator schemas.
//
// Each message gathers x[src] and adds x_dst[dst] when the destination
// operand is present. Only two-source messages need per-edge gradient storage.
//
// The edge cache supplies both CSR views. Forward traverses destination
// rows. Backward traverses source rows and reduces destination gradients
// for two-source messages. See kernel.cuh, launch.h and shard.cu.in.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <torch/library.h>
#include <torch/types.h>

#include <cmath>
#include <cstdint>
#include <tuple>

#include "dispatch/gpu/nv/device_profile.h"
#include "dpa4/gpu/nv/segment_sum.h"
#include "dpa4/gpu/nv/sezm_mixer_layout.cuh"
#include "launch.h"

namespace {

// Both directions and the Python capability query use the same shape table.
struct ConvShapeEntry {
  int lmax;
  int focus_dim;
  bool (*fits)(const dpa4::ConvArgs&);
  decltype(&dpa4::conv_forward_launch<1, 32>) forward;
  decltype(&dpa4::conv_backward_launch<1, 32>) backward;
};

template <int L, int CF>
bool conv_fits(const dpa4::ConvArgs& args) {
  // The adjoint stages an additional Wigner gradient per edge. Any tile
  // that fits the adjoint can execute the forward projection as well.
  const int limit = deepmd::current_device_caps().max_smem_optin;
  return dpa4::with_conv_tile<L, CF, true>(args, [limit](auto tile, int bytes) {
    return bytes + sizeof(dpa4::ConvEdgeIndices<decltype(tile)>) <= limit;
  });
}

const ConvShapeEntry* find_shape(int64_t lmax, int64_t focus_dim) {
  static constexpr ConvShapeEntry shapes[] = {
#define DPA4_CONV(L, CF)                                        \
  {L, CF, &conv_fits<L, CF>, &dpa4::conv_forward_launch<L, CF>, \
   &dpa4::conv_backward_launch<L, CF>},
#include "shapes.def"
#undef DPA4_CONV
  };
  for (const auto& shape : shapes) {
    if (lmax == shape.lmax && focus_dim == shape.focus_dim) {
      return &shape;
    }
  }
  return nullptr;
}

int degree_columns(int lmax, int c_wide, int rank) {
  return rank == 0 ? (lmax + 1) * c_wide
                   : dpa4_sezm_kernels::compact_columns(lmax, rank);
}

bool conv_supported(int64_t lmax,
                    int64_t focus_dim,
                    int64_t n_focus,
                    int64_t rank,
                    bool parity) {
  const auto* shape = find_shape(lmax, focus_dim);
  if (!shape || rank < 0 || n_focus <= 0) {
    return false;
  }
  dpa4::ConvArgs args{};
  args.rank = rank;
  args.parity = parity;
  args.kc_len = degree_columns(lmax, n_focus * focus_dim, rank);
  return shape->fits(args);
}

/// Runtime configuration of one convolution, resolved from the arguments.
struct ConvConfig {
  const ConvShapeEntry* shape;
  int n_focus;
  int n_layers;
  int rank;
  int kc_len;
  int c_wide;
  int dim;
  int row;
  long n_edge;
  int n_node;
};

ConvConfig resolve_config(const torch::Tensor& x,
                          const torch::Tensor& runs,
                          const torch::Tensor& kc,
                          const torch::Tensor& cb,
                          const torch::Tensor& w0,
                          const torch::Tensor& w1,
                          const torch::Tensor& gw,
                          const torch::Tensor& head_gate,
                          const torch::Tensor& rescale,
                          int64_t lmax,
                          int64_t focus_dim,
                          int64_t rank,
                          const char* what) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kFloat, what,
              ": x must be cuda fp32");
  TORCH_CHECK(x.dim() == 3, what, ": x must be (N, D, C_wide)");
  const auto* shape = find_shape(lmax, focus_dim);
  TORCH_CHECK(shape, what, ": no instantiation for lmax=", lmax,
              " focus_dim=", focus_dim);
  TORCH_CHECK(rank >= 0, what, ": rank must be non-negative");
  const auto dev = x.device();
  TORCH_CHECK(runs.device() == dev && runs.scalar_type() == torch::kFloat &&
                  runs.dim() == 2,
              what, ": runs must be cuda fp32 (E, NW)");
  TORCH_CHECK(
      kc.device() == dev && kc.scalar_type() == torch::kFloat && kc.dim() == 2,
      what, ": kc must be cuda fp32 (E, kc_len)");
  TORCH_CHECK(w0.dim() == 5, what,
              ": expected five-dimensional packed weights");
  ConvConfig c{};
  c.shape = shape;
  c.c_wide = static_cast<int>(x.size(2));
  c.n_focus = c.c_wide / shape->focus_dim;
  c.n_layers = static_cast<int>(w0.size(1));
  c.rank = static_cast<int>(rank);
  c.n_edge = runs.size(0);
  c.kc_len = static_cast<int>(kc.size(1));
  c.dim = (lmax + 1) * (lmax + 1);
  c.row = (3 * lmax + 1) * focus_dim;
  c.n_node = static_cast<int>(x.size(0));
  TORCH_CHECK(x.size(1) == c.dim, what,
              ": x degree extent does not match lmax");
  TORCH_CHECK(c.n_focus > 0 && c.c_wide == c.n_focus * focus_dim, what,
              ": C_wide must be a positive multiple of focus_dim");
  TORCH_CHECK(c.n_node > 0 || c.n_edge == 0, what,
              ": an empty node set cannot have edges");
  TORCH_CHECK(c.n_layers >= 2, what,
              ": the stack needs at least one gated layer");
  // Weight panels issue 16-byte asynchronous copies from global memory, so
  // each packed weight tensor must start on a float4 boundary.
  const auto packed = [&](const torch::Tensor& w, int layers,
                          int64_t elements) {
    return w.device() == dev && w.scalar_type() == torch::kFloat &&
           w.is_contiguous() &&
           w.sizes() ==
               at::IntArrayRef({2, layers, c.n_focus, elements / 4, 4}) &&
           reinterpret_cast<std::uintptr_t>(w.data_ptr<float>()) %
                   alignof(float4) ==
               0;
  };
  const int64_t m0 = (lmax + 1) * focus_dim;
  const int64_t m1 = lmax * focus_dim;
  TORCH_CHECK(packed(w0, c.n_layers, m0 * m0) &&
                  (packed(w1, c.n_layers, m1 * m1) ||
                   packed(w1, c.n_layers, 4 * m1 * m1)) &&
                  packed(gw, c.n_layers - 1, focus_dim * m1),
              what,
              ": expected 16-byte-aligned contiguous cuda fp32 forward and "
              "transpose weights (2, layers, focus, matrix elements / 4, 4)");
  TORCH_CHECK(runs.size(1) == 3L * c.dim - 2, what,
              ": the packed runs must be (E, NW)");
  TORCH_CHECK(kc.size(0) == c.n_edge, what,
              ": the degree kernel must be edge major");
  const int expect_kc = degree_columns(lmax, c.c_wide, c.rank);
  TORCH_CHECK(c.kc_len == expect_kc, what, ": degree-kernel width ", c.kc_len,
              " does not match rank ", c.rank, ", expected ", expect_kc);
  TORCH_CHECK(
      c.rank == 0 || (cb.device() == dev && cb.scalar_type() == torch::kFloat &&
                      cb.sizes() == at::IntArrayRef({c.rank, c.c_wide})),
      what, ": channel basis must be cuda fp32 (rank, C_wide)");
  TORCH_CHECK(
      head_gate.device() == dev && head_gate.scalar_type() == torch::kFloat &&
          head_gate.sizes() == at::IntArrayRef({c.n_node, c.n_focus, 1}),
      what, ": head gate must be cuda fp32 (N, F, 1)");
  TORCH_CHECK(rescale.device() == dev &&
                  rescale.scalar_type() == torch::kFloat &&
                  rescale.dim() == 1 && rescale.size(0) == c.dim,
              what, ": rescale must be cuda fp32 (D,)");
  return c;
}

/// Validate an endpoint index vector against the edge count and node device.
void check_peer(const torch::Tensor& peer,
                const ConvConfig& c,
                c10::Device device,
                const char* what) {
  TORCH_CHECK(peer.device() == device &&
                  (peer.scalar_type() == torch::kLong ||
                   peer.scalar_type() == torch::kInt) &&
                  peer.dim() == 1 && peer.size(0) == c.n_edge,
              what, ": endpoint indices must be cuda int32 or int64 (E,)");
}

/// Validate one precomputed CSR view of an endpoint array.
void check_csr(const torch::Tensor& order,
               const torch::Tensor& row_ptr,
               const ConvConfig& c,
               c10::Device device,
               const char* what) {
  TORCH_CHECK(order.device() == device && order.scalar_type() == torch::kLong &&
                  order.dim() == 1 && order.size(0) == c.n_edge,
              what, ": the CSR permutation must be cuda int64 (E,)");
  TORCH_CHECK(row_ptr.device() == device &&
                  row_ptr.scalar_type() == torch::kLong && row_ptr.dim() == 1 &&
                  row_ptr.size(0) == c.n_node + 1,
              what, ": the CSR row pointer must be cuda int64 (N + 1,)");
}

/// Validate the destination operand of a two-source message against ``x``.
void check_destination(const torch::Tensor& x,
                       const torch::Tensor& x_dst,
                       const char* what) {
  TORCH_CHECK(x_dst.sizes() == x.sizes() &&
                  x_dst.scalar_type() == x.scalar_type() &&
                  x_dst.device() == x.device(),
              what, ": x_dst must match x in shape, dtype and device");
}

/// Fill the argument block shared by both directions.
dpa4::ConvArgs make_args(const ConvConfig& c,
                         const torch::Tensor& x,
                         const torch::Tensor& order,
                         const torch::Tensor& row_ptr,
                         const torch::Tensor& peer,
                         const torch::Tensor& runs,
                         const torch::Tensor& kc,
                         const torch::Tensor& cb,
                         const torch::Tensor& w0,
                         const torch::Tensor& w1,
                         const torch::Tensor& gw,
                         const torch::Tensor& head_gate,
                         const torch::Tensor& rescale,
                         torch::Tensor& z_all) {
  dpa4::ConvArgs a{};
  a.x = x.data_ptr<float>();
  a.order = order.data_ptr<int64_t>();
  a.row_ptr = row_ptr.data_ptr<int64_t>();
  a.peer = peer.data_ptr<int64_t>();
  a.runs = runs.data_ptr<float>();
  a.kc = kc.data_ptr<float>();
  a.cb = c.rank == 0 ? nullptr : cb.data_ptr<float>();
  a.w0 = w0.data_ptr<float>();
  a.w1 = w1.data_ptr<float>();
  const int64_t order_width = c.shape->lmax * c.shape->focus_dim;
  a.parity = w1.size(3) * 4 == order_width * order_width;
  a.gw = gw.data_ptr<float>();
  a.head_gate = head_gate.data_ptr<float>();
  a.rescale = rescale.data_ptr<float>();
  a.z_all = z_all.data_ptr<float>();
  a.n_edge = c.n_edge;
  a.x_sn = static_cast<int>(x.stride(0));
  a.x_sd = static_cast<int>(x.stride(1));
  a.n_focus = c.n_focus;
  a.n_layers = c.n_layers;
  a.rank = c.rank;
  a.kc_len = c.kc_len;
  a.c_wide = c.c_wide;
  return a;
}

/// Point the kernels at the destination operand of a two-source message.
void bind_destination(dpa4::ConvArgs& a, const torch::Tensor& x_dst) {
  if (!x_dst.defined()) {
    return;
  }
  a.x_dst = x_dst.data_ptr<float>();
  a.xd_sn = static_cast<int>(x_dst.stride(0));
  a.xd_sd = static_cast<int>(x_dst.stride(1));
}

/// The source CSR and destination indices are saved for the adjoint.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
conv_forward(torch::Tensor x,
             const c10::optional<torch::Tensor>& destination,
             torch::Tensor src,
             torch::Tensor /*dst*/,
             torch::Tensor dst_order,
             torch::Tensor dst_rowptr,
             torch::Tensor /*src_order*/,
             torch::Tensor /*src_rowptr*/,
             torch::Tensor runs,
             torch::Tensor kc,
             torch::Tensor cb,
             torch::Tensor w0,
             torch::Tensor w1,
             torch::Tensor gw,
             torch::Tensor q,
             torch::Tensor k,
             torch::Tensor logit_w,
             torch::Tensor null_logit,
             torch::Tensor env,
             torch::Tensor rad0,
             torch::Tensor fscale,
             torch::Tensor head_gate,
             torch::Tensor rescale,
             int64_t lmax,
             int64_t focus_dim,
             int64_t rank) {
  auto x_dst = destination.value_or(torch::Tensor());
  const at::cuda::OptionalCUDAGuard device_guard(x.device());
  const ConvConfig c =
      resolve_config(x, runs, kc, cb, w0, w1, gw, head_gate, rescale, lmax,
                     focus_dim, rank, "dpa4_so2_conv");
  const auto dev = x.device();
  if (x_dst.defined()) {
    check_destination(x, x_dst, "dpa4_so2_conv");
  }
  check_peer(src, c, dev, "dpa4_so2_conv");
  check_csr(dst_order, dst_rowptr, c, dev, "dpa4_so2_conv");
  TORCH_CHECK(q.device() == dev && q.scalar_type() == torch::kFloat &&
                  q.sizes() == at::IntArrayRef({c.n_node, c.c_wide}) &&
                  k.device() == dev && k.scalar_type() == torch::kFloat &&
                  k.sizes() == at::IntArrayRef({c.n_node, c.c_wide}),
              "dpa4_so2_conv: q and k must be cuda fp32 (N, C_wide)");
  TORCH_CHECK(
      logit_w.device() == dev && logit_w.scalar_type() == torch::kFloat &&
          logit_w.sizes() ==
              at::IntArrayRef({c.n_focus, c.shape->focus_dim, 1}),
      "dpa4_so2_conv: the logit projection must be cuda fp32 (F, Cf, 1)");
  TORCH_CHECK(null_logit.device() == dev &&
                  null_logit.scalar_type() == torch::kFloat &&
                  null_logit.sizes() == at::IntArrayRef({c.n_focus, 1}),
              "dpa4_so2_conv: the null logit must be cuda fp32 (F, 1)");
  TORCH_CHECK(env.device() == dev && env.scalar_type() == torch::kFloat &&
                  env.dim() == 1 && env.size(0) == c.n_edge,
              "dpa4_so2_conv: the envelope must be cuda fp32 (E,)");
  TORCH_CHECK(
      rad0.device() == dev && rad0.scalar_type() == torch::kFloat &&
          rad0.sizes() == at::IntArrayRef({c.n_edge, c.c_wide}),
      "dpa4_so2_conv: the radial scalar row must be cuda fp32 (E, C_wide)");
  const bool has_fscale = fscale.numel() > 0;
  TORCH_CHECK(
      has_fscale
          ? (fscale.device() == dev && fscale.scalar_type() == torch::kFloat &&
             fscale.sizes() == at::IntArrayRef({c.n_edge, c.n_focus}))
          : ((fscale.dim() == 1 && fscale.size(0) == 0) ||
             fscale.sizes() == at::IntArrayRef({c.n_edge, c.n_focus})),
      "dpa4_so2_conv: the weight scale must be cuda fp32 (E, F) or empty");

  auto out = torch::empty({c.n_node, c.dim, c.c_wide}, x.options());
  auto alpha = torch::empty({c.n_edge, c.n_focus, 1}, x.options());
  auto pre_gate = torch::empty_like(out);
  // One slot per layer: the gated layers keep their pre-activation and the
  // identity layer keeps the finished activation the backward starts from.
  auto z_all =
      torch::empty({c.n_layers, c.n_edge, c.n_focus, c.row}, x.options());
  if (c.n_node <= 0) {
    return {out, alpha, pre_gate, z_all};
  }

  x = x.contiguous();
  if (x_dst.defined()) {
    x_dst = x_dst.contiguous();
  }
  src = src.scalar_type() == torch::kLong ? src.contiguous()
                                          : src.to(torch::kLong).contiguous();
  runs = runs.contiguous();
  kc = kc.contiguous();
  if (c.rank > 0) {
    cb = cb.contiguous();
  }
  q = q.contiguous();
  k = k.contiguous();
  logit_w = logit_w.contiguous();
  null_logit = null_logit.contiguous();
  env = env.contiguous();
  rad0 = rad0.contiguous();
  if (has_fscale) {
    fscale = fscale.contiguous();
  }
  head_gate = head_gate.contiguous();
  rescale = rescale.contiguous();
  auto order = dst_order.contiguous();
  auto row_ptr = dst_rowptr.contiguous();

  auto stream = at::cuda::getCurrentCUDAStream();
  auto args = make_args(c, x, order, row_ptr, src, runs, kc, cb, w0, w1, gw,
                        head_gate, rescale, z_all);
  bind_destination(args, x_dst);
  args.q = q.data_ptr<float>();
  args.k = k.data_ptr<float>();
  args.logit_w = logit_w.data_ptr<float>();
  args.null_logit = null_logit.data_ptr<float>();
  args.env = env.data_ptr<float>();
  args.kc0 = rad0.data_ptr<float>();
  args.fscale = has_fscale ? fscale.data_ptr<float>() : nullptr;
  args.alpha_out = alpha.data_ptr<float>();
  args.inv_sqrt_ch = 1.0f / std::sqrt(static_cast<float>(c.shape->focus_dim));
  c.shape->forward(args, c.n_node, out.data_ptr<float>(),
                   pre_gate.data_ptr<float>(), stream);
  return {out, alpha, pre_gate, z_all};
}

/// Only a two-source message reduces the destination cotangent.
std::tuple<torch::Tensor,
           torch::Tensor,
           torch::Tensor,
           torch::Tensor,
           torch::Tensor>
conv_backward(torch::Tensor grad_out,
              torch::Tensor z_all,
              torch::Tensor x,
              const c10::optional<torch::Tensor>& destination,
              torch::Tensor dst,
              torch::Tensor src_order,
              torch::Tensor src_rowptr,
              const c10::optional<torch::Tensor>& dst_order,
              const c10::optional<torch::Tensor>& dst_rowptr,
              torch::Tensor runs,
              torch::Tensor kc,
              torch::Tensor cb,
              torch::Tensor w0,
              torch::Tensor w1,
              torch::Tensor gw,
              torch::Tensor alpha,
              torch::Tensor head_gate,
              torch::Tensor rescale,
              int64_t lmax,
              int64_t focus_dim,
              int64_t rank) {
  auto x_dst = destination.value_or(torch::Tensor());
  const at::cuda::OptionalCUDAGuard device_guard(x.device());
  const ConvConfig c =
      resolve_config(x, runs, kc, cb, w0, w1, gw, head_gate, rescale, lmax,
                     focus_dim, rank, "dpa4_so2_conv_backward");
  const auto dev = x.device();
  TORCH_CHECK(alpha.device() == dev && alpha.scalar_type() == torch::kFloat &&
                  alpha.sizes() == at::IntArrayRef({c.n_edge, c.n_focus, 1}),
              "dpa4_so2_conv_backward: alpha must be cuda fp32 (E, F, 1)");
  TORCH_CHECK(
      grad_out.device() == dev && grad_out.scalar_type() == torch::kFloat &&
          grad_out.sizes() == x.sizes(),
      "dpa4_so2_conv_backward: grad_out must be cuda fp32 (N, D, C_wide)");
  TORCH_CHECK(
      z_all.device() == dev && z_all.scalar_type() == torch::kFloat &&
          z_all.sizes() ==
              at::IntArrayRef({c.n_layers, c.n_edge, c.n_focus, c.row}),
      "dpa4_so2_conv_backward: z_all must be cuda fp32 (n_layers, E, F, ROW)");
  check_peer(dst, c, dev, "dpa4_so2_conv_backward");
  check_csr(src_order, src_rowptr, c, dev, "dpa4_so2_conv_backward");
  if (x_dst.defined()) {
    check_destination(x, x_dst, "dpa4_so2_conv_backward");
    TORCH_CHECK(
        dst_order && dst_rowptr,
        "dpa4_so2_conv_backward: x_dst requires the destination CSR view");
    check_csr(*dst_order, *dst_rowptr, c, dev, "dpa4_so2_conv_backward");
  }

  // Each source segment writes its entire node row. Run and degree-kernel
  // cotangents accumulate across focus streams.
  auto g_x = torch::empty(x.sizes(), x.options());
  auto g_runs = torch::zeros(runs.sizes(), runs.options());
  auto g_kc = torch::zeros(kc.sizes(), kc.options());
  auto g_alpha = torch::empty(alpha.sizes(), alpha.options());
  // Every edge belongs to exactly one source segment, which writes each of
  // its rows once, so the per-edge cotangent needs no zero fill.
  torch::Tensor g_edge;
  if (x_dst.defined()) {
    g_edge = torch::empty({c.n_edge, c.dim, c.c_wide}, x.options());
  }
  if (c.n_node <= 0) {
    return {g_x,
            x_dst.defined() ? torch::empty_like(g_x)
                            : torch::empty({0}, x.options()),
            g_runs, g_kc, g_alpha};
  }

  x = x.contiguous();
  if (x_dst.defined()) {
    x_dst = x_dst.contiguous();
  }
  grad_out = grad_out.contiguous();
  z_all = z_all.contiguous();
  dst = dst.scalar_type() == torch::kLong ? dst.contiguous()
                                          : dst.to(torch::kLong).contiguous();
  runs = runs.contiguous();
  kc = kc.contiguous();
  if (c.rank > 0) {
    cb = cb.contiguous();
  }
  alpha = alpha.contiguous();
  head_gate = head_gate.contiguous();
  rescale = rescale.contiguous();
  auto order = src_order.contiguous();
  auto row_ptr = src_rowptr.contiguous();
  auto stream = at::cuda::getCurrentCUDAStream();
  auto args = make_args(c, x, order, row_ptr, dst, runs, kc, cb, w0, w1, gw,
                        head_gate, rescale, z_all);
  bind_destination(args, x_dst);
  if (g_edge.defined()) {
    args.g_edge = g_edge.data_ptr<float>();
  }
  args.alpha = alpha.data_ptr<float>();
  c.shape->backward(args, c.n_node, grad_out.data_ptr<float>(),
                    args.w0 + w0.stride(0), args.w1 + w1.stride(0),
                    args.gw + gw.stride(0), g_x.data_ptr<float>(),
                    g_runs.data_ptr<float>(), g_kc.data_ptr<float>(),
                    g_alpha.data_ptr<float>(), stream);
  // Destination segments accumulate the per-edge rows in stable order.
  auto g_x_dst = x_dst.defined()
                     ? dpa4::segment_sum_csr(g_edge, *dst_order, *dst_rowptr)
                     : torch::empty({0}, x.options());
  return {g_x, g_x_dst, g_runs, g_kc, g_alpha};
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(deepmd, m) {
  m.def(
      "dpa4_so2_conv(Tensor x, Tensor? x_dst, Tensor src, Tensor dst, "
      "Tensor dst_order, Tensor dst_rowptr, Tensor src_order, "
      "Tensor src_rowptr, Tensor runs, Tensor kc, Tensor cb, Tensor w0, "
      "Tensor w1, Tensor gw, Tensor q, Tensor k, Tensor logit_w, "
      "Tensor null_logit, Tensor env, Tensor rad0, Tensor fscale, "
      "Tensor head_gate, Tensor rescale, int lmax, int focus_dim, int rank) "
      "-> (Tensor out, Tensor alpha, Tensor pre_gate, Tensor z_all)");
  m.impl("dpa4_so2_conv", torch::kCUDA, &conv_forward);
  m.def(
      "dpa4_so2_conv_backward(Tensor grad_out, Tensor z_all, Tensor x, "
      "Tensor? x_dst, Tensor dst, Tensor src_order, Tensor src_rowptr, "
      "Tensor? dst_order, Tensor? dst_rowptr, Tensor runs, "
      "Tensor kc, Tensor cb, Tensor w0, Tensor w1, Tensor gw, Tensor alpha, "
      "Tensor head_gate, Tensor rescale, int lmax, int focus_dim, int rank) "
      "-> (Tensor g_x, Tensor g_x_dst, Tensor g_runs, Tensor g_kc, "
      "Tensor g_alpha)");
  m.impl("dpa4_so2_conv_backward", torch::kCUDA, &conv_backward);
  m.def(
      "dpa4_so2_conv_supported(int lmax, int focus_dim, int n_focus, "
      "int rank, bool parity) -> bool",
      &conv_supported);
  m.def("dpa4_fp32_ridge() -> float", &deepmd::fp32_ridge);
}

namespace dpa4 {

/// Fail with the shape, the requested size and the CUDA error of one launch
/// step of the fused convolution.
void report_launch_failure(int lmax, int focus_dim, int bytes, int error) {
  const auto& raw = deepmd::current_device_caps().raw;
  TORCH_CHECK(
      false, "dpa4_so2_conv: launching degree ", lmax, " at focus width ",
      focus_dim, " with ", bytes,
      " bytes of dynamic shared memory (device opt-in limit ", raw.smem_optin,
      ", query ", cudaGetErrorString(raw.smem_optin_status),
      ") failed: ", cudaGetErrorString(static_cast<cudaError_t>(error)));
}

}  // namespace dpa4
