// SPDX-License-Identifier: LGPL-3.0-or-later
//
// One operator evaluates the SO(2) value path. It uses a resident tile
// or composes rotation, competition and mixing kernels.
//
// Each edge follows the same computation:
//
//   1. rotate to the local frame over the structural block-diagonal
//      non-zeros of the Wigner-D matrix (m-major reduced rows |m| <= 1);
//      a two-source message first adds the destination row of a second node
//      operand to the gathered source row,
//   2. apply the edge-conditioned radial degree mixing,
//   3. form the cross-focus competition weight from the l = 0 scalars
//      (identity pass-through, optional per-focus RMS normalization with
//      learnable scales, linear head, tempered softmax, label smoothing);
//      the whole head, its parameters ``w_fc`` / ``fc_bias`` /
//      ``norm_scale`` included, is differentiated in closed form to both
//      orders inside the operator,
//   4. run every gated mixing layer (block GEMMs against the stacked
//      weights, sigmoid gates from the scalar rows, SiLU on the scalars,
//      residual accumulation),
//   5. apply the final identity layer and store edge-major, scaled by the
//      competition weight.
//
// The resident kernel holds inter-layer activations in shared memory.
// Both paths retain the pre-activations and inputs to each projection.
// Backward recomputes the initial rotation from the node inputs and Wigner
// runs. The competition derivative uses the final sum before scaling.

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/csrc/autograd/node.h>
#include <torch/library.h>

#include <algorithm>
#include <tuple>
#include <utility>

#include "device/nv/dispatch/launch_check.h"
#include "device/nv/dpa4/rows/segment_sum.h"
#include "device/nv/dpa4/so2_value/mixing.cuh"
#include "device/nv/registration/operators.h"
// Generated shards instantiate the resident forward kernel by degree and dtype.
#include "instantiate.cuh"

using namespace dpa4_sezm_kernels;

namespace {

// Working dtypes this build compiles, as named in the input errors.
constexpr const char* kWorkingDtypes =
    DEEPMD_ENABLE_DPA4_FP64
        ? "float32, bfloat16 or float64"
        : "float32 or bfloat16 (float64 requires a build with "
          "DEEPMD_ENABLE_DPA4_FP64=ON)";

// Validate the compact degree kernel width and packed channel-basis rows
// against the shared layout formulas.
inline void check_mixer_layout(int64_t n_edge,
                               int64_t c_wide,
                               const at::Tensor& kc,
                               const at::Tensor& cb,
                               int64_t lmax,
                               int64_t rank,
                               const char* who) {
  TORCH_CHECK(c_wide > 0, who, ": channel width must be positive");
  if (rank == 0) {
    const bool valid_kc =
        kc.sizes() == at::IntArrayRef({n_edge, lmax + 1, c_wide}) ||
        kc.sizes() == at::IntArrayRef({n_edge, (lmax + 1) * c_wide});
    TORCH_CHECK(valid_kc, who,
                ": a mixer-free block expects kc with shape "
                "(E, lmax + 1, C_wide) or (E, (lmax + 1) * C_wide)");
    return;
  }
  const bool valid_cb =
      (cb.dim() == 1 && cb.size(0) == rank * c_wide) ||
      (cb.dim() == 2 && cb.size(0) == rank && cb.size(1) == c_wide);
  TORCH_CHECK(valid_cb, who,
              ": the channel basis must have shape (rank * C_wide,) or "
              "(rank, C_wide)");
  const int64_t columns = compact_columns((int)lmax, (int)rank);
  const bool valid_kc =
      kc.sizes() == at::IntArrayRef({n_edge, columns}) ||
      kc.sizes() == at::IntArrayRef({n_edge, columns / rank, rank});
  TORCH_CHECK(valid_kc, who, ": the compact degree kernel must have shape (E, ",
              columns, ") or (E, ", columns / rank, ", ", rank, ")");
}
// Every internal rotation receives validated, contiguous mixer operands.
// The packed runs are already contiguous at the operator boundary.
struct ValueInputs {
  at::Tensor kc, cb;
  int cf;
  bool has_bias, has_norm;
};

ValueInputs prepare_value_inputs(const at::Tensor& x,
                                 const at::Tensor& src,
                                 const at::Tensor& runs,
                                 const at::Tensor& kc,
                                 const at::Tensor& cb,
                                 const at::Tensor& w0,
                                 const at::Tensor& w1,
                                 const at::Tensor& gw,
                                 const c10::optional<at::Tensor>& w_fc,
                                 const c10::optional<at::Tensor>& fc_bias,
                                 const c10::optional<at::Tensor>& norm_scale,
                                 int64_t lmax,
                                 int64_t n_focus,
                                 int64_t rank,
                                 bool apply_alpha,
                                 double softmax_tau,
                                 double label_smoothing,
                                 double norm_eps,
                                 const char* who) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 3, who, ": x must be (N, D, C_wide)");
  const at::ScalarType dtype = x.scalar_type();
  TORCH_CHECK(dtype == at::kFloat || dtype == at::kBFloat16 ||
                  (DEEPMD_ENABLE_DPA4_FP64 && dtype == at::kDouble),
              who, ": x must be ", kWorkingDtypes, ", got ", dtype);
  switch (lmax) {
#define DPA4_DEGREE(L) case L:
#include "device/nv/dpa4/rows/degrees.def"
#undef DPA4_DEGREE
    break;
    default:
      TORCH_CHECK(false, who, ": unsupported lmax ", lmax);
  }
  switch (rank) {
#define DPA4_RANK(R) case R:
#include "device/nv/dpa4/rows/ranks.def"
#undef DPA4_RANK
    break;
    default:
      TORCH_CHECK(false, who, ": unsupported rank ", rank);
  }
  TORCH_CHECK(1 <= n_focus && n_focus <= kMaxFocus, who,
              ": unsupported focus count");
  TORCH_CHECK(x.size(1) == (lmax + 1) * (lmax + 1), who,
              ": x degree dimension does not match lmax");
  TORCH_CHECK(x.size(2) > 0 && x.size(2) % n_focus == 0, who,
              ": channel width must split into the focus streams");
  TORCH_CHECK(x.size(2) <= kNarrowChannelLanes ||
                  (lmax == kWideDegree && x.size(2) <= kWideChannelLanes),
              who, ": channel width exceeds the supported block lane count");
  TORCH_CHECK(src.dim() == 1 && src.scalar_type() == at::kLong &&
                  src.device() == x.device(),
              who, ": src must be an int64 vector on the node device");
  TORCH_CHECK(x.size(0) > 0 || src.size(0) == 0, who,
              ": an empty node set cannot have edges");
  const int64_t dim = (lmax + 1) * (lmax + 1);
  TORCH_CHECK(runs.device() == x.device() && runs.scalar_type() == dtype &&
                  runs.is_contiguous() && runs.dim() == 2 &&
                  runs.size(0) == src.size(0) && runs.size(1) == 3 * dim - 2,
              who, ": runs must be contiguous (E, 3 * DIM - 2) matching x");
  TORCH_CHECK(kc.device() == x.device() && kc.scalar_type() == dtype &&
                  kc.dim() >= 1 && kc.size(0) == src.size(0),
              who,
              ": degree kernel must match the node device, dtype and edges");
  TORCH_CHECK(
      cb.device() == x.device() && (rank == 0 || cb.scalar_type() == dtype),
      who, ": channel basis must match the node device and dtype");
  check_mixer_layout(src.size(0), x.size(2), kc, cb, lmax, rank, who);
  const int cf = static_cast<int>(x.size(2) / n_focus);
  TORCH_CHECK(gw.dim() == 4, who, ": gate weights must have four axes");
  const int64_t n_layers = gw.size(0) + 1;
  const int64_t m0 = (lmax + 1) * cf;
  const int64_t lg = lmax * cf;
  const auto matches = [&](const at::Tensor& value, at::IntArrayRef shape) {
    return value.sizes() == shape && value.device() == x.device() &&
           value.scalar_type() == dtype;
  };
  TORCH_CHECK(matches(w0, {n_layers, n_focus, m0, m0}) &&
                  (matches(w1, {n_layers, n_focus, lg, lg}) ||
                   matches(w1, {n_layers, n_focus, 2 * lg, 2 * lg})) &&
                  matches(gw, {n_layers - 1, n_focus, cf, lg}),
              who,
              ": expected one block per gated layer and a final identity "
              "layer with matching focus and order widths");
  const bool has_bias = apply_alpha && fc_bias.has_value();
  const bool has_norm = apply_alpha && norm_scale.has_value();
  TORCH_CHECK(!apply_alpha || (w_fc && matches(*w_fc, {cf, n_focus})), who,
              ": competition weights must be (Cf, n_focus)");
  TORCH_CHECK(!has_bias || matches(*fc_bias, {n_focus}), who,
              ": competition bias must be (n_focus,) matching x");
  TORCH_CHECK(
      !has_norm || (matches(*norm_scale, {n_focus, cf}) && norm_eps > 0), who,
      ": norm_scale must be (n_focus, Cf) with positive norm_eps");
  TORCH_CHECK(softmax_tau > 0.0, who, ": softmax_tau must be positive");
  TORCH_CHECK(0.0 <= label_smoothing && label_smoothing < 1.0, who,
              ": label_smoothing must be in [0, 1)");
  return {kc.contiguous(), rank > 0 ? cb.contiguous() : cb, cf, has_bias,
          has_norm};
}

template <typename F>
void dispatch_l_sc(int64_t lmax, const F& f) {
  switch (lmax) {
#define DPA4_DEGREE(L)                   \
  case L:                                \
    f(std::integral_constant<int, L>{}); \
    break;
#include "device/nv/dpa4/rows/degrees.def"
#undef DPA4_DEGREE
    default:
      TORCH_CHECK(false, "sezm_so2_value_fwd: unsupported lmax");
  }
}

// ---------------------------------------------------------------------------
// Dual-source operand. A two-source message adds the destination rows of a
// second node tensor to the gathered source rows before the rotation:
//
//   x_in[e] = x[src[e]] + x_dst[dst[e]]
//
// A common edge cotangent then reduces to each endpoint over its own CSR.
// ---------------------------------------------------------------------------
using dpa4_sezm::EdgeOperand;

void check_destination(const at::Tensor& x,
                       const at::Tensor& src,
                       const c10::optional<at::Tensor>& x_dst,
                       const c10::optional<at::Tensor>& dst,
                       const char* who) {
  if (!x_dst.has_value()) {
    return;
  }
  TORCH_CHECK(dst.has_value(), who, ": x_dst requires the destination index");
  TORCH_CHECK(x_dst->sizes() == x.sizes() &&
                  x_dst->scalar_type() == x.scalar_type() &&
                  x_dst->device() == x.device(),
              who, ": x_dst must match x in shape, dtype and device");
  TORCH_CHECK(dst->device() == x.device(), who,
              ": endpoint indices must share the node device");
  TORCH_CHECK(dst->scalar_type() == at::kLong && dst->dim() == 1 &&
                  dst->size(0) == src.size(0),
              who, ": dst must be int64 with one index per edge");
}

void check_endpoint_csr(const at::Tensor& x,
                        int64_t n_edge,
                        const at::Tensor& src_order,
                        const at::Tensor& src_rowptr,
                        const c10::optional<at::Tensor>& x_dst,
                        const c10::optional<at::Tensor>& dst_order,
                        const c10::optional<at::Tensor>& dst_rowptr,
                        const char* who) {
  dpa4::check_csr(src_order, src_rowptr, n_edge, x.size(0), x.device(), who);
  if (x_dst) {
    TORCH_CHECK(dst_order && dst_rowptr, who,
                ": x_dst requires the destination CSR view");
    dpa4::check_csr(*dst_order, *dst_rowptr, n_edge, x.size(0), x.device(),
                    who);
  }
}

void check_saved_surfaces(const at::Tensor& grad_x_local,
                          const at::Tensor& unscaled,
                          const at::Tensor& z_all,
                          bool apply_alpha,
                          const at::Tensor& probability,
                          const at::Tensor& x,
                          int64_t n_edge,
                          int64_t n_focus,
                          int64_t n_gated,
                          int64_t row_w,
                          const char* who) {
  const auto dev = x.device();
  const auto dtype = x.scalar_type();
  const auto a_dtype = dpa4_sezm::alpha_dtype(dtype);
  const auto matches = [&](const at::Tensor& value, at::ScalarType dt,
                           at::IntArrayRef shape) {
    return value.device() == dev && value.scalar_type() == dt &&
           value.sizes() == shape;
  };
  TORCH_CHECK(matches(grad_x_local, dtype, {n_edge, n_focus, row_w}), who,
              ": grad_x_local must match (E, F, ROW) on the node device and "
              "dtype");
  TORCH_CHECK(
      matches(unscaled, a_dtype, {apply_alpha ? n_edge : 0, n_focus, row_w}),
      who, ": expected an unscaled competition input in accumulator precision");
  TORCH_CHECK(matches(z_all, dtype, {n_gated, n_focus, n_edge, row_w}), who,
              ": z_all must match (n_gated, F, E, ROW) on the node device and "
              "dtype");
  TORCH_CHECK(
      matches(probability, a_dtype, {n_edge, n_focus}), who,
      ": probability must match (E, F) in accumulator dtype on the node "
      "device");
}

EdgeOperand edge_operand(
    const at::Tensor& x,
    const at::Tensor& src,
    const c10::optional<at::Tensor>& x_dst,
    const c10::optional<at::Tensor>& dst,
    const char* who,
    const at::Tensor& h = {},
    const c10::optional<at::Tensor>& h_dst = c10::nullopt) {
  const auto channel_rows = [&](const at::Tensor& field) {
    if (!field.defined()) {
      return field;
    }
    TORCH_CHECK(field.sizes() == x.sizes() && field.device() == x.device() &&
                    field.scalar_type() == x.scalar_type(),
                who,
                ": node rows must match the feature shape, device "
                "and dtype");
    return field.stride(2) == 1 ? field : field.contiguous();
  };
  return {channel_rows(x),
          src.contiguous(),
          channel_rows(x_dst.value_or(at::Tensor())),
          x_dst ? dst->contiguous() : at::Tensor(),
          channel_rows(h),
          channel_rows(h_dst.value_or(at::Tensor()))};
}

// The single-table traversal consumes pre-gathered sums for channel widths
// above the paired launch bound and for a cotangent supplied at only one
// endpoint.
void prepare_rotation(EdgeOperand& operand, int64_t lmax) {
  if (!operand.destination.defined()) {
    return;
  }
  const int width = (int)operand.x.size(2);
  if (width <= paired_max_channels((int)lmax) &&
      (!operand.h.defined() || operand.h_destination.defined())) {
    return;
  }
  const auto gather = [&](const at::Tensor& src, const at::Tensor& dst) {
    auto edge = src.index_select(0, operand.index);
    if (dst.defined()) {
      edge.add_(dst.index_select(0, operand.destination_index));
    }
    return edge;
  };
  auto sum = gather(operand.x, operand.destination);
  auto h = operand.h.defined() ? gather(operand.h, operand.h_destination)
                               : at::Tensor();
  auto index = at::arange(operand.index.size(0), operand.index.options());
  operand = {sum, index, {}, {}, h, {}};
}

// Segment-sum per-edge node rows onto the destination nodes, or an empty
// placeholder for a one-sided call.
at::Tensor destination_reduce(const at::Tensor& rows,
                              const at::Tensor& x,
                              const c10::optional<at::Tensor>& x_dst,
                              const c10::optional<at::Tensor>& dst_order,
                              const c10::optional<at::Tensor>& dst_rowptr) {
  if (!x_dst.has_value()) {
    return at::empty({0}, x.options());
  }
  return dpa4::segment_sum_csr(rows, *dst_order, *dst_rowptr);
}

// ---------------------------------------------------------------------------
// Competition-head forward. One warp owns one focus of an edge and reduces
// the scalar-channel projection directly from the focus-major rotation output.
// An active competition norm folds its per-focus scales into the projection
// and rescales the logit by the inverse RMS of the gate row, accumulated in
// the same pass. The block normalizes at most four logits and stores
// probability in accumulator precision, float64 for double inputs and float32
// otherwise. The projection reads the gate slice directly.
// ---------------------------------------------------------------------------
template <typename scalar_t>
__global__ void competition_fwd_kernel(
    const scalar_t* __restrict__ u0,
    const scalar_t* __restrict__ w_fc,
    const scalar_t* __restrict__ bias,
    const scalar_t* __restrict__ norm_scale,
    typename acc_type<scalar_t>::type* __restrict__ probability,
    int64_t n_edge,
    int n_focus,
    int cf,
    int row_w,
    typename acc_type<scalar_t>::type inv_tau,
    bool has_bias,
    typename acc_type<scalar_t>::type norm_eps) {
  using acc_t = typename acc_type<scalar_t>::type;
  const int64_t edge = blockIdx.x;
  if (edge >= n_edge) {
    return;
  }

  const int focus = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  __shared__ acc_t logits[kMaxFocus];
  if (focus < n_focus) {
    const scalar_t* gate = u0 + ((int64_t)focus * n_edge + edge) * row_w;
    const acc_t logit =
        competition_logit(gate, w_fc, has_bias ? bias : nullptr, norm_scale,
                          focus, n_focus, cf, lane, norm_eps, inv_tau);
    if (lane == 0) {
      logits[focus] = logit;
    }
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    normalize_competition(logits, n_focus);
    for (int f = 0; f < n_focus; ++f) {
      probability[edge * n_focus + f] = logits[f];
    }
  }
}

// ---------------------------------------------------------------------------
// Competition-head backward. One block owns one edge, reconstructs the
// smoothed softmax derivative in double precision, and immediately consumes
// the logit gradient into the focus-major traversal gradient. With the
// competition norm active the logit is L = r S + b for the gate row g, with
// r = (mean(g^2) + eps)^{-1/2} and S = sum_i g_i s_i w_i, so the gate-slice
// gradient follows the Jacobian J_j = r s_j w_j - (r^3 S / cf) g_j; the
// identity norm degenerates to J_j = w_j. The optional (E, F) output is
// retained only for the parameter contractions; no (E, F, Cf) gate-gradient
// surface exists.
// ---------------------------------------------------------------------------
template <typename scalar_t>
__global__ void competition_bwd_kernel(
    scalar_t* __restrict__ grad_u0,
    const scalar_t* __restrict__ u0,
    const scalar_t* __restrict__ w_fc,
    const scalar_t* __restrict__ norm_scale,
    const typename acc_type<scalar_t>::type* __restrict__ probability,
    const typename acc_type<scalar_t>::type* __restrict__ grad_alpha_mix,
    const typename acc_type<scalar_t>::type* __restrict__ h_probability,
    double* __restrict__ grad_logit,
    int64_t n_edge,
    int n_focus,
    int cf,
    int row_w,
    double inv_tau,
    double label_smoothing,
    double norm_eps) {
  using acc_t = typename acc_type<scalar_t>::type;
  const int64_t edge = blockIdx.x;
  if (edge >= n_edge) {
    return;
  }

  __shared__ double gl_shared[kMaxFocus];
  __shared__ double r_shared[kMaxFocus];
  __shared__ double s_shared[kMaxFocus];
  if (norm_scale != nullptr) {
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int n_warps = (int)(blockDim.x >> 5);
    for (int focus = warp; focus < n_focus; focus += n_warps) {
      const scalar_t* gate = u0 + ((int64_t)focus * n_edge + edge) * row_w;
      double dot = 0.0;
      double sq = 0.0;
      for (int channel = lane; channel < cf; channel += 32) {
        const double v = (double)gate[channel];
        dot += v * (double)norm_scale[(int64_t)focus * cf + channel] *
               (double)w_fc[channel * n_focus + focus];
        sq += v * v;
      }
      for (int offset = 16; offset > 0; offset >>= 1) {
        dot += __shfl_down_sync(0xffffffff, dot, offset);
        sq += __shfl_down_sync(0xffffffff, sq, offset);
      }
      if (lane == 0) {
        r_shared[focus] = rsqrt(sq / (double)cf + norm_eps);
        s_shared[focus] = dot;
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    double p[kMaxFocus];
    double ga[kMaxFocus];
    double ga_mean = 0.0;
    const double smooth_scale = 1.0 - label_smoothing;
    for (int focus = 0; focus < n_focus; ++focus) {
      const int64_t row = edge * (int64_t)n_focus + focus;
      p[focus] = (double)probability[row];
      ga[focus] = (double)grad_alpha_mix[row] * smooth_scale;
      if (h_probability != nullptr) {
        ga[focus] += (double)h_probability[row];
      }
      ga_mean += ga[focus] * p[focus];
    }
    for (int focus = 0; focus < n_focus; ++focus) {
      const double gl = (ga[focus] - ga_mean) * p[focus] * inv_tau;
      gl_shared[focus] = gl;
      if (grad_logit != nullptr) {
        grad_logit[edge * (int64_t)n_focus + focus] = gl;
      }
    }
  }
  __syncthreads();

  for (int index = threadIdx.x; index < n_focus * cf; index += blockDim.x) {
    const int focus = index / cf;
    const int channel = index - focus * cf;
    const int64_t u_index = ((int64_t)focus * n_edge + edge) * row_w + channel;
    double jac = (double)w_fc[channel * n_focus + focus];
    if (norm_scale != nullptr) {
      const double r = r_shared[focus];
      jac = r * (double)norm_scale[(int64_t)focus * cf + channel] * jac -
            r * r * r * s_shared[focus] / (double)cf * (double)u0[u_index];
    }
    const acc_t gate = (acc_t)(gl_shared[focus] * jac);
    grad_u0[u_index] = (scalar_t)((acc_t)grad_u0[u_index] + gate);
  }
}

// ---------------------------------------------------------------------------
// Value span forward (rotation, degree mixing, competition, gated stack)
// ---------------------------------------------------------------------------
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
value_fwd(const at::Tensor& x,
          const at::Tensor& src,
          const at::Tensor& src_order,
          const at::Tensor& src_rowptr,
          const at::Tensor& runs,
          const at::Tensor& kc_in,
          const at::Tensor& cb_in,
          const c10::optional<at::Tensor>& w_fc,
          const c10::optional<at::Tensor>& fc_bias,
          const c10::optional<at::Tensor>& norm_scale,
          const at::Tensor& w0_in,
          const at::Tensor& w1_in,
          const at::Tensor& gw_in,
          int64_t lmax,
          int64_t n_focus,
          int64_t rank,
          bool apply_alpha,
          double softmax_tau,
          double label_smoothing,
          double norm_eps,
          const c10::optional<at::Tensor>& x_dst,
          const c10::optional<at::Tensor>& dst,
          const c10::optional<at::Tensor>& dst_order,
          const c10::optional<at::Tensor>& dst_rowptr) {
  const c10::cuda::OptionalCUDAGuard guard(x.device());
  const auto inputs = prepare_value_inputs(
      x, src, runs, kc_in, cb_in, w0_in, w1_in, gw_in, w_fc, fc_bias,
      norm_scale, lmax, n_focus, rank, apply_alpha, softmax_tau,
      label_smoothing, norm_eps, "sezm_so2_value_fwd");
  check_destination(x, src, x_dst, dst, "sezm_so2_value_fwd");
  const auto& kc = inputs.kc;
  const auto& cb = inputs.cb;
  const int cf = inputs.cf;
  const at::Tensor w0_all = w0_in.contiguous();
  const at::Tensor w1_all = w1_in.contiguous();
  const at::Tensor gw_all = gw_in.contiguous();
  const at::Tensor w_fc_t =
      apply_alpha ? w_fc->contiguous() : at::empty({0}, x.options());
  const at::Tensor fc_bias_t =
      inputs.has_bias ? fc_bias->contiguous() : at::empty({0}, x.options());
  const at::Tensor norm_scale_t =
      inputs.has_norm ? norm_scale->contiguous() : at::empty({0}, x.options());
  const int64_t n_edge = src.size(0);
  const int64_t row_w = (3 * lmax + 1) * cf;
  const int64_t n_gated = gw_all.size(0);
  const int lg = (int)lmax * cf;
  const auto alpha_opts =
      x.options().dtype(dpa4_sezm::alpha_dtype(x.scalar_type()));
  auto unscaled =
      at::empty({apply_alpha ? n_edge : 0, n_focus, row_w}, alpha_opts);
  const size_t acc_bytes =
      x.scalar_type() == at::kDouble ? sizeof(double) : sizeof(float);
  const size_t per_edge = ValueTile(n_focus, row_w, lg).elements * acc_bytes;
  const auto* properties = at::cuda::getCurrentDeviceProperties();
  const size_t smem_ceiling = std::max(properties->sharedMemPerBlock,
                                       properties->sharedMemPerBlockOptin);
  int te = 8;
  while (te > 1 && (size_t)te * per_edge > smem_ceiling) {
    te >>= 1;
  }
  const bool resident_supported = per_edge <= smem_ceiling;

  // Small resident tiles amortize fewer weight loads. On Blackwell
  // tensor-core projections also favor multi-degree BF16 stacks at
  // 32 channels per focus, where a single order spans at least 64 columns.
  const bool blackwell_wide =
      properties->major >= 12 &&
      (cf >= 64 || (x.scalar_type() == at::kBFloat16 && cf >= 32 && lmax >= 2));
  const bool use_composed_path =
      !resident_supported ||
      (x.scalar_type() != at::kDouble && (te < 8 || blackwell_wide));
  auto operand = edge_operand(x, src, x_dst, dst, "sezm_so2_value_fwd");
  if (use_composed_path && n_edge > 0) {
    prepare_rotation(operand, lmax);
    auto u0 =
        dpa4_sezm::rotate_mix_fwd(operand, runs, kc, cb, lmax, n_focus, rank);
    at::Tensor probability_t;
    if (apply_alpha) {
      probability_t = at::empty({n_edge, n_focus}, alpha_opts);
      auto stream = at::cuda::getCurrentCUDAStream();
      const int threads = 32 * (int)n_focus;
      DPA4_SEZM_DISPATCH_TYPES(x.scalar_type(), "competition_fwd", [&] {
        using acc_t = typename acc_type<scalar_t>::type;
        competition_fwd_kernel<scalar_t><<<n_edge, threads, 0, stream>>>(
            u0.data_ptr<scalar_t>(), w_fc_t.data_ptr<scalar_t>(),
            inputs.has_bias ? fc_bias_t.data_ptr<scalar_t>() : nullptr,
            inputs.has_norm ? norm_scale_t.data_ptr<scalar_t>() : nullptr,
            probability_t.data_ptr<acc_t>(), n_edge, (int)n_focus, cf,
            (int)u0.size(2), (acc_t)(1.0 / softmax_tau), inputs.has_bias,
            (acc_t)norm_eps);
      });
      dpa4::check_launch("sezm_so2_value_fwd competition");
    } else {
      probability_t = at::ones({n_edge, n_focus}, alpha_opts);
    }
    auto [out, z_all, u_all] = dpa4_sezm::mixing_fwd(
        std::move(u0), unscaled, probability_t, w0_all, w1_all, gw_all, lmax,
        cf, apply_alpha, label_smoothing);
    return {out, z_all, u_all, probability_t, unscaled};
  }

  auto x_out = at::empty({n_edge, n_focus, row_w}, x.options());
  auto z_all = at::empty({n_gated, n_focus, n_edge, row_w}, x.options());
  auto u_all = at::empty_like(z_all);
  auto probability = at::empty({n_edge, n_focus}, alpha_opts);
  if (n_edge == 0) {
    return {x_out, z_all, u_all, probability, unscaled};
  }
  auto stream = at::cuda::getCurrentCUDAStream();
  const size_t smem_bytes = (size_t)te * per_edge;
  const int64_t n_blocks = (n_edge + te - 1) / te;
  cudaError_t status = cudaSuccess;
  DPA4_SEZM_DISPATCH_TYPES(x.scalar_type(), "so2_value_fwd", [&] {
    dispatch_l_sc(lmax, [&](auto lc) {
      using acc_t = typename acc_type<scalar_t>::type;
      status = launch_so2_value_fwd<scalar_t, decltype(lc)::value>(
          operand.rows<scalar_t>(), runs.data_ptr<scalar_t>(),
          kc.data_ptr<scalar_t>(), rank > 0 ? cb.data_ptr<scalar_t>() : nullptr,
          apply_alpha ? w_fc_t.data_ptr<scalar_t>() : nullptr,
          inputs.has_bias ? fc_bias_t.data_ptr<scalar_t>() : nullptr,
          inputs.has_norm ? norm_scale_t.data_ptr<scalar_t>() : nullptr,
          w0_all.data_ptr<scalar_t>(), w1_all.data_ptr<scalar_t>(),
          gw_all.data_ptr<scalar_t>(), x_out.data_ptr<scalar_t>(),
          z_all.data_ptr<scalar_t>(), u_all.data_ptr<scalar_t>(),
          probability.data_ptr<acc_t>(), unscaled.data_ptr<acc_t>(), n_edge, cf,
          (int)n_focus, (int)n_gated, apply_alpha, inputs.has_bias,
          w1_all.size(-1) == lmax * cf, (acc_t)(1.0 / softmax_tau),
          (acc_t)label_smoothing, (acc_t)norm_eps, (int)rank, te, n_blocks,
          smem_bytes, stream);
    });
  });
  TORCH_CHECK(
      status == cudaSuccess,
      "sezm_so2_value_fwd: configuring the resident kernel with ", smem_bytes,
      " bytes of dynamic shared memory failed: ", cudaGetErrorString(status));
  dpa4::check_launch("sezm_so2_value_fwd");
  return {x_out, z_all, u_all, probability, unscaled};
}

// The engine prunes parameter edges in a geometry-only autograd.grad call.
// The backward rule queries the active task before dispatching or tracing
// tensor work. Only tensor inputs have edges: cb follows six fixed operands,
// then the supplied competition parameters and three mixing weights.
std::tuple<bool, bool> value_grad_targets(int64_t head_count) {
  const auto node = torch::autograd::get_current_node();
  TORCH_CHECK(node, "sezm_so2_value_grad_targets requires an active backward");
  TORCH_CHECK(0 <= head_count && head_count <= 3,
              "sezm_so2_value_grad_targets expects 0 to 3 head tensors");
  constexpr size_t basis = 6;
  constexpr size_t weights = basis + 1;
  const size_t end = weights + head_count + 3;
  TORCH_CHECK(node->num_outputs() >= end,
              "sezm_so2_value_grad_targets expects at least ", end,
              " tensor inputs, got ", node->num_outputs());
  return {node->task_should_compute_output(basis),
          node->task_should_compute_output({{weights, end}})};
}

// ---------------------------------------------------------------------------
// First-order backward: the value-path adjoint composed from the traversal
// entries of this library. Weight contractions and RMS normalization
// require the rotated input. The mixing traversal propagates input gradients,
// the competition head is differentiated in closed form from the stored
// weight down to its parameters (the projection, the bias and the optional
// norm scales), and the rotation gradients reduce over the source CSR view.
// ---------------------------------------------------------------------------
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
           at::Tensor,
           at::Tensor,
           at::Tensor,
           at::Tensor,
           at::Tensor>
value_bwd(const at::Tensor& grad_x_local,
          const at::Tensor& x,
          const at::Tensor& src,
          const at::Tensor& src_order,
          const at::Tensor& src_rowptr,
          const at::Tensor& runs,
          const at::Tensor& kc_in,
          const at::Tensor& cb_in,
          const c10::optional<at::Tensor>& w_fc,
          const c10::optional<at::Tensor>& fc_bias,
          const c10::optional<at::Tensor>& norm_scale,
          const at::Tensor& w0_all,
          const at::Tensor& w1_all,
          const at::Tensor& gw_all,
          const at::Tensor& unscaled,
          const at::Tensor& z_all,
          const at::Tensor& u_all,
          const at::Tensor& probability,
          const c10::optional<at::Tensor>& h_z,
          const c10::optional<at::Tensor>& h_unscaled,
          const c10::optional<at::Tensor>& h_probability,
          int64_t lmax,
          int64_t n_focus,
          int64_t rank,
          bool apply_alpha,
          double softmax_tau,
          double label_smoothing,
          double norm_eps,
          bool keep_state,
          bool with_weights,
          const c10::optional<at::Tensor>& x_dst,
          const c10::optional<at::Tensor>& dst,
          const c10::optional<at::Tensor>& dst_order,
          const c10::optional<at::Tensor>& dst_rowptr,
          bool with_basis) {
  const c10::cuda::OptionalCUDAGuard guard(x.device());
  const auto inputs = prepare_value_inputs(
      x, src, runs, kc_in, cb_in, w0_all, w1_all, gw_all, w_fc, fc_bias,
      norm_scale, lmax, n_focus, rank, apply_alpha, softmax_tau,
      label_smoothing, norm_eps, "sezm_so2_value_bwd");
  check_destination(x, src, x_dst, dst, "sezm_so2_value_bwd");
  const auto& kc = inputs.kc;
  const auto& cb = inputs.cb;
  const int cf = inputs.cf;
  const int64_t n_edge = src.size(0);
  const int64_t n_gated = gw_all.size(0);
  const int64_t row_w = (3 * lmax + 1) * cf;
  const auto dev = x.device();
  const auto dtype = x.scalar_type();
  const auto a_dtype = dpa4_sezm::alpha_dtype(dtype);
  check_saved_surfaces(grad_x_local, unscaled, z_all, apply_alpha, probability,
                       x, n_edge, n_focus, n_gated, row_w,
                       "sezm_so2_value_bwd");
  TORCH_CHECK(u_all.sizes() == z_all.sizes() && u_all.device() == dev &&
                  u_all.scalar_type() == dtype,
              "sezm_so2_value_bwd: u_all and z_all must match");
  check_endpoint_csr(x, n_edge, src_order, src_rowptr, x_dst, dst_order,
                     dst_rowptr, "sezm_so2_value_bwd");
  TORCH_CHECK(
      !h_z.has_value() ||
          (h_z->device() == dev && h_z->scalar_type() == dtype &&
           h_z->sizes() == at::IntArrayRef({n_gated, n_focus, n_edge, row_w})),
      "sezm_so2_value_bwd: h_z must match (n_gated, F, E, ROW) on the "
      "node device and dtype");
  TORCH_CHECK(
      !h_unscaled || (h_unscaled->device() == dev &&
                      h_unscaled->scalar_type() == a_dtype &&
                      h_unscaled->sizes() == unscaled.sizes()),
      "sezm_so2_value_bwd: h_unscaled must match the unscaled activation");
  TORCH_CHECK(
      !h_probability.has_value() ||
          (h_probability->device() == dev &&
           h_probability->scalar_type() == a_dtype &&
           h_probability->sizes() == at::IntArrayRef({n_edge, n_focus})),
      "sezm_so2_value_bwd: h_probability must match (E, F) in accumulator "
      "dtype on the node device");
  const at::Tensor probability_t = probability.contiguous();

  // === Step 1. Recompute the rotated input (never stored) ===
  auto operand = edge_operand(x, src, x_dst, dst, "sezm_so2_value_bwd");
  prepare_rotation(operand, lmax);
  at::Tensor u0;
  if (with_weights || inputs.has_norm) {
    u0 = dpa4_sezm::rotate_mix_fwd(operand, runs, kc, cb, lmax, n_focus, rank);
  }

  // === Step 2. Mixing traversal ===
  // A second differentiation consumes the per-layer derivatives. Frozen
  // parameters require no first-order weight contractions.
  const dpa4_sezm::MixingWeights weights(w0_all.contiguous(),
                                         w1_all.contiguous(), gw_all);
  auto mix =
      dpa4_sezm::mixing_bwd(grad_x_local, unscaled, z_all, u_all, probability_t,
                            weights, u0, h_z, h_unscaled, lmax, cf, apply_alpha,
                            label_smoothing, with_weights, keep_state);
  auto& grad_u0 = mix.state.grad_u0;
  const auto& grad_alpha_mix = mix.grad_alpha;
  const at::Tensor kept_grad_alpha_mix =
      keep_state && apply_alpha
          ? grad_alpha_mix
          : at::empty({0, n_focus}, probability_t.options());

  // === Step 3. Competition head, closed form from the stored weight ===
  // The gate-slice term enters the input gradient and is always applied;
  // the parameter contractions follow the weight gate. With the norm
  // active the logit is L = r S + b off the gate row g (r the inverse RMS,
  // S the scaled projection), so the parameter gradients read
  // gwfc[i,f] = sum_e gl r g_i s_i and gscale[f,i] = sum_e gl r g_i w_i,
  // and the bias gradient is unchanged.
  at::Tensor grad_w_fc = at::empty({0}, x.options());
  at::Tensor grad_bias = at::empty({0}, x.options());
  at::Tensor grad_scale = at::empty({0}, x.options());
  if (apply_alpha) {
    auto grad_logit =
        with_weights ? at::empty({n_edge, n_focus},
                                 probability_t.options().dtype(at::kDouble))
                     : at::empty({0, n_focus},
                                 probability_t.options().dtype(at::kDouble));
    const at::Tensor w_fc_t = w_fc->contiguous();
    const at::Tensor norm_scale_t =
        inputs.has_norm ? norm_scale->contiguous() : at::Tensor();
    const at::Tensor h_probability_t =
        h_probability.has_value() ? h_probability->contiguous()
                                  : at::empty({0}, probability_t.options());
    if (n_edge > 0) {
      int threads = 32;
      while (threads < n_focus * cf && threads < kThreads) {
        threads <<= 1;
      }
      auto stream = at::cuda::getCurrentCUDAStream();
      DPA4_SEZM_DISPATCH_TYPES(x.scalar_type(), "competition_bwd", [&] {
        using acc_t = typename acc_type<scalar_t>::type;
        competition_bwd_kernel<scalar_t><<<n_edge, threads, 0, stream>>>(
            grad_u0.data_ptr<scalar_t>(),
            inputs.has_norm ? u0.data_ptr<scalar_t>() : nullptr,
            w_fc_t.data_ptr<scalar_t>(),
            inputs.has_norm ? norm_scale_t.data_ptr<scalar_t>() : nullptr,
            probability_t.data_ptr<acc_t>(), grad_alpha_mix.data_ptr<acc_t>(),
            h_probability.has_value() ? h_probability_t.data_ptr<acc_t>()
                                      : nullptr,
            with_weights ? grad_logit.data_ptr<double>() : nullptr, n_edge,
            (int)n_focus, cf, (int)grad_u0.size(2), 1.0 / softmax_tau,
            label_smoothing, norm_eps);
      });
      dpa4::check_launch("sezm_so2_value_bwd competition");
    }
    if (with_weights) {
      auto gate = u0.narrow(2, 0, cf).permute({1, 0, 2}).to(at::kDouble);
      if (inputs.has_norm) {
        auto scale_acc = norm_scale_t.to(at::kDouble);
        auto wfc_acc = w_fc_t.to(at::kDouble);
        auto r = at::rsqrt(gate.square().mean(-1, false) + norm_eps);
        auto shared = at::einsum("ef,efi->fi", {grad_logit * r, gate});
        grad_w_fc = (shared * scale_acc)
                        .transpose(0, 1)
                        .to(w_fc->scalar_type())
                        .contiguous();
        grad_scale = (shared * wfc_acc.transpose(0, 1))
                         .to(norm_scale->scalar_type())
                         .contiguous();
      } else {
        grad_w_fc = at::einsum("ef,efi->if", {grad_logit, gate})
                        .to(w_fc->scalar_type())
                        .contiguous();
      }
      if (inputs.has_bias) {
        grad_bias = grad_logit.sum(0).to(fc_bias->scalar_type()).contiguous();
      }
    }
  }

  // === Step 4. Rotation gradients and the CSR node reductions ===
  auto rot = dpa4_sezm::rotate_mix_bwd(grad_u0, operand, runs, kc, cb, lmax,
                                       n_focus, rank, with_basis);
  auto grad_x = dpa4::segment_sum_csr(std::get<0>(rot), src_order, src_rowptr);
  auto grad_x_dst =
      destination_reduce(std::get<0>(rot), x, x_dst, dst_order, dst_rowptr);

  auto retained = [&](const at::Tensor& value) {
    return keep_state ? value : at::empty({0}, x.options());
  };
  return {grad_x,
          std::get<1>(rot),
          std::get<2>(rot),
          std::get<3>(rot),
          grad_w_fc,
          grad_bias,
          mix.grad_w0,
          mix.grad_w1,
          mix.grad_gw,
          retained(grad_u0),
          retained(mix.state.upstream),
          retained(mix.state.grad_z),
          retained(mix.state.gate_logit),
          kept_grad_alpha_mix,
          grad_scale,
          grad_x_dst};
}

// ---------------------------------------------------------------------------
// The force loss supplies cotangents for node features at either endpoint,
// packed Wigner runs and the degree kernel. Parameter gradients receive
// none. Autograd propagates gradients of the unscaled values, competition
// weights and pre-activations through a second call to the first backward.
// ---------------------------------------------------------------------------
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
           at::Tensor,
           at::Tensor,
           at::Tensor,
           at::Tensor>
value_bwd2(const at::Tensor& h_gx,
           const c10::optional<at::Tensor>& h_gruns,
           const c10::optional<at::Tensor>& h_gkc,
           const at::Tensor& grad_x_local,
           const at::Tensor& x,
           const at::Tensor& src,
           const at::Tensor& src_order,
           const at::Tensor& src_rowptr,
           const at::Tensor& runs,
           const at::Tensor& kc_in,
           const at::Tensor& cb_in,
           const c10::optional<at::Tensor>& w_fc,
           const c10::optional<at::Tensor>& fc_bias,
           const c10::optional<at::Tensor>& norm_scale,
           const at::Tensor& w0_all,
           const at::Tensor& w1_all,
           const at::Tensor& gw_all,
           const at::Tensor& unscaled,
           const at::Tensor& z_all,
           const at::Tensor& probability,
           const at::Tensor& kept_grad_u0,
           const at::Tensor& kept_upstream,
           const at::Tensor& kept_grad_z,
           const at::Tensor& kept_gate_logit,
           const at::Tensor& kept_grad_alpha_mix,
           int64_t lmax,
           int64_t n_focus,
           int64_t rank,
           bool apply_alpha,
           double softmax_tau,
           double label_smoothing,
           double norm_eps,
           const c10::optional<at::Tensor>& h_gxd,
           const c10::optional<at::Tensor>& x_dst,
           const c10::optional<at::Tensor>& dst,
           const c10::optional<at::Tensor>& dst_order,
           const c10::optional<at::Tensor>& dst_rowptr) {
  const c10::cuda::OptionalCUDAGuard guard(x.device());
  const auto inputs = prepare_value_inputs(
      x, src, runs, kc_in, cb_in, w0_all, w1_all, gw_all, w_fc, fc_bias,
      norm_scale, lmax, n_focus, rank, apply_alpha, softmax_tau,
      label_smoothing, norm_eps, "sezm_so2_value_bwd2");
  check_destination(x, src, x_dst, dst, "sezm_so2_value_bwd2");
  TORCH_CHECK(!h_gxd.has_value() || x_dst.has_value(),
              "sezm_so2_value_bwd2: h_gxd requires x_dst");
  const auto& kc = inputs.kc;
  const auto& cb = inputs.cb;
  const int cf = inputs.cf;
  const int64_t n_edge = src.size(0);
  const int64_t n_gated = gw_all.size(0);
  const int64_t row_w = (3 * lmax + 1) * cf;
  const int64_t lg = lmax * cf;
  const auto dev = x.device();
  const auto dtype = x.scalar_type();
  const auto a_dtype = dpa4_sezm::alpha_dtype(dtype);
  check_saved_surfaces(grad_x_local, unscaled, z_all, apply_alpha, probability,
                       x, n_edge, n_focus, n_gated, row_w,
                       "sezm_so2_value_bwd2");
  check_endpoint_csr(x, n_edge, src_order, src_rowptr, x_dst, dst_order,
                     dst_rowptr, "sezm_so2_value_bwd2");
  TORCH_CHECK(!h_gruns.has_value() || (h_gruns->device() == dev &&
                                       h_gruns->scalar_type() == dtype &&
                                       h_gruns->sizes() == runs.sizes()),
              "sezm_so2_value_bwd2: h_gruns must match runs on device, dtype "
              "and shape");
  TORCH_CHECK(!h_gkc.has_value() ||
                  (h_gkc->device() == dev && h_gkc->scalar_type() == dtype &&
                   h_gkc->sizes() == kc.sizes()),
              "sezm_so2_value_bwd2: h_gkc must match kc on device, dtype and "
              "shape");
  TORCH_CHECK(
      kept_grad_alpha_mix.device() == dev &&
          kept_grad_alpha_mix.scalar_type() == a_dtype &&
          kept_grad_alpha_mix.sizes() ==
              at::IntArrayRef({apply_alpha ? n_edge : 0, n_focus}),
      "sezm_so2_value_bwd2: kept_grad_alpha_mix must match the competition "
      "layout in accumulator dtype on the node device");
  TORCH_CHECK(
      kept_grad_u0.device() == dev && kept_grad_u0.scalar_type() == dtype &&
          kept_grad_u0.sizes() == at::IntArrayRef({n_focus, n_edge, row_w}),
      "sezm_so2_value_bwd2: kept_grad_u0 must match (F, E, ROW) on "
      "the node device and dtype");
  TORCH_CHECK(kept_upstream.device() == dev &&
                  kept_upstream.scalar_type() == dtype &&
                  kept_upstream.sizes() ==
                      at::IntArrayRef({n_gated, n_focus, n_edge, row_w}),
              "sezm_so2_value_bwd2: kept_upstream must match "
              "(n_gated, F, E, ROW) on the node device and dtype");
  TORCH_CHECK(kept_grad_z.device() == dev &&
                  kept_grad_z.scalar_type() == dtype &&
                  kept_grad_z.sizes() ==
                      at::IntArrayRef({n_gated, n_focus, n_edge, row_w}),
              "sezm_so2_value_bwd2: kept_grad_z must match "
              "(n_gated, F, E, ROW) on the node device and dtype");
  TORCH_CHECK(kept_gate_logit.device() == dev &&
                  kept_gate_logit.scalar_type() == dtype &&
                  kept_gate_logit.sizes() ==
                      at::IntArrayRef({n_gated, n_focus, n_edge, lg}),
              "sezm_so2_value_bwd2: kept_gate_logit must match "
              "(n_gated, F, E, L * Cf) on the node device and dtype");
  dpa4_sezm::MixingState state{
      kept_grad_u0.contiguous(), kept_upstream.contiguous(),
      kept_grad_z.contiguous(), kept_gate_logit.contiguous()};

  // === Step 1. Linearization points: rotated input and edge cotangents ===
  // The rotation backward is multilinear, so the cotangent of its upstream
  // collects one forward re-entry per differentiated output: the node
  // gradient with the node cotangent in the feature slot (gathered onto
  // edges in place), the run gradient with its cotangent in the run
  // slot, and the degree-kernel gradient with its cotangent in the kernel
  // slot. The paired kernel evaluates the sum and, for RMS competition,
  // the scalar row of the unperturbed rotation in one traversal.
  auto operand =
      edge_operand(x, src, x_dst, dst, "sezm_so2_value_bwd2", h_gx, h_gxd);
  prepare_rotation(operand, lmax);
  const auto h_runs = h_gruns ? h_gruns->contiguous() : at::Tensor();
  const auto h_kc = h_gkc ? h_gkc->contiguous() : at::Tensor();
  auto [head, h_gu0] =
      dpa4_sezm::rotate_mix_fwd_pair(operand, runs, h_runs, kc, h_kc, cb, lmax,
                                     n_focus, rank, inputs.has_norm);

  // === Step 2. Competition head curvature (feeds the traversal below) ===
  // The first-order head uses the softmax probability before smoothing
  // and the mixing traversal's gradient with respect to the smoothed weight
  // ga_mix[e,f] = <grad_out[e,f,:], unscaled[e,f,:]>, and emits
  // gl = p (ga - <ga, p>) / tau with ga = (1 - ls) ga_mix, pushed into the
  // gate slice through the head Jacobian (the stored weight column for the
  // identity norm; J_j = r s_j w_j - (r^3 S / cf) g_j with the norm active,
  // r the inverse RMS of the gate row g and S its scaled projection) and
  // contracted into the parameters. This second order linearizes exactly
  // that map from the logit cotangent s = <hgg, J> (hgg the gate slice of
  // ``h_gu0``): it lands on (grad_out, unscaled) through ga_mix, on
  // the probability anchor, and on the parameters. With the norm
  // active the Jacobian itself depends on the gate, so its Hessian
  // contracted with hgg additionally lands on the rotation operands
  // (applied in the rotation tail below). The autograd composition then
  // routes the probability and unscaled cotangents back through the forward's
  // own graph. The bias enters through the saved softmax weights. With RMS
  // normalization the gate Jacobian also depends on the rotated input.
  at::Tensor gwfc2 = at::empty({0}, x.options());
  at::Tensor gbias2 = at::empty({0}, x.options());
  at::Tensor gscale2 = at::empty({0}, x.options());
  at::Tensor ggxl_scale;        // row scale of the upstream-gradient curvature
  at::Tensor grad_probability;  // head curvature on the probability anchor
  at::Tensor gu0_head;  // head-Hessian gradient on the rotation operands
  const double ls = label_smoothing;
  const double inv_tau = 1.0 / softmax_tau;
  if (apply_alpha) {
    // The scalar chain and normalized gate slices use double precision.
    // Wide tensor outputs return to their working precision.
    auto p = probability.to(at::kDouble);
    auto ga = kept_grad_alpha_mix.to(at::kDouble) * (1.0 - ls);
    auto A = (ga * p).sum(1, true);
    auto gl = p * (ga - A) * inv_tau;
    // Gate slice of the grad_u0 cotangent, focus-major -> edge-major.
    auto hgg =
        h_gu0.narrow(2, 0, cf).permute({1, 0, 2}).to(at::kDouble);  // (E,F,Cf)
    auto wfc_acc = w_fc->to(at::kDouble);
    at::Tensor s;
    if (inputs.has_norm) {
      // Per-row norm quantities: g the gate slice of the recomputed
      // rotation output, r = (mean(g^2) + eps)^{-1/2}, q_i = s_i w_i,
      // S = <g, q>, A1 = <hgg, q>, A2 = <hgg, g>. The logit cotangent is
      // s = r A1 - (r^3 S / cf) A2, and the Jacobian's gate dependence
      // contributes the Hessian route gl (H hgg) with
      // (H hgg)_j = -(r^3/cf)(A1 g_j + A2 q_j + S hgg_j)
      //             + (3 r^5 S / cf^2) A2 g_j.
      auto gate = head.to(at::kDouble);
      auto q = norm_scale->to(at::kDouble) * wfc_acc.transpose(0, 1);
      auto r = at::rsqrt(gate.square().mean(-1, false) + norm_eps);
      auto S = at::einsum("efi,fi->ef", {gate, q});
      auto A1 = at::einsum("efi,fi->ef", {hgg, q});
      auto A2 = (hgg * gate).sum(-1);
      auto r3 = r * r * r;
      auto rS_cf = r3 * S / (double)cf;
      s = r * A1 - rS_cf * A2;
      auto hh =
          (-r3 / (double)cf).unsqueeze(-1) *
              (A1.unsqueeze(-1) * gate + A2.unsqueeze(-1) * q.unsqueeze(0) +
               S.unsqueeze(-1) * hgg) +
          (3.0 * r3 * r * r * S * A2 / ((double)cf * cf)).unsqueeze(-1) * gate;
      gu0_head = (gl.unsqueeze(-1) * hh).to(dtype).contiguous();
      // Parameter curvature through the Jacobian's parameter dependence:
      // <hgg, dJ/dw_i> and <hgg, dJ/ds_i> share the bracket
      // B_i = r hgg_i - (r^3 A2 / cf) g_i.
      auto B =
          r.unsqueeze(-1) * hgg - (r3 * A2 / (double)cf).unsqueeze(-1) * gate;
      auto glB = at::einsum("ef,efi->fi", {gl, B});
      gwfc2 = (glB * norm_scale->to(at::kDouble))
                  .transpose(0, 1)
                  .to(w_fc->scalar_type())
                  .contiguous();
      gscale2 = (glB * wfc_acc.transpose(0, 1))
                    .to(norm_scale->scalar_type())
                    .contiguous();
    } else {
      s = at::einsum("efi,if->ef", {hgg, wfc_acc});
      // Parameter curvature: g_gate is linear in w_fc at fixed (p, ga).
      gwfc2 = at::einsum("ef,efi->if", {gl, hgg})
                  .to(w_fc->scalar_type())
                  .contiguous();
    }
    if (inputs.has_bias) {
      gbias2 = at::zeros_like(*fc_bias);
    }
    auto S2 = (s * p).sum(1, true);
    // The two independent inputs of the softmax derivative are the
    // competition cotangent and the probabilities before smoothing.
    ggxl_scale = (p * (s - S2) * (inv_tau * (1.0 - ls)))
                     .to(probability.scalar_type())
                     .contiguous();
    grad_probability = ((s * (ga - A) - ga * S2) * inv_tau)
                           .to(probability.scalar_type())
                           .contiguous();
  }

  // === Step 3. Mixing traversal second order ===
  const dpa4_sezm::MixingWeights weights(w0_all.contiguous(),
                                         w1_all.contiguous(), gw_all);
  // The competition head has finished reading the private rotation cotangent.
  auto mix2 = dpa4_sezm::mixing_bwd2(
      grad_x_local, unscaled, z_all, probability, weights, state,
      std::move(h_gu0),
      apply_alpha ? c10::optional<at::Tensor>(ggxl_scale) : c10::nullopt, lmax,
      cf, apply_alpha, label_smoothing);
  // A saved input gradient already includes the competition contribution.
  const auto& grad_u0 = state.grad_u0;
  if (apply_alpha) {
    mix2.grad_alpha.add_(grad_probability);
  }

  // === Step 4. Rotation tail ===
  // The multilinear rotation sends run and kernel cotangents to the nodes.
  // RMS normalization contributes an additional term through gu0_head.
  auto rot2 =
      dpa4_sezm::rotate_mix_bwd2(grad_u0, gu0_head, operand, runs, h_runs, kc,
                                 h_kc, cb, lmax, n_focus, rank);
  auto gruns2 = std::get<1>(rot2);
  auto gkc2 = std::get<2>(rot2);
  auto gcb2 = rank > 0 ? std::get<3>(rot2) : at::empty({0}, x.options());
  auto gx2_edge = std::get<0>(rot2);
  const bool node_term = gx2_edge.size(0) != 0;
  auto gx2 = node_term ? dpa4::segment_sum_csr(gx2_edge, src_order, src_rowptr)
                       : at::zeros(x.sizes(), x.options());
  auto gxd2 = x_dst && !node_term ? at::zeros(x.sizes(), x.options())
                                  : destination_reduce(gx2_edge, x, x_dst,
                                                       dst_order, dst_rowptr);

  return {mix2.grad_grad_out,
          gx2,
          gruns2,
          gkc2,
          gcb2,
          gwfc2,
          gbias2,
          gscale2,
          mix2.grad_w0,
          mix2.grad_w1,
          mix2.grad_gw,
          mix2.grad_unscaled,
          mix2.grad_alpha,
          mix2.grad_z,
          gxd2};
}

// Reports whether this build compiled the float64 validation kernels.
bool value_supports_float64() { return DEEPMD_ENABLE_DPA4_FP64 != 0; }

}  // namespace

void deepmd::register_cuda_so2_training(torch::Library& definitions,
                                        torch::Library& cuda,
                                        torch::Library& autograd) {
  definitions.def(
      "sezm_so2_value_fwd(Tensor x, Tensor src, Tensor src_order, Tensor "
      "src_rowptr, Tensor runs, Tensor kc, "
      "Tensor cb, Tensor? w_fc, Tensor? fc_bias, Tensor? norm_scale, "
      "Tensor w0_all, "
      "Tensor w1_all, Tensor gw_all, int lmax, int n_focus, int rank, "
      "bool apply_alpha, float softmax_tau, float label_smoothing, "
      "float norm_eps, Tensor? x_dst=None, Tensor? dst=None, Tensor? "
      "dst_order=None, Tensor? dst_rowptr=None) "
      "-> (Tensor x_out, Tensor z_all, Tensor u_all, Tensor probability, "
      "Tensor unscaled)");
  definitions.def(
      "sezm_so2_value_bwd(Tensor grad_x_local, Tensor x, Tensor src, "
      "Tensor src_order, Tensor src_rowptr, Tensor runs, Tensor kc, "
      "Tensor cb, Tensor? w_fc, Tensor? fc_bias, Tensor? norm_scale, "
      "Tensor w0_all, "
      "Tensor w1_all, Tensor gw_all, Tensor unscaled, Tensor z_all, "
      "Tensor u_all, Tensor probability, Tensor? h_z, Tensor? h_unscaled, "
      "Tensor? h_probability, int lmax, int n_focus, int rank, bool "
      "apply_alpha, "
      "float softmax_tau, float label_smoothing, float norm_eps, "
      "bool keep_state, bool with_weights, Tensor? x_dst=None, "
      "Tensor? dst=None, Tensor? dst_order=None, Tensor? dst_rowptr=None, "
      "bool with_basis=True) "
      "-> (Tensor grad_x, Tensor grad_runs, Tensor grad_kc, "
      "Tensor grad_cb, Tensor grad_w_fc, Tensor grad_bias, "
      "Tensor grad_w0_all, Tensor grad_w1_all, Tensor grad_gw_all, "
      "Tensor kept_grad_u0, Tensor kept_upstream, Tensor kept_grad_z, "
      "Tensor kept_gate_logit, Tensor kept_grad_alpha_mix, "
      "Tensor grad_scale, Tensor grad_x_dst)");
  definitions.def(
      "sezm_so2_value_bwd2(Tensor h_gx, Tensor? h_gruns, Tensor? h_gkc, "
      "Tensor grad_x_local, Tensor x, "
      "Tensor src, Tensor src_order, Tensor src_rowptr, Tensor runs, "
      "Tensor kc, Tensor cb, Tensor? w_fc, Tensor? fc_bias, "
      "Tensor? norm_scale, Tensor w0_all, "
      "Tensor w1_all, Tensor gw_all, Tensor unscaled, Tensor z_all, "
      "Tensor probability, Tensor kept_grad_u0, "
      "Tensor kept_upstream, Tensor kept_grad_z, Tensor kept_gate_logit, "
      "Tensor kept_grad_alpha_mix, "
      "int lmax, int n_focus, int rank, "
      "bool apply_alpha, float softmax_tau, float label_smoothing, "
      "float norm_eps, Tensor? h_gxd=None, Tensor? x_dst=None, "
      "Tensor? dst=None, Tensor? dst_order=None, Tensor? dst_rowptr=None) "
      "-> (Tensor grad_grad_x_local, Tensor gx2, Tensor gruns2, Tensor gkc2, "
      "Tensor gcb2, Tensor gwfc2, Tensor gbias2, Tensor gscale2, "
      "Tensor gw02, Tensor gw12, "
      "Tensor ggw2, Tensor g_unscaled, Tensor g_probability, Tensor gz2, "
      "Tensor gxd2)");
  definitions.def("sezm_so2_value_grad_targets(int head_count) -> (bool, bool)",
                  &value_grad_targets);
  definitions.def("sezm_so2_value_supports_float64() -> bool",
                  &value_supports_float64);

  cuda.impl("sezm_so2_value_fwd", &value_fwd);
  cuda.impl("sezm_so2_value_bwd", &value_bwd);
  cuda.impl("sezm_so2_value_bwd2", &value_bwd2);

  autograd.impl("sezm_so2_value_bwd2", torch::CppFunction::makeFallthrough());
}
