// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Fused geometric initial embedding for SeZM / DPA4 inference.
//
// The initial embedding broadcasts one radial feature per packed non-scalar
// row, scales it by the zonal coupling of that row, and reduces the result over
// the incident edges of every destination node:
//
//   out[n, 0, c] = 0
//   out[n, r + 1, c] = node_scale[n] * sum_{dst[e] = n}
//                        zonal[e, r] * radial[e, slot[r], c]
//
// A warp walks the destination CSR rows and accumulates one channel tile
// in registers. R = (lmax + 1)^2 - 1 non-scalar rows share radial slots
// by degree. The input views may omit the first radial slot and the
// unused rows of the packed rotation. Both gradients are compact.
//
// The reduction follows the CSR order, so it is bitwise reproducible and needs
// no atomics.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <torch/library.h>
#include <torch/types.h>

#include <tuple>
#include <type_traits>

#include "device/nv/dispatch/launch_check.h"
#include "device/nv/registration/operators.h"

namespace {

constexpr int kWarp = 32;
constexpr int kWarps = 4;
constexpr int kThreads = kWarp * kWarps;

/// Packed non-scalar row count of degrees ``1..LMAX``.
template <int LMAX>
constexpr int row_count() {
  return (LMAX + 1) * (LMAX + 1) - 1;
}

/// Radial slot row ``r`` reuses.
///
/// Degree ``l`` owns the packed non-scalar rows from ``l^2 - 1`` upward, and
/// the radial feature carries degrees ``1..lmax`` at slots ``0..lmax - 1``.
template <int LMAX>
constexpr int row_slot(int r) {
  int l = 1;
  while (l < LMAX && (l + 1) * (l + 1) - 1 <= r) {
    ++l;
  }
  return l - 1;
}

/// One warp per node, one lane per channel of a 32-wide block.
///
/// The output carries the full packed node layout already normalized: row zero
/// is the scalar coefficient, which this embedding leaves at zero, and rows
/// ``1..R`` hold the reduction scaled by the smooth degree ``node_scale``.
/// Emitting the padded and scaled tile here saves the caller a concatenation
/// and a second full-size pass.
///
/// ``node_scale`` is not a constant: it is the inverse square root of a sum
/// over the cutoff envelope, so it carries a gradient back to the geometry.
/// The Python autograd binding recovers the scale gradient from the
/// saved output. The degree floor keeps the scale positive.
template <int LMAX, typename Accumulator>
__global__ __launch_bounds__(kThreads) void zonal_scatter_fwd_kernel(
    const float* __restrict__ zonal,    // (E, R)
    const float* __restrict__ radial,   // (E, L, C)
    const int64_t* __restrict__ order,  // (E,) destination CSR permutation
    const int64_t* __restrict__ row_ptr,
    const float* __restrict__ node_scale,  // (N,)
    float* __restrict__ out,               // (N, R + 1, C)
    int n_node,
    int n_channel,
    int64_t zonal_stride,
    int64_t radial_stride) {
  constexpr int R = row_count<LMAX>();
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & (kWarp - 1);
  const int node = blockIdx.x * kWarps + warp;
  if (node >= n_node) {
    return;
  }
  const int64_t begin = row_ptr[node];
  const int64_t end = row_ptr[node + 1];
  const float scale = node_scale[node];

  for (int block = 0; block < n_channel; block += kWarp) {
    const int channel = block + lane;
    if (channel >= n_channel) {
      break;
    }
    Accumulator acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
      acc[r] = 0.f;
    }
    for (int64_t p = begin; p < end; ++p) {
      const int64_t edge = order[p];
      const float* rad = radial + edge * radial_stride + channel;
      const float* zon = zonal + edge * zonal_stride;
      // Rows of one degree are contiguous, so the repeated radial load of a
      // degree block is one L1 hit after the first.
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const float value =
            rad[static_cast<int64_t>(row_slot<LMAX>(r)) * n_channel];
        if constexpr (std::is_same_v<Accumulator, float>) {
          acc[r] = fmaf(zon[r], value, acc[r]);
        } else {
          // Only the sum widens. Each edge message and the normalized node
          // feature have the same FP32 rounding as the array equation.
          acc[r] += __fmul_rn(zon[r], value);
        }
      }
    }
    float* dst =
        out + static_cast<int64_t>(node) * (R + 1) * n_channel + channel;
    dst[0] = 0.f;
#pragma unroll
    for (int r = 0; r < R; ++r) {
      dst[static_cast<int64_t>(r + 1) * n_channel] =
          static_cast<float>(acc[r]) * scale;
    }
  }
}

/// One warp per edge: both cotangents are per-edge quantities that read one
/// destination node tile, which the node feature's small footprint keeps in
/// cache.
template <int LMAX>
__global__ __launch_bounds__(kThreads) void zonal_scatter_bwd_kernel(
    const float* __restrict__ grad_out,    // (N, R + 1, C)
    const float* __restrict__ zonal,       // (E, R)
    const float* __restrict__ radial,      // (E, L, C)
    const int64_t* __restrict__ dst,       // (E,)
    const float* __restrict__ node_scale,  // (N,)
    float* __restrict__ g_zonal,           // (E, R)
    float* __restrict__ g_radial,          // (E, L, C)
    int64_t n_edge,
    int n_channel,
    int n_slot,
    int64_t zonal_stride,
    int64_t radial_stride) {
  constexpr int R = row_count<LMAX>();
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & (kWarp - 1);
  const int64_t edge = static_cast<int64_t>(blockIdx.x) * kWarps + warp;
  if (edge >= n_edge) {
    return;
  }
  const int64_t node = dst[edge];
  // Row zero of the node tile is the scalar coefficient this embedding does
  // not write, so the cotangent of packed row ``r`` sits one row further on and
  // carries the normalization the forward applied.
  const float scale = node_scale[node];
  const float* gout =
      grad_out + node * static_cast<int64_t>(R + 1) * n_channel + n_channel;
  const float* rad = radial + edge * radial_stride;
  const float* zon = zonal + edge * zonal_stride;
  float* g_rad = g_radial + edge * static_cast<int64_t>(n_slot) * n_channel;
  float* g_zon = g_zonal + edge * R;

  // The zonal cotangent contracts the whole channel axis, so its partials
  // accumulate across the channel blocks and are written once at the end.
  float g_zon_acc[R];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    g_zon_acc[r] = 0.f;
  }
  for (int block = 0; block < n_channel; block += kWarp) {
    const int channel = block + lane;
    const bool live = channel < n_channel;
    // The radial cotangent gathers every row that shares a slot, so it is
    // accumulated per slot and written once per channel block.
    float g_slot[LMAX];
#pragma unroll
    for (int l = 0; l < LMAX; ++l) {
      g_slot[l] = 0.f;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const int l = row_slot<LMAX>(r);
      const float g =
          live ? gout[static_cast<int64_t>(r) * n_channel + channel] * scale
               : 0.f;
      g_slot[l] = fmaf(g, zon[r], g_slot[l]);
      float partial =
          live ? g * rad[static_cast<int64_t>(l) * n_channel + channel] : 0.f;
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        partial += __shfl_down_sync(0xffffffffu, partial, offset);
      }
      g_zon_acc[r] += partial;
    }
    if (live) {
#pragma unroll
      for (int l = 0; l < LMAX; ++l) {
        g_rad[static_cast<int64_t>(l) * n_channel + channel] = g_slot[l];
      }
      for (int l = LMAX; l < n_slot; ++l) {
        g_rad[static_cast<int64_t>(l) * n_channel + channel] = 0.f;
      }
    }
  }
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < R; ++r) {
      g_zon[r] = g_zon_acc[r];
    }
  }
}

// The same compiled degrees determine the admissible packed row counts
// and the kernel specializations.
int prepare_inputs(torch::Tensor& zonal,
                   torch::Tensor& radial,
                   const char* what) {
  TORCH_CHECK(zonal.is_cuda() && zonal.scalar_type() == torch::kFloat &&
                  radial.device() == zonal.device() &&
                  radial.scalar_type() == torch::kFloat,
              what, ": operands must be cuda fp32 on the same device");
  TORCH_CHECK(zonal.dim() == 2 && radial.dim() == 3, what,
              ": zonal must be (E, R) and radial (E, L, C)");
  TORCH_CHECK(zonal.size(0) == radial.size(0), what,
              ": operands must share the edge axis");
  int lmax;
  switch (zonal.size(1)) {
#define DPA4_DEGREE(L) \
  case row_count<L>(): \
    lmax = L;          \
    break;
#include "device/nv/dpa4/rows/degrees.def"
#undef DPA4_DEGREE
    default:
      TORCH_CHECK(false, what,
                  ": unsupported packed row count R = ", zonal.size(1));
  }
  TORCH_CHECK(radial.size(1) >= lmax, what,
              ": the radial feature must hold degrees 1..lmax at slots "
              "0..lmax-1");
  if (zonal.stride(1) != 1) {
    zonal = zonal.contiguous();
  }
  if (radial.stride(2) != 1 || radial.stride(1) != radial.size(2)) {
    radial = radial.contiguous();
  }
  return lmax;
}

}  // namespace

/// Forward entry. ``dst`` is not read here: the forward walks the CSR view,
/// while the edge-parallel backward wants the raw destination index, and an
/// input a backward needs has to appear in the operator's signature.
torch::Tensor dpa4_zonal_scatter(torch::Tensor zonal,
                                 torch::Tensor radial,
                                 torch::Tensor dst,
                                 torch::Tensor dst_order,
                                 torch::Tensor dst_rowptr,
                                 torch::Tensor node_scale,
                                 c10::SymInt node_count,
                                 bool accumulate_double) {
  const at::cuda::OptionalCUDAGuard device_guard(zonal.device());
  const int lmax = prepare_inputs(zonal, radial, "dpa4_zonal_scatter");
  const int64_t n_node_64 = node_count.expect_int();
  TORCH_CHECK(n_node_64 >= 0,
              "dpa4_zonal_scatter: node_count must be non-negative");
  TORCH_CHECK(n_node_64 > 0 || zonal.size(0) == 0,
              "dpa4_zonal_scatter: an empty node set cannot have edges");
  const auto dev = zonal.device();
  TORCH_CHECK(dst_order.device() == dev &&
                  dst_order.scalar_type() == torch::kLong &&
                  dst_order.dim() == 1 && dst_order.size(0) == zonal.size(0),
              "dpa4_zonal_scatter: dst_order must be cuda int64 (E,)");
  TORCH_CHECK(dst_rowptr.device() == dev &&
                  dst_rowptr.scalar_type() == torch::kLong &&
                  dst_rowptr.dim() == 1 && dst_rowptr.size(0) == n_node_64 + 1,
              "dpa4_zonal_scatter: dst_rowptr must be cuda int64 (N + 1,)");
  TORCH_CHECK(node_scale.device() == dev &&
                  node_scale.scalar_type() == torch::kFloat &&
                  node_scale.dim() == 1 && node_scale.size(0) == n_node_64,
              "dpa4_zonal_scatter: node_scale must be cuda fp32 (N,)");

  const int n_node = static_cast<int>(n_node_64);
  const int n_row = static_cast<int>(zonal.size(1));
  const int n_channel = static_cast<int>(radial.size(2));
  // The packed node layout carries the scalar row the embedding leaves zero.
  auto out = torch::empty({n_node, n_row + 1, n_channel}, radial.options());
  if (n_node == 0 || n_channel == 0) {
    return out;
  }

  dst_order = dst_order.contiguous();
  dst_rowptr = dst_rowptr.contiguous();
  node_scale = node_scale.contiguous();

  const unsigned blocks = static_cast<unsigned>((n_node + kWarps - 1) / kWarps);
  const auto stream = at::cuda::getCurrentCUDAStream();
#define DPA4_DEGREE(LV)                                                \
  case LV: {                                                           \
    const auto kernel = accumulate_double                              \
                            ? zonal_scatter_fwd_kernel<LV, double>     \
                            : zonal_scatter_fwd_kernel<LV, float>;     \
    kernel<<<dim3(blocks), dim3(kThreads), 0, stream>>>(               \
        zonal.data_ptr<float>(), radial.data_ptr<float>(),             \
        dst_order.data_ptr<int64_t>(), dst_rowptr.data_ptr<int64_t>(), \
        node_scale.data_ptr<float>(), out.data_ptr<float>(), n_node,   \
        n_channel, zonal.stride(0), radial.stride(0));                 \
    break;                                                             \
  }
  switch (lmax) {
#include "device/nv/dpa4/rows/degrees.def"
  }
#undef DPA4_DEGREE
  dpa4::check_launch("dpa4_zonal_scatter");
  return out;
}

std::tuple<torch::Tensor, torch::Tensor> dpa4_zonal_scatter_backward(
    torch::Tensor grad_out,
    torch::Tensor zonal,
    torch::Tensor radial,
    torch::Tensor dst,
    torch::Tensor node_scale) {
  const at::cuda::OptionalCUDAGuard device_guard(zonal.device());
  const int lmax = prepare_inputs(zonal, radial, "dpa4_zonal_scatter_backward");
  const auto dev = zonal.device();
  const int64_t n_edge = zonal.size(0);
  TORCH_CHECK(
      grad_out.device() == dev && grad_out.scalar_type() == torch::kFloat &&
          grad_out.dim() == 3 && grad_out.size(1) == zonal.size(1) + 1 &&
          grad_out.size(2) == radial.size(2),
      "dpa4_zonal_scatter_backward: grad_out must be cuda fp32 "
      "(N, R + 1, C)");
  TORCH_CHECK(grad_out.size(0) > 0 || n_edge == 0,
              "dpa4_zonal_scatter_backward: an empty node set cannot have "
              "edges");
  TORCH_CHECK(dst.device() == dev &&
                  (dst.scalar_type() == torch::kLong ||
                   dst.scalar_type() == torch::kInt) &&
                  dst.dim() == 1 && dst.size(0) == n_edge,
              "dpa4_zonal_scatter_backward: dst must be cuda int32 or int64 "
              "(E,)");
  TORCH_CHECK(
      node_scale.device() == dev && node_scale.scalar_type() == torch::kFloat &&
          node_scale.dim() == 1 && node_scale.size(0) == grad_out.size(0),
      "dpa4_zonal_scatter_backward: node_scale must be cuda fp32 (N,)");

  auto g_zonal = torch::empty(zonal.sizes(), zonal.options());
  auto g_radial = torch::empty(radial.sizes(), radial.options());
  const int n_slot = static_cast<int>(radial.size(1));
  const int n_channel = static_cast<int>(radial.size(2));
  if (n_edge == 0 || n_channel == 0) {
    g_zonal.zero_();
    return {g_zonal, g_radial};
  }

  grad_out = grad_out.contiguous();
  dst = dst.scalar_type() == torch::kLong ? dst.contiguous()
                                          : dst.to(torch::kLong).contiguous();
  node_scale = node_scale.contiguous();

  const unsigned blocks = static_cast<unsigned>((n_edge + kWarps - 1) / kWarps);
  const auto stream = at::cuda::getCurrentCUDAStream();
#define DPA4_DEGREE(LV)                                                        \
  case LV:                                                                     \
    zonal_scatter_bwd_kernel<LV><<<dim3(blocks), dim3(kThreads), 0, stream>>>( \
        grad_out.data_ptr<float>(), zonal.data_ptr<float>(),                   \
        radial.data_ptr<float>(), dst.data_ptr<int64_t>(),                     \
        node_scale.data_ptr<float>(), g_zonal.data_ptr<float>(),               \
        g_radial.data_ptr<float>(), n_edge, n_channel, n_slot,                 \
        zonal.stride(0), radial.stride(0));                                    \
    break;
  switch (lmax) {
#include "device/nv/dpa4/rows/degrees.def"
  }
#undef DPA4_DEGREE
  dpa4::check_launch("dpa4_zonal_scatter_backward");
  return {g_zonal, g_radial};
}

void deepmd::register_cuda_zonal_scatter(torch::Library& definitions,
                                         torch::Library& cuda) {
  definitions.def(
      "dpa4_zonal_scatter(Tensor zonal, Tensor radial, Tensor dst, "
      "Tensor dst_order, Tensor dst_rowptr, Tensor node_scale, "
      "SymInt node_count, bool accumulate_double=False) -> Tensor");
  cuda.impl("dpa4_zonal_scatter", &dpa4_zonal_scatter);
  definitions.def(
      "dpa4_zonal_scatter_backward(Tensor grad_out, Tensor zonal, "
      "Tensor radial, Tensor dst, Tensor node_scale) -> "
      "(Tensor g_zonal, Tensor g_radial)");
  cuda.impl("dpa4_zonal_scatter_backward", &dpa4_zonal_scatter_backward);
}
