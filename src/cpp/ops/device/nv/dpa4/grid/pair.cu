// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Fused grid pair product for SeZM / DPA4 inference.
//
// Every grid operator of the model -- the parameter-free node product, the
// polynomial grid MLP, and the branch mixer at a single branch -- evaluates the
// same core expression on coefficient operands:
//
//   out = from_grid( to_grid(left) * to_grid(right) )
//
// Written as three tensor contractions with ``P`` coefficient slots, ``G`` grid
// points and ``C`` channels,
//
//   lg[n, g, c] = sum_p T[g, p] * left[n, p, c]
//   rg[n, g, c] = sum_p T[g, p] * right[n, p, c]
//   out[n, p, c] = sum_g F[g, p] * lg[n, g, c] * rg[n, g, c]
//
// A grid field contains G / P times as many values as its coefficient
// tensor. Each warp accumulates the product in coefficient space and
// stages both projectors in row blocks. A warp covers CPW channels with
// GROUP lanes per channel. Each lane holds three coefficient slices in
// forward and five in backward. Each slice pads ceil(P / GROUP) values
// to a multiple of four. A block stages 2 * GB * GROUP * SL floats.
//
// Numerics are IEEE fp32. The grid sum runs in the natural order of ``g``, so
// the result is bitwise reproducible.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <torch/library.h>
#include <torch/types.h>

#include <optional>
#include <tuple>

#include "device/nv/dispatch/launch_check.h"
#include "device/nv/dpa4/grid/parity.cuh"
#include "device/nv/registration/operators.h"

namespace {

using deepmd::grid::block_rows;
using deepmd::grid::group_for;
using deepmd::grid::kWarp;
using deepmd::grid::slice_axpy;
using deepmd::grid::slice_dot;
using deepmd::grid::slice_len;
using deepmd::grid::slice_sum;

constexpr int kThreads = 128;
constexpr int kWarps = kThreads / kWarp;

template <int P, bool Reverse>
struct DensePlan {
  static constexpr int GROUP = group_for(P, Reverse ? 5 : 3);
  static constexpr int CPW = kWarp / GROUP;
  static constexpr int SL = slice_len(P, GROUP);
  static constexpr int GB = block_rows(GROUP * SL);
  static constexpr int projector = GB * GROUP * SL;
  static constexpr int bytes = 2 * projector * sizeof(float);

  int pg;
  int64_t base;
  bool live;

  __device__ DensePlan(int n_node, int c_wide) {
    const int warp = blockIdx.x * kWarps + threadIdx.x / kWarp;
    const int lane = threadIdx.x % kWarp;
    pg = lane / CPW;
    const int chunks = (c_wide + CPW - 1) / CPW;
    const int node = warp / chunks;
    const int channel = (warp % chunks) * CPW + lane % CPW;
    live = node < n_node && channel < c_wide;
    base = static_cast<int64_t>(node) * P * c_wide + channel;
  }
};

/// Stage one block of both projectors, reordered for the lane split.
///
/// Slice ``pg`` of grid row ``g`` lands contiguously at ``[g][pg][.]``, so a
/// lane reads its own coefficients as 16-byte vectors and the lanes of one
/// slice share the address. Pad slots are zeroed and multiply zero operands.
template <int P, int GROUP>
__device__ __forceinline__ void stage_block(const float* __restrict__ to_grid,
                                            const float* __restrict__ from_grid,
                                            float* sm_t,
                                            float* sm_f,
                                            int g0,
                                            int rows) {
  constexpr int SL = slice_len(P, GROUP);
  const int span = GROUP * SL;
  for (int i = threadIdx.x; i < rows * span; i += kThreads) {
    const int g = i / span;
    const int rest = i - g * span;
    const int pg = rest / SL;
    const int k = rest - pg * SL;
    const int slot = pg + k * GROUP;
    const int64_t src = static_cast<int64_t>(g0 + g) * P + slot;
    sm_t[i] = (slot < P) ? to_grid[src] : 0.f;
    sm_f[i] = (slot < P) ? from_grid[src] : 0.f;
  }
}

/// One warp per ``(node, channel block)`` pair.
///
/// ``P`` sizes the coefficient vectors and ``GROUP`` the lane split, both
/// compile-time so the register arrays and the reduction unroll.
template <int P>
__global__ __launch_bounds__(kThreads) void grid_pair_fwd_kernel(
    const float* __restrict__ left,
    const float* __restrict__ right,
    const float* __restrict__ to_grid,
    const float* __restrict__ from_grid,
    float* __restrict__ out,
    int n_node,
    int c_wide,
    int n_grid) {
  using Plan = DensePlan<P, false>;
  constexpr int GROUP = Plan::GROUP;
  constexpr int CPW = Plan::CPW;
  constexpr int SL = Plan::SL;
  constexpr int GB = Plan::GB;
  const auto [pg, base, live] = Plan(n_node, c_wide);
  extern __shared__ float sm[];
  float* sm_t = sm;
  float* sm_f = sm + Plan::projector;

  // === Step 1. Load this lane's coefficient slice ===
  float lv[SL];
  float rv[SL];
  float acc[SL];
#pragma unroll
  for (int k = 0; k < SL; ++k) {
    const int slot = pg + k * GROUP;
    const bool has = live && slot < P;
    const int64_t at = base + static_cast<int64_t>(slot) * c_wide;
    lv[k] = has ? left[at] : 0.f;
    rv[k] = has ? right[at] : 0.f;
    acc[k] = 0.f;
  }

  // === Step 2. Walk the grid one staged block at a time ===
  for (int g0 = 0; g0 < n_grid; g0 += GB) {
    const int rows = min(GB, n_grid - g0);
    __syncthreads();
    stage_block<P, GROUP>(to_grid, from_grid, sm_t, sm_f, g0, rows);
    __syncthreads();
    const float* my_t = sm_t + pg * SL;
    const float* my_f = sm_f + pg * SL;
#pragma unroll 2
    for (int g = 0; g < rows; ++g) {
      const int off = g * GROUP * SL;
      const float lg = slice_sum<GROUP, CPW>(slice_dot<SL>(my_t + off, lv));
      const float rg = slice_sum<GROUP, CPW>(slice_dot<SL>(my_t + off, rv));
      slice_axpy<SL>(my_f + off, lg * rg, acc);
    }
  }

  // === Step 3. Store this lane's slice of the result ===
  if (!live) {
    return;
  }
#pragma unroll
  for (int k = 0; k < SL; ++k) {
    const int slot = pg + k * GROUP;
    if (slot < P) {
      out[base + static_cast<int64_t>(slot) * c_wide] = acc[k];
    }
  }
}

template <int P>
__global__ __launch_bounds__(kThreads) void grid_pair_bwd_kernel(
    const float* __restrict__ grad_out,
    const float* __restrict__ left,
    const float* __restrict__ right,
    const float* __restrict__ to_grid,
    const float* __restrict__ from_grid,
    float* __restrict__ g_left,
    float* __restrict__ g_right,
    int n_node,
    int c_wide,
    int n_grid) {
  using Plan = DensePlan<P, true>;
  constexpr int GROUP = Plan::GROUP;
  constexpr int CPW = Plan::CPW;
  constexpr int SL = Plan::SL;
  constexpr int GB = Plan::GB;
  const auto [pg, base, live] = Plan(n_node, c_wide);
  extern __shared__ float sm[];
  float* sm_t = sm;
  float* sm_f = sm + Plan::projector;

  // === Step 1. Load this lane's coefficient slice ===
  float lv[SL];
  float rv[SL];
  float go[SL];
  float gl[SL];
  float gr[SL];
#pragma unroll
  for (int k = 0; k < SL; ++k) {
    const int slot = pg + k * GROUP;
    const bool has = live && slot < P;
    const int64_t at = base + static_cast<int64_t>(slot) * c_wide;
    lv[k] = has ? left[at] : 0.f;
    rv[k] = has ? right[at] : 0.f;
    go[k] = has ? grad_out[at] : 0.f;
    gl[k] = 0.f;
    gr[k] = 0.f;
  }

  // === Step 2. Walk the grid one staged block at a time ===
  for (int g0 = 0; g0 < n_grid; g0 += GB) {
    const int rows = min(GB, n_grid - g0);
    __syncthreads();
    stage_block<P, GROUP>(to_grid, from_grid, sm_t, sm_f, g0, rows);
    __syncthreads();
    const float* my_t = sm_t + pg * SL;
    const float* my_f = sm_f + pg * SL;
#pragma unroll 2
    for (int g = 0; g < rows; ++g) {
      const int off = g * GROUP * SL;
      const float lg = slice_sum<GROUP, CPW>(slice_dot<SL>(my_t + off, lv));
      const float rg = slice_sum<GROUP, CPW>(slice_dot<SL>(my_t + off, rv));
      const float gv = slice_sum<GROUP, CPW>(slice_dot<SL>(my_f + off, go));
      slice_axpy<SL>(my_t + off, gv * rg, gl);
      slice_axpy<SL>(my_t + off, gv * lg, gr);
    }
  }

  // === Step 3. Store this lane's slice of both cotangents ===
  if (!live) {
    return;
  }
#pragma unroll
  for (int k = 0; k < SL; ++k) {
    const int slot = pg + k * GROUP;
    if (slot < P) {
      const int64_t at = base + static_cast<int64_t>(slot) * c_wide;
      g_left[at] = gl[k];
      g_right[at] = gr[k];
    }
  }
}

// Slots and even-degree counts for degrees one to six on a single
// sphere frame or three rotation-group frames. Dense and parity products
// support the same coefficient spaces.
#define DPA4_GRID_FOR_EACH_P(macro)                                         \
  macro(4, 1) macro(9, 6) macro(12, 3) macro(16, 6) macro(25, 15)           \
      macro(27, 18) macro(36, 15) macro(48, 18) macro(49, 28) macro(75, 45) \
          macro(108, 45) macro(147, 84)

// One thread per coefficient constructs the inverse permutation. Atomic
// exchange gives duplicate indices a single owner even for malformed input.
__global__ void check_parity_order(const int64_t* order) {
  extern __shared__ int inverse[];
  const int index = threadIdx.x;
  const int64_t slot = order[index];
  CUDA_KERNEL_ASSERT(slot >= 0 && slot < blockDim.x);
  atomicExch(inverse + slot, index);
  __syncthreads();
  CUDA_KERNEL_ASSERT(inverse[slot] == index);
}

template <bool Reverse>
void dispatch_parity(int slots,
                     deepmd::grid::ParityProduct product,
                     cudaStream_t stream) {
  using deepmd::grid::launch_parity;
  using deepmd::grid::Layout;
  check_parity_order<<<1, slots, slots * sizeof(int), stream>>>(product.order);
  dpa4::check_launch("dpa4_grid_pair parity order");
#define DPA4_PARITY_LAUNCH(P, E)                                     \
  case P:                                                            \
    launch_parity<P, E, Layout::Separate, Reverse>(product, stream); \
    break;
  switch (slots) { DPA4_GRID_FOR_EACH_P(DPA4_PARITY_LAUNCH) }
#undef DPA4_PARITY_LAUNCH
}

int even_slots(int64_t slots) {
#define DPA4_PARITY_COUNT(P, E) \
  case P:                       \
    return E;
  switch (slots) { DPA4_GRID_FOR_EACH_P(DPA4_PARITY_COUNT) }
#undef DPA4_PARITY_COUNT
  return 0;
}

/// Blocks covering every ``(node, channel block)`` pair of one launch.
dim3 warp_grid(int n_node, int c_wide, int channels) {
  const int64_t warps =
      static_cast<int64_t>(n_node) * ((c_wide + channels - 1) / channels);
  return dim3(static_cast<unsigned>((warps + kWarps - 1) / kWarps));
}

void check_grid_inputs(const torch::Tensor& left,
                       const torch::Tensor& right,
                       const torch::Tensor& to_grid,
                       const torch::Tensor& from_grid,
                       const std::optional<torch::Tensor>& order,
                       int64_t even_count,
                       const char* what) {
  TORCH_CHECK(left.is_cuda() && left.scalar_type() == torch::kFloat, what,
              ": operands must be cuda fp32");
  const auto dev = left.device();
  TORCH_CHECK(right.device() == dev && right.scalar_type() == torch::kFloat,
              what, ": right must be cuda fp32 on the left device");
  TORCH_CHECK(left.dim() == 3 && right.sizes() == left.sizes(), what,
              ": operands must be (N, P, C) of equal shape");
  TORCH_CHECK(!order.has_value() || left.size(2) % kWarp == 0, what,
              ": parity channel width must be a multiple of 32");
  const int expected_even = even_slots(left.size(1));
  TORCH_CHECK(expected_even > 0, what, " does not support P = ", left.size(1),
              " coefficient slots.");
  TORCH_CHECK(
      to_grid.device() == dev && to_grid.scalar_type() == torch::kFloat &&
          from_grid.device() == dev && from_grid.scalar_type() == torch::kFloat,
      what, ": projectors must be cuda fp32 on the operand device");
  TORCH_CHECK(to_grid.dim() == 2 && from_grid.dim() == 2 &&
                  to_grid.size(1) == left.size(1) &&
                  from_grid.sizes() == to_grid.sizes(),
              what, ": projectors must both be (G, P)");
  if (order.has_value()) {
    TORCH_CHECK(order->device() == dev &&
                    order->scalar_type() == torch::kLong && order->dim() == 1 &&
                    order->size(0) == left.size(1) && order->is_contiguous(),
                what,
                ": parity order must be a contiguous cuda int64 slot "
                "permutation");
    TORCH_CHECK(even_count == expected_even, what,
                ": unsupported parity partition: slots=", left.size(1),
                " even_count=", even_count);
  } else {
    TORCH_CHECK(even_count == 0, what, ": even_count requires a parity order");
  }
}

}  // namespace

torch::Tensor dpa4_grid_pair(torch::Tensor left,
                             torch::Tensor right,
                             torch::Tensor to_grid,
                             torch::Tensor from_grid,
                             const std::optional<torch::Tensor>& parity_order,
                             int64_t even_count) {
  const at::cuda::OptionalCUDAGuard device_guard(left.device());
  check_grid_inputs(left, right, to_grid, from_grid, parity_order, even_count,
                    "dpa4_grid_pair");

  auto out = torch::empty(left.sizes(), left.options());
  const int n_node = static_cast<int>(left.size(0));
  const int p_dim = static_cast<int>(left.size(1));
  const int c_wide = static_cast<int>(left.size(2));
  const int n_grid = static_cast<int>(to_grid.size(0));
  if (n_node == 0 || c_wide == 0) {
    return out;
  }
  left = left.contiguous();
  right = right.contiguous();
  to_grid = to_grid.contiguous();
  from_grid = from_grid.contiguous();
  auto stream = at::cuda::getCurrentCUDAStream();
#define DPA4_LAUNCH_GRID_FWD(PV, EV)                                \
  case PV:                                                          \
    grid_pair_fwd_kernel<PV>                                        \
        <<<warp_grid(n_node, c_wide, DensePlan<PV, false>::CPW),    \
           dim3(kThreads), DensePlan<PV, false>::bytes, stream>>>(  \
            left.data_ptr<float>(), right.data_ptr<float>(),        \
            to_grid.data_ptr<float>(), from_grid.data_ptr<float>(), \
            out.data_ptr<float>(), n_node, c_wide, n_grid);         \
    break;
  if (parity_order.has_value()) {
    dispatch_parity<false>(
        p_dim,
        {n_node, c_wide, n_grid, to_grid.data_ptr<float>(),
         from_grid.data_ptr<float>(), parity_order->data_ptr<int64_t>(),
         left.data_ptr<float>(), right.data_ptr<float>(), nullptr,
         out.data_ptr<float>(), nullptr},
        stream);
  } else {
    switch (p_dim) { DPA4_GRID_FOR_EACH_P(DPA4_LAUNCH_GRID_FWD) }
  }
#undef DPA4_LAUNCH_GRID_FWD
  dpa4::check_launch("dpa4_grid_pair");
  return out;
}

std::tuple<torch::Tensor, torch::Tensor> dpa4_grid_pair_backward(
    torch::Tensor grad_out,
    torch::Tensor left,
    torch::Tensor right,
    torch::Tensor to_grid,
    torch::Tensor from_grid,
    const std::optional<torch::Tensor>& parity_order,
    int64_t even_count) {
  const at::cuda::OptionalCUDAGuard device_guard(left.device());
  check_grid_inputs(left, right, to_grid, from_grid, parity_order, even_count,
                    "dpa4_grid_pair_backward");
  TORCH_CHECK(grad_out.device() == left.device() &&
                  grad_out.scalar_type() == torch::kFloat &&
                  grad_out.sizes() == left.sizes(),
              "dpa4_grid_pair_backward: grad_out must match left in device, "
              "dtype and shape");

  auto g_left = torch::empty(left.sizes(), left.options());
  auto g_right = torch::empty(right.sizes(), right.options());
  const int n_node = static_cast<int>(left.size(0));
  const int p_dim = static_cast<int>(left.size(1));
  const int c_wide = static_cast<int>(left.size(2));
  const int n_grid = static_cast<int>(to_grid.size(0));
  if (n_node == 0 || c_wide == 0) {
    return {g_left, g_right};
  }
  grad_out = grad_out.contiguous();
  left = left.contiguous();
  right = right.contiguous();
  to_grid = to_grid.contiguous();
  from_grid = from_grid.contiguous();
  auto stream = at::cuda::getCurrentCUDAStream();
#define DPA4_LAUNCH_GRID_BWD(PV, EV)                               \
  case PV:                                                         \
    grid_pair_bwd_kernel<PV>                                       \
        <<<warp_grid(n_node, c_wide, DensePlan<PV, true>::CPW),    \
           dim3(kThreads), DensePlan<PV, true>::bytes, stream>>>(  \
            grad_out.data_ptr<float>(), left.data_ptr<float>(),    \
            right.data_ptr<float>(), to_grid.data_ptr<float>(),    \
            from_grid.data_ptr<float>(), g_left.data_ptr<float>(), \
            g_right.data_ptr<float>(), n_node, c_wide, n_grid);    \
    break;
  if (parity_order.has_value()) {
    dispatch_parity<true>(
        p_dim,
        {n_node, c_wide, n_grid, to_grid.data_ptr<float>(),
         from_grid.data_ptr<float>(), parity_order->data_ptr<int64_t>(),
         left.data_ptr<float>(), right.data_ptr<float>(),
         grad_out.data_ptr<float>(), g_left.data_ptr<float>(),
         g_right.data_ptr<float>()},
        stream);
  } else {
    switch (p_dim) { DPA4_GRID_FOR_EACH_P(DPA4_LAUNCH_GRID_BWD) }
  }
#undef DPA4_LAUNCH_GRID_BWD
  dpa4::check_launch("dpa4_grid_pair_backward");
  return {g_left, g_right};
}

void deepmd::register_cuda_grid_pair(torch::Library& definitions,
                                     torch::Library& cuda) {
  definitions.def(
      "dpa4_grid_pair(Tensor left, Tensor right, Tensor to_grid, "
      "Tensor from_grid, Tensor? parity_order=None, int even_count=0) -> "
      "Tensor");
  cuda.impl("dpa4_grid_pair", &dpa4_grid_pair);
  definitions.def(
      "dpa4_grid_pair_backward(Tensor grad_out, Tensor left, Tensor right, "
      "Tensor to_grid, Tensor from_grid, Tensor? parity_order=None, int "
      "even_count=0) -> (Tensor g_left, Tensor g_right)");
  cuda.impl("dpa4_grid_pair_backward", &dpa4_grid_pair_backward);
}
