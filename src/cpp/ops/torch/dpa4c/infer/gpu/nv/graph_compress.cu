// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Torch bindings of the compressed degree-wise DPA4C descriptor.
//

#include <ATen/cuda/CUDAContext.h>
#include <ATen/ops/_assert_async.h>
#include <ATen/record_function.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <torch/library.h>
#include <torch/types.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "block_launch.h"
#include "block_scans.h"
#include "comm/border_exchange.h"
#include "comm/communicator.h"
#include "dispatch/gpu/nv/device_profile.h"
#include "dpa4c/infer/payload.h"
#include "frame_results.h"
#include "graph/canonical_index.h"
#include "graph/gpu/nv/canonical_pair.h"
#include "graph/gpu/nv/frame.h"
#include "graph/node_type_summary.h"
#include "graph/pair_potential.h"
#include "graph_compress_launch.h"
#include "local_node_extent.h"
#include "long_range/gpu/nv/domain_exchange.h"
#include "long_range/gpu/nv/readout/charge_readout.h"
#include "long_range/gpu/nv/readout/readout_tiles.h"

#ifndef DEEPMD_ENABLE_DPA4_ALL_SHAPES
#define DEEPMD_ENABLE_DPA4_ALL_SHAPES 0
#endif

namespace deepmd_dpa4c {
namespace {

namespace lr = deepmd::long_range;
using deepmd::FittingNetwork;
using deepmd::FittingRuns;
using deepmd::take_transposed_weights;
using deepmd::long_range::evaluate_frame;

template <int Channels, int Lmax, int SpinMode>
Dimensions dimensions_of() {
  using P = Profile<Channels, Lmax, SpinMode>;
  return {P::MomentWidth,
          P::StateStride,
          P::OutputWidth,
          P::OutputStride,
          P::OutputDivisor,
          P::C1,
          P::Geometry.coupling_count,
          P::Cs,
          P::Basis,
          SpinMode};
}

/// Layouts are defined for the full profile family. Compiled shape queries
/// and launches use only the configurations enabled in the current build.
template <class Body>
auto with_profile(const char* op, int channels, int lmax, const Body& body) {
  const auto select_degree = [&](auto width) {
    switch (lmax) {
      case 2:
        return body(width, std::integral_constant<int, 2>{});
      case 3:
        return body(width, std::integral_constant<int, 3>{});
      case 4:
        return body(width, std::integral_constant<int, 4>{});
      default:
        TORCH_CHECK(false, op, ": unsupported lmax ", lmax);
    }
  };
#define DPA4C_WIDTH(C) \
  if (channels == C) return select_degree(std::integral_constant<int, C>{});
  DPA4C_FOR_EACH_CHANNEL(DPA4C_WIDTH)
#undef DPA4C_WIDTH
  TORCH_CHECK(false, op, ": unsupported channels ", channels);
}

/// Whether the edge scans prefetch the bond vectors of a canonical graph whose
/// edge storage holds `bytes` of them: when they exceed the L2 cache of the
/// current device, as those of a graph that fills the storage then stream from
/// DRAM.
bool prefetches_bonds(long bytes) {
  return bytes > deepmd::current_device_caps().l2_bytes;
}

Dimensions profile_dimensions(
    const char* op, int channels, int lmax, bool has_spin, long output_width) {
  return with_profile(op, channels, lmax, [&](auto width, auto degree) {
    constexpr int C = decltype(width)::value;
    constexpr int L = decltype(degree)::value;
    if (!has_spin) {
      return dimensions_of<C, L, 0>();
    }
    const auto orbit = dimensions_of<C, L, 1>();
    if (output_width == orbit.output_width) {
      return orbit;
    }
    const auto exchange = dimensions_of<C, L, 2>();
    TORCH_CHECK(output_width == exchange.output_width, op,
                ": spin calibration requires ", orbit.output_width, " or ",
                exchange.output_width, " values, got ", output_width);
    return exchange;
  });
}

template <int Channels, int Lmax>
BlockWidths block_widths_of(int descriptor_stride) {
  using B = BlockProfile<Channels, Lmax>;
  return {B::SourceWidth, B::CotangentWidth, B::TransportWidth, B::NodeWidth,
          B::record_width(descriptor_stride)};
}

BlockWidths block_widths(const char* op, int channels, int lmax, int stride) {
  return with_profile(op, channels, lmax, [&](auto width, auto degree) {
    return block_widths_of<decltype(width)::value, decltype(degree)::value>(
        stride);
  });
}

bool dpa4c_all_shapes_available() { return DEEPMD_ENABLE_DPA4_ALL_SHAPES != 0; }

bool dpa4c_shape_compiled(int64_t channels,
                          int64_t lmax,
                          bool has_blocks,
                          int64_t spin_mode) {
  if (spin_mode < 0 || spin_mode > 2) {
    return false;
  }
  const SpinLayout layout =
      spin_mode == 0 ? SpinLayout::None : SpinLayout::Inline;
  bool has_first = false;
#define DPA4C_BISPECTRUM_FIRST(C, L, LAYOUT)            \
  if (channels == C && lmax == L && layout == LAYOUT) { \
    has_first = true;                                   \
  }
#include "compiled_shapes.inc"
  if (!has_first) {
    return false;
  }
  if (has_blocks) {
    bool has_block = false;
#define DPA4C_BISPECTRUM_BLOCK(C, L) \
  if (channels == C && lmax == L) {  \
    has_block = true;                \
  }
#include "compiled_shapes.inc"
    if (!has_block) {
      return false;
    }
  }
  return true;
}

IndexKind index_kind_of(const char* op, const torch::Tensor& edge_index) {
  switch (edge_index.scalar_type()) {
    case torch::kInt32:
    case torch::kUInt32:
      return IndexKind::Bits32;
    case torch::kInt64:
      return IndexKind::Bits64;
    default:
      TORCH_CHECK(false, op,
                  ": edge_index must be int32, uint32, or int64, got ",
                  edge_index.scalar_type());
  }
}

struct TensorCheck {
  const char* op;
  torch::Device device;

  void operator()(const char* name,
                  const torch::Tensor& tensor,
                  torch::ScalarType dtype,
                  int alignment = 1) const {
    TORCH_CHECK(tensor.is_cuda() && tensor.device() == device &&
                    tensor.is_contiguous() && tensor.scalar_type() == dtype,
                op, ": ", name, " must be contiguous ", dtype, " on ", device,
                ", got ", tensor.scalar_type(), " on ", tensor.device(),
                " with strides ", tensor.strides());
    TORCH_CHECK(
        !tensor.numel() ||
            reinterpret_cast<std::uintptr_t>(tensor.data_ptr()) % alignment ==
                0,
        op, ": ", name, " must be ", alignment, "-byte aligned");
  }
};

Arguments build_arguments(const char* op,
                          const Payload& payload,
                          const torch::Tensor& edge_vec,
                          int channels,
                          const Dimensions& widths) {
  const long node_count = payload.destination_row_ptr.numel() - 1;
  const int type_count = static_cast<int>(payload.type_embedding.size(0));
  const torch::Device device = edge_vec.device();
  const TensorCheck check_tensor{op, device};
  check_tensor("edge_vec", edge_vec, torch::kFloat32);
  TORCH_CHECK(payload.edge_index.device() == device &&
                  payload.edge_index.is_contiguous(),
              op, ": edge_index must be contiguous on ", device);
  check_tensor("destination_row_ptr", payload.destination_row_ptr,
               torch::kInt64);
  check_tensor("atype", payload.atype, torch::kInt64);
  check_tensor("table", payload.table, torch::kFloat32, 16);
  check_tensor("basis_table", payload.basis_table, torch::kFloat32, 16);
  check_tensor("basis_matrix", payload.basis_matrix, torch::kFloat32, 16);
  check_tensor("pair_film", payload.pair_film, torch::kFloat32, 8);
  check_tensor("pair_mixing", payload.pair_mixing, torch::kFloat32, 16);
  check_tensor("type_embedding", payload.type_embedding, torch::kFloat32);
  check_tensor("readout_matrices", payload.readout_matrices, torch::kFloat32);
  check_tensor("coupling_meta", payload.coupling_meta, torch::kInt32);
  check_tensor("coupling_entry", payload.coupling_entry, torch::kInt32);
  check_tensor("coupling_value", payload.coupling_value, torch::kFloat32);
  check_tensor("output_mean", payload.output_mean, torch::kFloat32);
  check_tensor("output_inv_std", payload.output_inv_std, torch::kFloat32);
  check_tensor("contact_edges", payload.contact_edges, torch::kFloat32);
  if (payload.destination_order.defined()) {
    TORCH_CHECK(payload.edge_index.dim() == 2 &&
                    payload.edge_index.size(0) >= 1 &&
                    payload.edge_index.size(1) == edge_vec.size(0),
                op, ": edge_index must include one source per edge");
    TORCH_CHECK(!payload.edge_mask.numel() ||
                    payload.edge_mask.numel() == edge_vec.size(0),
                op, ": edge_mask must be empty or have one entry per edge");
    check_tensor("destination_order", payload.destination_order,
                 payload.edge_index.scalar_type());
    check_tensor("edge_mask", payload.edge_mask, torch::kBool);
  }
  TORCH_CHECK(
      payload.canonical ||
          payload.destination_order.numel() == edge_vec.size(0),
      op,
      ": non-canonical input requires one destination_order entry per edge");
  TORCH_CHECK(payload.atype.dim() == 1, op,
              ": atype must be one-dimensional, got ", payload.atype.sizes());
  TORCH_CHECK(payload.atype.size(0) == node_count, op,
              ": atype and destination_row_ptr describe different node counts");
  const int radial_modes =
      check_tables(op, payload, channels, widths.degree_one,
                   widths.coupling_records, widths.output_width);
  TORCH_CHECK(edge_vec.dim() == 2 && edge_vec.size(1) == 3, op,
              ": edge_vec must have shape (E, 3), got ", edge_vec.sizes());
  // A low-rank table shares the knots of the radial table and holds the
  // degree-one channels, the basis functions and the modes.
  if (payload.basis_table.numel() != 0) {
    TORCH_CHECK(widths.basis > 0, op, ": ", channels,
                " channels admit no low-rank radial table for spin_mode=",
                widths.spin_mode);
    check_shape(op, "basis_table", payload.basis_table,
                {payload.table.size(0),
                 6 * (widths.degree_one + widths.basis + radial_modes)});
    check_shape(op, "basis_matrix", payload.basis_matrix,
                {widths.basis, channels - widths.degree_one});
  } else {
    TORCH_CHECK(payload.basis_matrix.numel() == 0, op,
                ": a low-rank expansion requires its table");
  }
  const bool has_spin = payload.spin.dim() == 2;
  if (has_spin) {
    check_tensor("spin", payload.spin, torch::kFloat32);
    check_tensor("spin_pair", payload.spin_pair, torch::kFloat32, 8);
    check_tensor("spin_type", payload.spin_type, torch::kFloat32, 16);
    check_shape(op, "spin", payload.spin, {node_count, 3});
    check_shape(
        op, "spin_pair", payload.spin_pair,
        {static_cast<long>(type_count) * type_count, widths.spin_channels, 2});
    check_shape(op, "spin_type", payload.spin_type, {type_count, 4});
  } else {
    TORCH_CHECK(payload.spin.dim() == 1 && payload.spin.numel() == 0 &&
                    payload.spin_pair.numel() == 0 &&
                    payload.spin_type.numel() == 0,
                op,
                ": absent spin must be a rank-one empty tensor, "
                "and spin tables require a spin input");
  }

  Arguments arguments;
  arguments.spin_mode = widths.spin_mode;
  arguments.spin = has_spin ? payload.spin.data_ptr<float>() : nullptr;
  arguments.spin_pair =
      has_spin ? payload.spin_pair.data_ptr<float>() : nullptr;
  arguments.spin_type =
      has_spin ? payload.spin_type.data_ptr<float>() : nullptr;
  arguments.node_count = node_count;
  arguments.system_node_count = node_count;
  arguments.edge_count = edge_vec.size(0);
  arguments.lmax = static_cast<int>(payload.lmax);
  arguments.interval_count = static_cast<int>(payload.table.size(0));
  arguments.type_count = type_count;
  arguments.table_width = channels + radial_modes;
  arguments.radial_modes = radial_modes;
  arguments.coupling_count = static_cast<int>(payload.coupling_meta.size(0));
  arguments.table_stride = static_cast<float>(payload.table_stride);
  arguments.table_max = static_cast<float>(payload.table_max);
  arguments.rcut = static_cast<float>(payload.rcut);
  arguments.eps = static_cast<float>(payload.eps);
  arguments.degree_floor = static_cast<float>(payload.degree_floor);
  if (payload.contact_edges.numel() != 0) {
    arguments.contact_edges = payload.contact_edges.data_ptr<float>();
    arguments.contact_inner = static_cast<float>(payload.contact_inner);
  }
  arguments.canonical = payload.canonical;
  arguments.prefetch_bonds =
      payload.canonical &&
      prefetches_bonds(edge_vec.size(0) * 3 * static_cast<long>(sizeof(float)));
  arguments.index_kind = index_kind_of(op, payload.edge_index);
  arguments.edge_index = payload.edge_index.data_ptr();
  if (payload.destination_order.defined() &&
      payload.destination_order.numel()) {
    arguments.destination_order = payload.destination_order.data_ptr();
  }
  arguments.edge_vec = edge_vec.data_ptr<float>();
  if (payload.edge_mask.defined() && payload.edge_mask.numel()) {
    arguments.edge_mask = payload.edge_mask.data_ptr<bool>();
  }
  arguments.destination_row_ptr = payload.destination_row_ptr.data_ptr<long>();
  if (payload.basis_table.numel() != 0) {
    arguments.basis_table = payload.basis_table.data_ptr<float>();
    arguments.basis_matrix = payload.basis_matrix.data_ptr<float>();
  }
  arguments.atype = payload.atype.data_ptr<long>();
  arguments.table = payload.table.data_ptr<float>();
  arguments.pair_film = payload.pair_film.data_ptr<float>();
  arguments.pair_mixing =
      radial_modes != 0 ? payload.pair_mixing.data_ptr<float>() : nullptr;
  arguments.type_embedding = payload.type_embedding.data_ptr<float>();
  arguments.readout_matrices = payload.readout_matrices.data_ptr<float>();
  arguments.coupling_meta = payload.coupling_meta.data_ptr<int>();
  arguments.coupling_entry = payload.coupling_entry.data_ptr<int>();
  arguments.coupling_value = payload.coupling_value.data_ptr<float>();
  arguments.output_mean = payload.output_mean.data_ptr<float>();
  arguments.output_inv_std = payload.output_inv_std.data_ptr<float>();
  return arguments;
}

void check_pair_table(const char* op,
                      const torch::Tensor& table,
                      const torch::Device& device,
                      long types) {
  TORCH_CHECK(table.is_cuda() && table.device() == device &&
                  table.is_contiguous() &&
                  table.scalar_type() == torch::kFloat32 &&
                  table.sizes() ==
                      torch::IntArrayRef({types * types, deepmd::kPairRow}),
              op, ": pair_table must be a contiguous float32 tensor on ",
              device, " with shape (", types * types, ", ", deepmd::kPairRow,
              "), got ", table.sizes(), " on ", table.device());
}

/// Words that one scan of the node types of a canonical system writes,
/// allocated cleared, for the edge kernels that follow it: whether any node
/// carries a type other than that of node zero, which selects the folded scans
/// (`Arguments::type_mismatch`), and the bitmap of the node types, which
/// numbers the types of a system for the slotted scans
/// (`Arguments::type_present`).
struct NodeTypeWords {
  int type_mismatch;
  unsigned type_present[kTypeWords];
};

/// Fold the node types that the threads of a block have scanned into `words`.
/// Every thread of the block takes part: `same` tells whether all of the
/// thread's nodes carry the type of node zero, and `present` the bitmap of
/// their types.
__device__ __forceinline__ void publish_node_types(
    bool same, const unsigned (&present)[kTypeWords], NodeTypeWords* words) {
  constexpr int kLanes = 32;
#pragma unroll
  for (int word = 0; word < kTypeWords; ++word) {
    unsigned bits = present[word];
#pragma unroll
    for (int offset = kLanes / 2; offset > 0; offset >>= 1) {
      bits |= __shfl_xor_sync(0xffffffffu, bits, offset);
    }
    if (threadIdx.x % kLanes == 0 && bits != 0) {
      atomicOr(&words->type_present[word], bits);
    }
  }
  if (!__syncthreads_and(same) && threadIdx.x == 0) {
    atomicOr(&words->type_mismatch, 1);
  }
}

// Scan the node types of a canonical system into `words`.
__global__ void node_type_kernel(long count,
                                 const long* __restrict__ atype,
                                 NodeTypeWords* __restrict__ words) {
  const long first = atype[0];
  bool same = true;
  unsigned present[kTypeWords] = {};
  for (long node = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
       node < count; node += static_cast<long>(blockDim.x) * gridDim.x) {
    const long type = atype[node];
    same &= deepmd::scan_node_type(type, first, present);
  }
  publish_node_types(same, present, words);
}

/// Bitmap of the node types of `words` for a launch that its slotted scans
/// may serve: one whose types, the padding type included, the bitmap covers,
/// of at most `kFoldedModes` radial modes, whose descriptor carries modes or
/// a low-rank table for the slots to hold. Null for every other launch, whose
/// systems the other kernels of the profile scan.
const unsigned* present_types(const Arguments& arguments,
                              const NodeTypeWords* words) {
  const bool slotted_features =
      arguments.radial_modes > 0 || arguments.basis_table != nullptr;
  return slotted_features && arguments.type_count <= 32 * kTypeWords &&
                 arguments.radial_modes <= kFoldedModes
             ? words->type_present
             : nullptr;
}

/// Scan the node types of a canonical system (see `NodeTypeWords`) and point
/// the launch at the words.
torch::Tensor scan_node_types(const torch::Tensor& atype,
                              Arguments& arguments,
                              cudaStream_t stream) {
  auto words =
      torch::zeros({static_cast<long>(sizeof(NodeTypeWords) / sizeof(int))},
                   atype.options().dtype(torch::kInt32));
  auto* node_types = reinterpret_cast<NodeTypeWords*>(words.data_ptr<int>());
  const long count = atype.numel();
  if (count > 0) {
    constexpr int kThreads = 256;
    const int blocks = static_cast<int>(
        std::min<long>((count + kThreads - 1) / kThreads, 1024));
    node_type_kernel<<<blocks, kThreads, 0, stream>>>(
        count, atype.data_ptr<long>(), node_types);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  arguments.type_mismatch = &node_types->type_mismatch;
  arguments.type_present = present_types(arguments, node_types);
  return words;
}

std::tuple<torch::Tensor, torch::Tensor> descriptor_forward(
    const char* op, const Payload& payload, const torch::Tensor& edge_vec) {
  TORCH_CHECK(edge_vec.is_cuda(), op, ": edge_vec must be a CUDA tensor");
  const c10::cuda::CUDAGuard device_guard(edge_vec.device());
  const bool has_spin = payload.spin.dim() == 2;
  const int channels = checked_channels(op, payload);
  const Dimensions widths =
      profile_dimensions(op, channels, static_cast<int>(payload.lmax), has_spin,
                         payload.output_inv_std.numel());
  auto edge_vec_float = edge_vec.to(torch::kFloat32).contiguous();
  Arguments arguments =
      build_arguments(op, payload, edge_vec_float, channels, widths);
  const long node_count = arguments.node_count;
  auto options = edge_vec.options().dtype(torch::kFloat32);
  if (node_count == 0) {
    return {torch::empty({0, widths.output_width}, options),
            torch::empty({0, widths.state_stride}, options)};
  }
  auto descriptor_buf =
      torch::empty({node_count, widths.output_stride}, options);
  auto state = torch::empty({node_count, widths.state_stride}, options);
  const auto stream = at::cuda::getCurrentCUDAStream();
  arguments.descriptor = descriptor_buf.data_ptr<float>();
  arguments.state_out = state.data_ptr<float>();
  const torch::Tensor node_types =
      payload.canonical ? scan_node_types(payload.atype, arguments, stream)
                        : torch::Tensor();
  dispatch(channels, false, arguments, stream);
  auto descriptor =
      widths.output_stride == widths.output_width
          ? descriptor_buf
          : descriptor_buf.narrow(1, 0, widths.output_width).contiguous();
  return {descriptor, state};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
descriptor_backward(const char* op,
                    const Payload& payload,
                    const torch::Tensor& edge_vec,
                    const torch::Tensor& descriptor_gradient,
                    const torch::Tensor& state,
                    const torch::Tensor& pair_table,
                    const torch::Tensor& pair_seed,
                    bool reuse_state) {
  TORCH_CHECK(edge_vec.is_cuda(), op, ": edge_vec must be a CUDA tensor");
  const c10::cuda::CUDAGuard device_guard(edge_vec.device());
  const bool has_spin = payload.spin.dim() == 2;
  const int channels = checked_channels(op, payload);
  const Dimensions widths =
      profile_dimensions(op, channels, static_cast<int>(payload.lmax), has_spin,
                         payload.output_inv_std.numel());
  auto edge_vec_float = edge_vec.to(torch::kFloat32).contiguous();
  Arguments arguments =
      build_arguments(op, payload, edge_vec_float, channels, widths);
  const long node_count = arguments.node_count;
  TORCH_CHECK(state.is_cuda() && state.device() == edge_vec.device() &&
                  state.is_contiguous() &&
                  state.scalar_type() == torch::kFloat32 &&
                  state.sizes() ==
                      torch::IntArrayRef({node_count, widths.state_stride}),
              op, ": invalid saved state");
  TORCH_CHECK(
      descriptor_gradient.is_cuda() &&
          descriptor_gradient.device() == edge_vec.device() &&
          descriptor_gradient.numel() == node_count * widths.output_width,
      op, ": invalid descriptor gradient");
  auto float_options = edge_vec.options().dtype(torch::kFloat32);
  const auto absent = [&float_options] {
    return torch::empty({0}, float_options);
  };
  const bool has_pair = pair_table.defined() && pair_table.numel() != 0;
  auto pair_energy =
      has_pair ? torch::zeros({node_count, 1},
                              edge_vec.options().dtype(torch::kFloat64))
               : torch::empty({0}, edge_vec.options().dtype(torch::kFloat64));
  if (node_count == 0) {
    auto edge_gradient = torch::zeros(edge_vec.sizes(), edge_vec.options());
    if (has_spin) {
      return {edge_gradient, torch::empty({node_count, 3}, float_options),
              torch::zeros(edge_vec.sizes(), float_options), pair_energy};
    }
    return {edge_gradient, absent(), absent(), pair_energy};
  }
  auto descriptor_gradient_float =
      descriptor_gradient.to(torch::kFloat32).contiguous();
  if (widths.output_stride != widths.output_width) {
    auto padded =
        torch::zeros({node_count, widths.output_stride}, float_options);
    padded.narrow(1, 0, widths.output_width)
        .copy_(descriptor_gradient_float.reshape(
            {node_count, widths.output_width}));
    descriptor_gradient_float = padded;
  }
  auto edge_gradient = torch::empty(edge_vec.sizes(), float_options);
  auto moment_gradient = reuse_state ? state : torch::empty_like(state);
  auto spin_gradient =
      has_spin ? torch::empty({node_count, 3}, float_options) : absent();
  auto edge_spin_gradient =
      has_spin ? torch::empty(edge_vec.sizes(), float_options) : absent();
  const auto stream = at::cuda::getCurrentCUDAStream();
  auto pair_seed_c = has_pair ? pair_seed.contiguous() : torch::Tensor();
  arguments.descriptor_gradient = descriptor_gradient_float.data_ptr<float>();
  arguments.state = state.data_ptr<float>();
  arguments.moment_gradient = moment_gradient.data_ptr<float>();
  arguments.edge_gradient = edge_gradient.data_ptr<float>();
  if (has_spin) {
    arguments.spin_gradient = spin_gradient.data_ptr<float>();
    arguments.edge_spin_gradient = edge_spin_gradient.data_ptr<float>();
  }
  if (has_pair) {
    TORCH_CHECK(pair_seed_c.is_cuda() &&
                    pair_seed_c.device() == edge_vec.device() &&
                    pair_seed_c.numel() == node_count &&
                    pair_seed_c.scalar_type() == torch::kFloat64,
                op,
                ": pair_seed must be an fp64 "
                "CUDA tensor on the device of edge_vec with one entry per "
                "node");
    check_pair_table(op, pair_table, edge_vec.device(), arguments.type_count);
    arguments.pair_table = pair_table.data_ptr<float>();
    arguments.pair_seed = pair_seed_c.data_ptr<double>();
    arguments.pair_energy = pair_energy.data_ptr<double>();
  }
  const torch::Tensor node_types =
      payload.canonical ? scan_node_types(payload.atype, arguments, stream)
                        : torch::Tensor();
  dispatch(channels, true, arguments, stream);
  return {edge_gradient.to(edge_vec.scalar_type()), spin_gradient,
          edge_spin_gradient, pair_energy};
}

std::tuple<torch::Tensor, torch::Tensor> dpa4c_graph_compress(
    torch::Tensor edge_vec,
    torch::Tensor edge_index,
    torch::Tensor edge_mask,
    torch::Tensor destination_order,
    torch::Tensor destination_row_ptr,
    torch::Tensor atype,
    torch::Tensor table,
    torch::Tensor basis_table,
    torch::Tensor basis_matrix,
    torch::Tensor pair_film,
    torch::Tensor pair_mixing,
    torch::Tensor type_embedding,
    torch::Tensor readout_matrices,
    torch::Tensor coupling_meta,
    torch::Tensor coupling_entry,
    torch::Tensor coupling_value,
    torch::Tensor output_mean,
    torch::Tensor output_inv_std,
    torch::Tensor spin,
    torch::Tensor spin_pair,
    torch::Tensor spin_type,
    torch::Tensor contact_edges,
    bool canonical,
    int64_t lmax,
    double table_stride,
    double table_max,
    double rcut,
    double eps,
    double degree_floor,
    double contact_inner,
    std::optional<std::vector<torch::Tensor>> split_tensors) {
  constexpr const char* op = "dpa4c_graph_compress";
  check_split_tensors(op, split_tensors);
  const Payload payload{edge_index,          edge_mask,      destination_order,
                        destination_row_ptr, atype,          table,
                        basis_table,         basis_matrix,   pair_film,
                        pair_mixing,         type_embedding, readout_matrices,
                        coupling_meta,       coupling_entry, coupling_value,
                        output_mean,         output_inv_std, spin,
                        spin_pair,           spin_type,      contact_edges,
                        canonical,           lmax,           table_stride,
                        table_max,           rcut,           eps,
                        degree_floor,        contact_inner};
  return descriptor_forward(op, payload, edge_vec);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
dpa4c_graph_compress_backward(
    torch::Tensor descriptor_gradient,
    torch::Tensor state,
    torch::Tensor edge_vec,
    torch::Tensor edge_index,
    torch::Tensor edge_mask,
    torch::Tensor destination_order,
    torch::Tensor destination_row_ptr,
    torch::Tensor atype,
    torch::Tensor table,
    torch::Tensor basis_table,
    torch::Tensor basis_matrix,
    torch::Tensor pair_film,
    torch::Tensor pair_mixing,
    torch::Tensor type_embedding,
    torch::Tensor readout_matrices,
    torch::Tensor coupling_meta,
    torch::Tensor coupling_entry,
    torch::Tensor coupling_value,
    torch::Tensor output_mean,
    torch::Tensor output_inv_std,
    torch::Tensor spin,
    torch::Tensor spin_pair,
    torch::Tensor spin_type,
    torch::Tensor contact_edges,
    bool canonical,
    int64_t lmax,
    double table_stride,
    double table_max,
    double rcut,
    double eps,
    double degree_floor,
    double contact_inner,
    torch::Tensor pair_table,
    torch::Tensor pair_seed,
    std::optional<std::vector<torch::Tensor>> split_tensors) {
  constexpr const char* op = "dpa4c_graph_compress_backward";
  check_split_tensors(op, split_tensors);
  const Payload payload{edge_index,          edge_mask,      destination_order,
                        destination_row_ptr, atype,          table,
                        basis_table,         basis_matrix,   pair_film,
                        pair_mixing,         type_embedding, readout_matrices,
                        coupling_meta,       coupling_entry, coupling_value,
                        output_mean,         output_inv_std, spin,
                        spin_pair,           spin_type,      contact_edges,
                        canonical,           lmax,           table_stride,
                        table_max,           rcut,           eps,
                        degree_floor,        contact_inner};
  return descriptor_backward(op, payload, edge_vec, descriptor_gradient, state,
                             pair_table, pair_seed, false);
}

std::tuple<torch::Tensor, torch::Tensor> dpa4c_canonical_compress(
    torch::Tensor edge_vec,
    torch::Tensor source,
    torch::Tensor destination_row_ptr,
    torch::Tensor atype,
    torch::Tensor table,
    torch::Tensor basis_table,
    torch::Tensor basis_matrix,
    torch::Tensor pair_film,
    torch::Tensor pair_mixing,
    torch::Tensor type_embedding,
    torch::Tensor readout_matrices,
    torch::Tensor coupling_meta,
    torch::Tensor coupling_entry,
    torch::Tensor coupling_value,
    torch::Tensor output_mean,
    torch::Tensor output_inv_std,
    torch::Tensor spin,
    torch::Tensor spin_pair,
    torch::Tensor spin_type,
    torch::Tensor contact_edges,
    int64_t lmax,
    double table_stride,
    double table_max,
    double rcut,
    double eps,
    double degree_floor,
    double contact_inner,
    std::optional<std::vector<torch::Tensor>> split_tensors) {
  constexpr const char* op = "dpa4c_canonical_compress";
  check_split_tensors(op, split_tensors);
  source = deepmd::canonical_source_view(source, edge_vec.size(0), op);
  const Payload payload{source,
                        {},
                        {},
                        destination_row_ptr,
                        atype,
                        table,
                        basis_table,
                        basis_matrix,
                        pair_film,
                        pair_mixing,
                        type_embedding,
                        readout_matrices,
                        coupling_meta,
                        coupling_entry,
                        coupling_value,
                        output_mean,
                        output_inv_std,
                        spin,
                        spin_pair,
                        spin_type,
                        contact_edges,
                        true,
                        lmax,
                        table_stride,
                        table_max,
                        rcut,
                        eps,
                        degree_floor,
                        contact_inner};
  return descriptor_forward(op, payload, edge_vec);
}

template <bool ReuseState>
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
dpa4c_canonical_compress_backward(
    torch::Tensor descriptor_gradient,
    torch::Tensor state,
    torch::Tensor edge_vec,
    torch::Tensor source,
    torch::Tensor destination_row_ptr,
    torch::Tensor atype,
    torch::Tensor table,
    torch::Tensor basis_table,
    torch::Tensor basis_matrix,
    torch::Tensor pair_film,
    torch::Tensor pair_mixing,
    torch::Tensor type_embedding,
    torch::Tensor readout_matrices,
    torch::Tensor coupling_meta,
    torch::Tensor coupling_entry,
    torch::Tensor coupling_value,
    torch::Tensor output_mean,
    torch::Tensor output_inv_std,
    torch::Tensor spin,
    torch::Tensor spin_pair,
    torch::Tensor spin_type,
    torch::Tensor contact_edges,
    int64_t lmax,
    double table_stride,
    double table_max,
    double rcut,
    double eps,
    double degree_floor,
    double contact_inner,
    std::optional<std::vector<torch::Tensor>> split_tensors) {
  constexpr const char* op = ReuseState
                                 ? "dpa4c_canonical_compress_backward_inplace"
                                 : "dpa4c_canonical_compress_backward";
  check_split_tensors(op, split_tensors);
  source = deepmd::canonical_source_view(source, edge_vec.size(0), op);
  const Payload payload{source,
                        {},
                        {},
                        destination_row_ptr,
                        atype,
                        table,
                        basis_table,
                        basis_matrix,
                        pair_film,
                        pair_mixing,
                        type_embedding,
                        readout_matrices,
                        coupling_meta,
                        coupling_entry,
                        coupling_value,
                        output_mean,
                        output_inv_std,
                        spin,
                        spin_pair,
                        spin_type,
                        contact_edges,
                        true,
                        lmax,
                        table_stride,
                        table_max,
                        rcut,
                        eps,
                        degree_floor,
                        contact_inner};
  auto [edge, magnetic, edge_magnetic, pair_energy] = descriptor_backward(
      op, payload, edge_vec, descriptor_gradient, state, {}, {}, ReuseState);
  return {edge, magnetic, edge_magnetic};
}

using Extent = deepmd::LocalNodeExtent;
using Derivative = FittingRuns::Derivative;

/// Words of one evaluation, allocated cleared: those of the scan of the node
/// types, which the prologue performs, and the arrivals counted by the
/// last-block reduction of the epilogue.
struct EvaluationWords {
  NodeTypeWords node_types;
  unsigned int arrivals;
};

// Per-node preparation of one evaluation: the node types with virtual atoms
// (negative types) mapped onto type zero, the ownership mask that selects the
// energy-contributing nodes -- a real atom among the leading ``n_local``
// nodes of its frame -- as the int32 output mask, as the fp64 cotangent that
// seeds the fitting backward and, unless ``charged`` is null, as the boolean
// mask of the nodes that carry the charges of a long-range module, and
// cleared fixed-point force totals. The frame of a node comes from
// ``frame_row_ptr`` when the batch holds several frames and is frame zero
// otherwise. Virtual and out-of-frame rows carry no type or moment. Halo
// rows retain both, since they can contribute to a neighbor's features.
__global__ void energy_force_prologue_kernel(
    long node_count,
    long frame_count,
    const long* __restrict__ n_node,
    const long* __restrict__ n_local,
    const long* __restrict__ frame_row_ptr,
    const long* __restrict__ atype,
    long type_count,
    long* __restrict__ node_type,
    const float* __restrict__ spin,
    float* __restrict__ node_spin,
    double* __restrict__ seed,
    int* __restrict__ mask,
    bool* __restrict__ charged,
    unsigned long long* __restrict__ force,
    unsigned long long* __restrict__ spin_force,
    EvaluationWords* __restrict__ words) {
  const long end = frame_count > 1 ? frame_row_ptr[frame_count] : n_node[0];
  const long first = end > 0 && atype[0] >= 0 ? atype[0] : 0;
  bool same = true;
  unsigned present[kTypeWords] = {};
  for (long node = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
       node < node_count; node += static_cast<long>(blockDim.x) * gridDim.x) {
    const long raw = node < end ? atype[node] : -1;
    CUDA_KERNEL_ASSERT(raw < type_count);
    node_type[node] = raw < 0 ? 0 : raw;
    if (spin) {
#pragma unroll
      for (int component = 0; component < 3; ++component) {
        const long entry = node * 3 + component;
        node_spin[entry] = raw < 0 ? 0.0f : spin[entry];
      }
    }
    same &= deepmd::scan_node_type(raw, first, present);
    const auto span =
        deepmd::resolve_node_frame_span(node, frame_count, frame_row_ptr);
    const bool owned =
        deepmd::node_is_local_owned(node, span, n_local, raw >= 0);
    seed[node] = owned ? 1.0 : 0.0;
    mask[node] = owned ? 1 : 0;
    if (charged != nullptr) {
      charged[node] = owned;
    }
#pragma unroll
    for (int word = 0; word < kForceWords; ++word) {
      if (force) {
        force[node * kForceWords + word] = 0ull;
      }
      if (spin_force != nullptr) {
        spin_force[node * kForceWords + word] = 0ull;
      }
    }
  }
  publish_node_types(same, present, &words->node_types);
}

// === Further message-passing blocks ===

using deepmd::HaloPlan;

/// The validated border plan of an energy-force evaluation. The send list,
/// the swaps and the communicator come together, for a descriptor of further
/// blocks; a plan with halo rows serves a single frame.
HaloPlan halo_plan(const char* op,
                   const std::optional<torch::Tensor>& send_nodes,
                   const std::optional<torch::Tensor>& swaps,
                   const std::optional<torch::Tensor>& communicator,
                   long node_count,
                   long frame_count,
                   long block_count,
                   const torch::Tensor& n_local) {
  const int given = static_cast<int>(send_nodes.has_value()) +
                    static_cast<int>(swaps.has_value()) +
                    static_cast<int>(communicator.has_value());
  if (given == 0) {
    // A one-block descriptor evaluates only owned centers. Ghost rows
    // remain available as sources and receive their force and virial.
    const long owned =
        block_count == 0 && frame_count == 1
            ? deepmd::LocalNodeExtent::lookup(n_local.data_ptr(), node_count)
            : node_count;
    return {torch::Tensor(), torch::Tensor(), torch::Tensor(), owned};
  }
  TORCH_CHECK(given == 3, op,
              ": the send list, the swaps and the communicator of a border "
              "plan are given together");
  TORCH_CHECK(block_count > 0, op,
              ": a border plan refreshes the halo rows that further "
              "message-passing blocks read, but the descriptor has one block");
  TORCH_CHECK(send_nodes->device() == n_local.device(), op,
              ": the border send list must be on the graph's device");
  const long owned = deepmd::check_border_plan(*send_nodes, *swaps,
                                               *communicator, node_count, op);
  TORCH_CHECK(owned == node_count || frame_count == 1, op,
              ": a border plan with halo rows serves a node set of one "
              "frame, got ",
              frame_count, " frames");
  at::_assert_async(n_local.sum() == owned,
                    "the halo plan's owned-node count must match n_local");
  return {*send_nodes, *swaps, *communicator, owned};
}

__global__ void check_block_cutoff(const float* record, float cutoff) {
  CUDA_KERNEL_ASSERT(record[kCutoff] == cutoff);
}

/// The further blocks of ``blocks`` and ``block_rcut``, whose cutoffs must not
/// rise from block to block above ``rcut``, that of the first block. Without
/// the cutoffs, every block scans the edges of the first, whose messages
/// beyond its own cutoff vanish with its envelope.
FurtherBlocks further_blocks(
    const char* op,
    const std::optional<torch::Tensor>& blocks,
    const std::optional<std::vector<double>>& block_rcut,
    double rcut,
    const torch::Device& device,
    BlockWidths widths) {
  FurtherBlocks further{blocks.value_or(torch::Tensor()), {}, widths};
  TORCH_CHECK(!further.records.defined() || further.records.dim() == 2, op,
              ": the records of the further blocks must form a matrix, got ",
              further.records.sizes());
  const long count = further.count();
  if (count) {
    const TensorCheck check_tensor{op, device};
    check_tensor("blocks", further.records, torch::kFloat32, 16);
    TORCH_CHECK(further.records.size(1) == widths.record, op,
                ": block records must have ", widths.record, " columns, got ",
                further.records.sizes());
  }
  further.cutoffs = block_rcut ? *block_rcut : std::vector<double>(count, rcut);
  TORCH_CHECK(static_cast<long>(further.cutoffs.size()) == count, op,
              ": block_rcut must hold the cutoff of every further block, one "
              "per record of blocks; got ",
              further.cutoffs.size(), " cutoff(s) for ", count, " record(s)");
  for (long b = 0; b < count; ++b) {
    const double previous = b == 0 ? rcut : further.cutoffs[b - 1];
    TORCH_CHECK(further.cutoffs[b] > 0.0 && further.cutoffs[b] <= previous, op,
                ": the cutoff of further block ", b + 1,
                " must be positive and at most ", previous,
                " Å, that of the block before; got ", further.cutoffs[b], " Å");
  }
  if (count > 0 && block_rcut.has_value()) {
    for (long b = 0; b < count; ++b) {
      check_block_cutoff<<<1, 1, 0, at::cuda::getCurrentCUDAStream()>>>(
          further.records.data_ptr<float>() + b * further.records.size(1),
          static_cast<float>(further.cutoffs[b]));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return further;
}

/// Clear buffers when rows remain unwritten or a kernel accumulates results.
torch::Tensor node_buffer(bool clear_rows,
                          at::IntArrayRef shape,
                          const torch::TensorOptions& options) {
  return clear_rows ? torch::zeros(shape, options)
                    : torch::empty(shape, options);
}

using Tensor = torch::Tensor;
using Routes = std::optional<std::vector<int64_t>>;

/// A field solve consumes the complete descriptor of every owned real atom.
struct ChargeEvaluation {
  lr::ChargeHead& head;
  const lr::ChargeInteraction& interaction;
  const Tensor& coord;
  const std::optional<Tensor>& box;
  const Tensor& communicator;
  Routes routes;
};

struct EnergyOutputs {
  Tensor energy, atom_energy, force, virial, atom_virial, force_mag, mask;
};

// Energy, force and virial of one compressed inference step, evaluated over
// runs of consecutive destination nodes.
//
// Destination-sorted CSR gives a run a contiguous span of the edge axis and
// assigns every edge to exactly one destination, so the runs partition the
// work rather than splitting any reduction. Folding the descriptor, the
// fitting, the descriptor backward and the force assembly into one operator
// lets a run retire its descriptor, its cotangent and its moment state before
// the next run starts, and unless the per-atom virial is requested no
// edge-scale cotangent is materialized: the edge backward adds the source
// half of every force onto the fixed-point totals and reduces the
// destination half and the virial over its own row.
// A local single-block evaluation reuses its state buffer after each run.
// The backward scan reconstructs edge amplitudes. With multiple blocks, it
// also recomputes earlier readouts from saved moments.
//
// The operator also owns the node bookkeeping around the network: the
// ownership mask that selects the energy-contributing nodes, the masked node
// energies, the frame totals and the conversion of the fixed-point force
// totals, so that one evaluation of a single frame adds a prologue, an
// epilogue and the fill that clears their words to its descriptor and fitting
// kernels.
//
// The per-atom virial is attributed to source nodes and is the one output
// that reads the source CSR. A caller that does not want it passes two-entry
// placeholders of zeros in its place; the per-atom virial is then returned as
// zeros and the edge cotangents are never stored. A graph of one node and two
// edge slots reads such placeholders as a complete source CSR of no edge, with
// the same result.
//
// An invalid contribution or fixed-point total marks its frame like a
// non-finite energy. The carry words preserve cancellation between edges.
//
// Every reduction has a fixed order for a given graph and kernel
// configuration, so an evaluation is reproducible bit for bit on one device;
// the configuration follows from the device, so another device may differ in
// the last bits.
//
// The frame counts ``n_node`` sum to at most the node count, and ``n_local``
// does not exceed them; nodes past their sum belong to no frame and enter no
// total.
//
// The loop lives here rather than in Python because its trip count follows a
// dynamic node count, which export cannot trace.
EnergyOutputs evaluate_energy_force(
    const char* op,
    const Tensor& edge_vec,
    Payload payload,
    const Tensor& source_row_ptr,
    const Tensor& source_order,
    const Tensor& n_node,
    const Tensor& n_local,
    std::vector<Tensor>& ws,
    const std::vector<Tensor>& bs,
    const std::vector<int64_t>& resnets,
    const Tensor& w_head,
    const Tensor& b_head,
    const Tensor& bias_atom_e,
    int64_t act,
    int64_t tile,
    const Tensor& pair_table,
    Routes fitting_routes,
    const std::optional<Tensor>& blocks,
    const std::optional<Tensor>& halo_send,
    const std::optional<Tensor>& halo_swaps,
    const std::optional<Tensor>& halo_communicator,
    const std::optional<std::vector<double>>& block_rcut,
    ChargeEvaluation* charge) {
  auto& source = payload.edge_index;
  source = deepmd::canonical_source_view(source, edge_vec.size(0), op);
  const Tensor& destination_row_ptr = payload.destination_row_ptr;
  const Tensor atype = payload.atype;
  const bool source_rows = deepmd::check_canonical_inputs(
      op, edge_vec, source, destination_row_ptr, source_row_ptr, source_order,
      n_node, n_local, atype);
  const c10::cuda::CUDAGuard device_guard(edge_vec.device());
  const long node_count = atype.size(0);
  const long frame_count = n_node.size(0);
  const int channels = checked_channels(op, payload);
  const int lmax = static_cast<int>(payload.lmax);
  const bool has_spin = payload.spin.dim() == 2;
  const long type_count = payload.type_embedding.size(0) - 1;
  TORCH_CHECK(bias_atom_e.dim() == 1 && bias_atom_e.size(0) == type_count, op,
              ": the energy network must have one bias per type, expected ",
              type_count, ", got ", bias_atom_e.sizes());
  if (charge) {
    TORCH_CHECK(!has_spin, op,
                ": a descriptor with a spin condition is not supported");
    const auto& coord = charge->coord;
    TORCH_CHECK(
        coord.device() == edge_vec.device() &&
            coord.sizes() == torch::IntArrayRef({node_count, 3}) &&
            coord.scalar_type() == torch::kFloat64,
        op,
        ": coord must be a float64 tensor of shape (N, 3) on the device "
        "of edge_vec");
    const auto& bias = charge->head.bias;
    TORCH_CHECK(bias.dim() == 1 && bias.size(0) == type_count, op,
                ": the charge network must have one bias per type");
  }
  const Dimensions widths = profile_dimensions(op, channels, lmax, has_spin,
                                               payload.output_inv_std.numel());
  const FurtherBlocks further =
      further_blocks(op, blocks, block_rcut, payload.rcut, edge_vec.device(),
                     block_widths(op, channels, lmax, widths.output_stride));
  const long block_count = further.count();
  const HaloPlan halo =
      halo_plan(op, halo_send, halo_swaps, halo_communicator, node_count,
                frame_count, block_count, n_local);
  // A domain used only for force return has no incoming feature packets.
  const long local = charge ? lr::domain_rows(charge->communicator) : -1;
  const long owned = local < 0 ? halo.owned : local;
  TORCH_CHECK(owned <= node_count && (!block_count || owned == halo.owned), op,
              ": inconsistent ownership and border plan");
  const auto f32 = edge_vec.options().dtype(torch::kFloat32);
  const auto f64 = edge_vec.options().dtype(torch::kFloat64);
  const auto i64 = edge_vec.options().dtype(torch::kInt64);
  auto edge_vec_float = edge_vec.to(torch::kFloat32).contiguous();
  const auto stream = at::cuda::getCurrentCUDAStream();

  // Unannotated outputs have independent storage.
  torch::Tensor energy, virial;
  auto atom_energy = torch::empty({node_count, 1}, f64);
  auto force = torch::empty({node_count, 3}, f64);
  // Only a bound session can discard this output. Direct callers require
  // contiguous zeros when the source transpose is absent.
  const auto request = Extent::tally(n_local.data_ptr());
  const bool atomic_output = request == Extent::Tally::Atomic;
  const auto tally =
      atomic_output && !source_rows ? Extent::Tally::Global : request;
  const bool gradients = Extent::forces(tally);
  const bool atom_virial = tally == Extent::Tally::Atomic;
  auto atom_virial_output =
      atomic_output ? node_buffer(!source_rows, {node_count, 3, 3}, f32)
                    : torch::zeros({}, f32).expand({node_count, 3, 3});
  auto force_mag =
      has_spin ? torch::empty({node_count, 3}, f64) : torch::empty({0}, f32);
  auto mask =
      torch::empty({node_count}, edge_vec.options().dtype(torch::kInt32));

  // With further blocks the runs cover the owned rows alone, and every node
  // backward adds its on-site magnetic gradient, so the node buffers the
  // epilogue reads start cleared.
  const bool clear_rows = block_count > 0 || owned < node_count;
  auto raw_energy = node_buffer(clear_rows, {node_count}, f64);
  auto seed = torch::empty({node_count}, f64);
  auto charged = charge ? torch::empty({node_count}, f32.dtype(torch::kBool))
                        : torch::Tensor();
  const auto reverse_rows = gradients ? node_count : 0;
  auto force_fixed = torch::empty({reverse_rows, kForceWords}, i64);
  auto node_virial = node_buffer(clear_rows, {reverse_rows, 9}, f32);
  // The on-site magnetic gradient is node local, so a run writes only its own
  // rows. The neighbour part belongs to source nodes that other runs own and
  // accumulates in fixed point like the force.
  auto spin_gradient = has_spin
                           ? node_buffer(clear_rows, {reverse_rows, 3}, f32)
                           : torch::Tensor();
  auto spin_fixed = has_spin ? torch::empty({reverse_rows, kForceWords}, i64)
                             : torch::Tensor();
  auto edge_gradient =
      atom_virial ? torch::empty_like(edge_vec_float) : torch::Tensor();
  if (atom_virial && owned == 0) {
    edge_gradient.zero_();
  }
  const int blocks_of_epilogue = epilogue_blocks(node_count);
  auto words =
      torch::zeros({static_cast<long>(sizeof(EvaluationWords) / sizeof(int))},
                   edge_vec.options().dtype(torch::kInt32));
  auto* evaluation_words =
      reinterpret_cast<EvaluationWords*>(words.data_ptr<int>());
  // The prologue writes the type rows used by all scans. Keep the original
  // types for the ownership mask, including negative padding markers.
  payload.atype = torch::empty({node_count}, i64);
  const auto& node_type = payload.atype;
  Arguments base =
      build_arguments(op, payload, edge_vec_float, channels, widths);
  base.system_node_count = owned;
  base.type_mismatch = &evaluation_words->node_types.type_mismatch;
  base.type_present = present_types(base, &evaluation_words->node_types);
  const bool has_pair = pair_table.defined() && pair_table.numel() != 0;
  if (has_pair) {
    check_pair_table(op, pair_table, edge_vec.device(), base.type_count);
  }
  const auto empty_outputs = [&] {
    return EnergyOutputs{torch::zeros({frame_count, 1}, f64),
                         atom_energy,
                         force,
                         torch::zeros({frame_count, 3, 3}, f64),
                         atom_virial_output,
                         force_mag,
                         mask};
  };
  if (!node_count && !charge) {
    return empty_outputs();
  }
  const torch::Tensor frame_row_ptr =
      frame_count > 1 ? counts_to_offsets(n_node) : torch::Tensor();
  const auto node_spin =
      has_spin ? torch::empty_like(payload.spin) : torch::Tensor();
  if (node_count) {
    energy_force_prologue_kernel<<<blocks_of_epilogue, kEpilogueThreads, 0,
                                   stream>>>(
        node_count, frame_count, n_node.data_ptr<long>(),
        n_local.data_ptr<long>(),
        frame_count > 1 ? frame_row_ptr.data_ptr<long>() : nullptr,
        atype.data_ptr<long>(), type_count, node_type.data_ptr<long>(),
        base.spin, has_spin ? node_spin.data_ptr<float>() : nullptr,
        seed.data_ptr<double>(), mask.data_ptr<int>(),
        charge ? charged.data_ptr<bool>() : nullptr,
        gradients ? reinterpret_cast<unsigned long long*>(
                        force_fixed.data_ptr<int64_t>())
                  : nullptr,
        has_spin && gradients ? reinterpret_cast<unsigned long long*>(
                                    spin_fixed.data_ptr<int64_t>())
                              : nullptr,
        evaluation_words);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (has_spin) {
      base.spin = node_spin.data_ptr<float>();
    }
  }
  const auto wt = take_transposed_weights(ws, bs.size());
  const FittingLayerPlan plan =
      fitting_layer_plan(ws, act, FittingActivations::Elementwise);
  TORCH_CHECK(ws[0].size(0) == widths.output_width, op,
              ": first fitting weight must have ", widths.output_width,
              " rows, got ", ws[0].size(0));
  const long run = tile > 0 ? std::max<long>(1, std::min<long>(tile, owned))
                            : std::max<long>(1, owned);
  const long stride = widths.output_stride;
  auto descriptor = torch::empty({charge ? owned : run, stride}, f32);
  auto state = torch::empty(
      {charge && !block_count ? owned : run, widths.state_stride}, f32);
  const FittingNetwork fitting{plan,   ws,     wt,          bs, resnets,
                               w_head, b_head, bias_atom_e, act};
  const FittingRuns runs(stream, fitting, run, owned, std::move(fitting_routes),
                         f32,
                         gradients ? Derivative::Immediate : Derivative::None);

  // Runs aligned to complete row groups preserve the panel reduction order.
  const GraphRuns graph_runs{base,
                             descriptor,
                             charge ? stride : 0,
                             state,
                             gradients ? reinterpret_cast<unsigned long long*>(
                                             force_fixed.data_ptr<int64_t>())
                                       : nullptr,
                             node_virial,
                             edge_gradient,
                             spin_gradient,
                             spin_fixed,
                             pair_table,
                             seed,
                             raw_energy};
  const EnergyFitting energy_fitting{
      runs,
      stream,
      widths,
      node_type.data_ptr<long>(),
      gradients ? seed.data_ptr<double>() : nullptr,
      raw_energy.data_ptr<double>()};
  lr::InteractionTerms terms;
  BlockHead head{energy_fitting, {}};
  if (charge) {
    head.all = [&] {
      const lr::FrameInputs frame{
          owned,  node_type,     charged, charge->coord,        charge->box,
          n_node, frame_row_ptr, n_local, charge->communicator, stream,
          tally};
      const lr::DescriptorLayout layout{widths.output_width, stride, run};
      const auto apply = [&](const lr::FeatureReadout& response) {
        evaluate_frame(response, owned, layout, gradients, energy_fitting,
                       descriptor.data_ptr<float>());
      };
      charge->head.evaluate(frame, layout, charge->interaction, terms,
                            std::move(charge->routes), apply);
    };
  }
  torch::Tensor block_virial;
  if (block_count > 0) {
    const EdgeGraph graph{base.index_kind, destination_row_ptr, source,
                          edge_vec_float};
    block_virial = evaluate_further_blocks(
        {further, payload.rcut, graph, halo, channels, run, head, graph_runs});
  } else if (charge && !owned) {
    // Empty domains participate in the same field solve as their peers.
    head.all();
  } else {
    const long batch = charge ? owned : run;
    for (long begin = 0; begin < owned; begin += batch) {
      const long count = std::min(batch, owned - begin);
      Arguments arguments = graph_runs.window(begin, count);
      RECORD_USER_SCOPE_WITH_INPUTS(
          "deepmd::canonical_local_run",
          c10::ArrayRef<c10::IValue>({arguments.node_count}));
      dispatch(channels, false, arguments, stream);
      if (charge) {
        head.all();
      } else {
        energy_fitting(begin, count, arguments.descriptor,
                       arguments.descriptor);
      }
      if (gradients) {
        arguments.descriptor_gradient = arguments.descriptor;
        arguments.state = arguments.state_out;
        arguments.moment_gradient = arguments.state_out;
        graph_runs.attach_force(arguments);
        dispatch(channels, true, arguments, stream);
      }
    }
  }
  if (!node_count) {
    return empty_outputs();
  }
  if (!gradients && has_pair) {
    deepmd::add_pair_energy(
        stream, owned, base.destination_row_ptr, base.edge_index,
        base.index_kind == IndexKind::Bits32, base.edge_vec, base.atype,
        base.type_count, mask.data_ptr<int>(), pair_table.data_ptr<float>(),
        raw_energy.data_ptr<double>());
  }

  // The further blocks attribute the virial of every edge to the node that
  // emits it, its source, which is how the per-atom virial attributes it, so
  // the frame virial and the per-atom virial take it as it is.
  if (block_virial.defined()) {
    node_virial.add_(block_virial);
  }
  const EpilogueInputs step{n_node,
                            frame_row_ptr,
                            force_fixed,
                            raw_energy,
                            seed,
                            node_virial,
                            &evaluation_words->arrivals};
  const SpinTerms spin_terms{spin_fixed, spin_gradient, force_mag};
  const SourceVirialTerms source_terms{edge_gradient, edge_vec_float,
                                       source_row_ptr, source_order};
  finish_energy_force(stream, node_count, blocks_of_epilogue, step,
                      has_spin && gradients ? &spin_terms : nullptr,
                      atom_virial ? &source_terms : nullptr,
                      charge ? &terms : nullptr, energy, atom_energy, force,
                      virial, atom_virial_output);
  if (block_virial.defined() && atom_virial) {
    atom_virial_output.add_(block_virial.reshape({node_count, 3, 3}));
  }
  // At N=1 and two edge slots, the source CSR and its omitted form
  // have identical extents. Only the full order is a permutation, even
  // for padding. Apply the same choice to all virial terms on the device.
  if (atom_virial && node_count == 1 && source_order.numel() == 2) {
    atom_virial_output.masked_fill_(source_order[0].eq(source_order[1]), 0);
  }
  return {energy,    atom_energy, force, virial, atom_virial_output,
          force_mag, mask};
}

std::tuple<torch::Tensor,
           torch::Tensor,
           torch::Tensor,
           torch::Tensor,
           torch::Tensor,
           torch::Tensor,
           torch::Tensor>
dpa4c_canonical_compress_energy_force(
    torch::Tensor edge_vec,
    torch::Tensor source,
    torch::Tensor destination_row_ptr,
    torch::Tensor source_row_ptr,
    torch::Tensor source_order,
    torch::Tensor n_node,
    torch::Tensor n_local,
    torch::Tensor atype,
    torch::Tensor table,
    torch::Tensor basis_table,
    torch::Tensor basis_matrix,
    torch::Tensor pair_film,
    torch::Tensor pair_mixing,
    torch::Tensor type_embedding,
    torch::Tensor readout_matrices,
    torch::Tensor coupling_meta,
    torch::Tensor coupling_entry,
    torch::Tensor coupling_value,
    torch::Tensor output_mean,
    torch::Tensor output_inv_std,
    torch::Tensor spin,
    torch::Tensor spin_pair,
    torch::Tensor spin_type,
    torch::Tensor contact_edges,
    int64_t lmax,
    double table_stride,
    double table_max,
    double rcut,
    double eps,
    double degree_floor,
    double contact_inner,
    std::vector<torch::Tensor> ws,
    std::vector<torch::Tensor> bs,
    std::vector<int64_t> resnets,
    torch::Tensor w_head,
    torch::Tensor b_head,
    torch::Tensor bias_atom_e,
    int64_t act,
    int64_t tile,
    torch::Tensor pair_table,
    std::optional<std::vector<int64_t>> fitting_routes,
    std::optional<torch::Tensor> blocks,
    std::optional<torch::Tensor> halo_send,
    std::optional<torch::Tensor> halo_swaps,
    std::optional<torch::Tensor> communicator,
    std::optional<std::vector<double>> block_rcut,
    std::optional<std::vector<torch::Tensor>> split_tensors) {
  constexpr const char* op = "dpa4c_canonical_compress_energy_force";
  check_split_tensors(op, split_tensors);
  Payload payload{source,
                  {},
                  {},
                  destination_row_ptr,
                  atype,
                  table,
                  basis_table,
                  basis_matrix,
                  pair_film,
                  pair_mixing,
                  type_embedding,
                  readout_matrices,
                  coupling_meta,
                  coupling_entry,
                  coupling_value,
                  output_mean,
                  output_inv_std,
                  spin,
                  spin_pair,
                  spin_type,
                  contact_edges,
                  true,
                  lmax,
                  table_stride,
                  table_max,
                  rcut,
                  eps,
                  degree_floor,
                  contact_inner};
  auto output = evaluate_energy_force(
      op, edge_vec, std::move(payload), source_row_ptr, source_order, n_node,
      n_local, ws, bs, resnets, w_head, b_head, bias_atom_e, act, tile,
      pair_table, std::move(fitting_routes), blocks, halo_send, halo_swaps,
      communicator, block_rcut, nullptr);
  return {output.energy,      output.atom_energy, output.force, output.virial,
          output.atom_virial, output.force_mag,   output.mask};
}

std::tuple<torch::Tensor,
           torch::Tensor,
           torch::Tensor,
           torch::Tensor,
           torch::Tensor,
           torch::Tensor>
coupled_energy_force(torch::Tensor edge_vec,
                     torch::Tensor source,
                     torch::Tensor destination_row_ptr,
                     torch::Tensor source_row_ptr,
                     torch::Tensor source_order,
                     torch::Tensor n_node,
                     torch::Tensor n_local,
                     torch::Tensor atype,
                     torch::Tensor table,
                     torch::Tensor basis_table,
                     torch::Tensor basis_matrix,
                     torch::Tensor pair_film,
                     torch::Tensor pair_mixing,
                     torch::Tensor type_embedding,
                     torch::Tensor readout_matrices,
                     torch::Tensor coupling_meta,
                     torch::Tensor coupling_entry,
                     torch::Tensor coupling_value,
                     torch::Tensor output_mean,
                     torch::Tensor output_inv_std,
                     torch::Tensor spin,
                     torch::Tensor spin_pair,
                     torch::Tensor spin_type,
                     torch::Tensor contact_edges,
                     int64_t lmax,
                     double table_stride,
                     double table_max,
                     double rcut,
                     double eps,
                     double degree_floor,
                     double contact_inner,
                     std::vector<torch::Tensor> ws,
                     std::vector<torch::Tensor> bs,
                     std::vector<int64_t> resnets,
                     torch::Tensor w_head,
                     torch::Tensor b_head,
                     torch::Tensor bias_atom_e,
                     int64_t act,
                     int64_t tile,
                     std::vector<torch::Tensor> charge_ws,
                     std::vector<torch::Tensor> charge_bs,
                     std::vector<int64_t> charge_resnets,
                     torch::Tensor charge_w_head,
                     torch::Tensor charge_b_head,
                     torch::Tensor charge_bias,
                     int64_t charge_act,
                     torch::Tensor coord,
                     torch::Tensor total_charge,
                     std::optional<torch::Tensor> box,
                     torch::Tensor coefficient,
                     torch::Tensor communicator,
                     int64_t kernel,
                     int64_t channel,
                     double prefactor,
                     int64_t order,
                     double spacing,
                     Routes fitting_routes,
                     Routes charge_fitting_routes,
                     std::optional<torch::Tensor> blocks,
                     std::optional<torch::Tensor> halo_send,
                     std::optional<torch::Tensor> halo_swaps,
                     std::optional<std::vector<double>> block_rcut,
                     std::optional<torch::Tensor> pair_table,
                     std::optional<std::vector<torch::Tensor>> split_tensors) {
  constexpr const char* op = "dpa4c_canonical_compress_long_range_energy_force";
  check_split_tensors(op, split_tensors);
  Payload payload{source,
                  {},
                  {},
                  destination_row_ptr,
                  atype,
                  table,
                  basis_table,
                  basis_matrix,
                  pair_film,
                  pair_mixing,
                  type_embedding,
                  readout_matrices,
                  coupling_meta,
                  coupling_entry,
                  coupling_value,
                  output_mean,
                  output_inv_std,
                  spin,
                  spin_pair,
                  spin_type,
                  contact_edges,
                  true,
                  lmax,
                  table_stride,
                  table_max,
                  rcut,
                  eps,
                  degree_floor,
                  contact_inner};
  lr::ChargeHead head{std::move(charge_ws),
                      std::move(charge_bs),
                      std::move(charge_resnets),
                      charge_w_head,
                      charge_b_head,
                      charge_bias,
                      charge_act};
  const lr::ChargeInteraction interaction{
      total_charge, coefficient, kernel, channel, order, spacing, prefactor};
  ChargeEvaluation charge{head, interaction,  coord,
                          box,  communicator, std::move(charge_fitting_routes)};
  auto output = evaluate_energy_force(
      op, edge_vec, std::move(payload), source_row_ptr, source_order, n_node,
      n_local, ws, bs, resnets, w_head, b_head, bias_atom_e, act, tile,
      pair_table.value_or(Tensor{}), std::move(fitting_routes), blocks,
      halo_send, halo_swaps,
      halo_send ? std::optional<Tensor>(communicator) : std::nullopt,
      block_rcut, &charge);
  return {output.energy, output.atom_energy, output.force,
          output.virial, output.atom_virial, output.mask};
}

TORCH_LIBRARY_FRAGMENT(deepmd, library) {
  library.def("dpa4c_all_shapes_available() -> bool",
              &dpa4c_all_shapes_available);
  library.def(
      "dpa4c_shape_compiled(int channels, int lmax, bool has_blocks, "
      "int spin_mode) -> bool",
      &dpa4c_shape_compiled);
  library.impl("dpa4c_graph_compress", torch::kCUDA, &dpa4c_graph_compress);
  library.impl("dpa4c_graph_compress_backward", torch::kCUDA,
               &dpa4c_graph_compress_backward);
  library.impl("dpa4c_canonical_compress", torch::kCUDA,
               &dpa4c_canonical_compress);
  library.impl("dpa4c_canonical_compress_backward", torch::kCUDA,
               &dpa4c_canonical_compress_backward<false>);
  library.impl("dpa4c_canonical_compress_backward_inplace", torch::kCUDA,
               &dpa4c_canonical_compress_backward<true>);
  library.impl("dpa4c_canonical_compress_energy_force", torch::kCUDA,
               &dpa4c_canonical_compress_energy_force);
  library.impl("dpa4c_canonical_compress_long_range_energy_force", torch::kCUDA,
               &coupled_energy_force);
}

}  // namespace
}  // namespace deepmd_dpa4c
