// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Torch bindings of the compressed degree-wise DPA4C descriptor.
//
// This translation unit owns argument validation, the dispatch over the scalar
// width and the angular degree, the node-type scan, the prologue, epilogue and
// per-node kernels of the fused energy-force operator, and the operator
// registration. The descriptor kernels are instantiated in the generated
// shards of sources.cmake: one per angular degree for the widest scalar widths
// and one per width for the others.

#include <ATen/cuda/CUDAContext.h>
#include <ATen/ops/_assert_async.h>
#include <ATen/record_function.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <torch/library.h>
#include <torch/types.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "block_launch.h"
#include "comm/border_exchange.h"
#include "comm/communicator.h"
#include "comm/gpu/nv/halo_plan.h"
#include "dispatch/gpu/nv/device_profile.h"
#include "dpa4c/infer/payload.h"
#include "fitting/gpu/nv/fitting_runs.h"
#include "graph/canonical_index.h"
#include "graph/gpu/nv/canonical_pair.h"
#include "graph/gpu/nv/edge_force_virial.h"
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

namespace {

namespace lr = deepmd::long_range;
using deepmd::FittingNetwork;
using deepmd::FittingRuns;
using deepmd::take_transposed_weights;
using deepmd::long_range::evaluate_frame;
using deepmd_dpa4c::Arguments;
using deepmd_dpa4c::BlockArguments;
using deepmd_dpa4c::BlockStage;
using deepmd_dpa4c::FirstStage;
using deepmd_dpa4c::IndexKind;
using deepmd_dpa4c::kBlockHeads;
using deepmd_dpa4c::kFoldedModes;
using deepmd_dpa4c::kForceRangeWord;
using deepmd_dpa4c::kForceWords;
using deepmd_dpa4c::kTypeWords;
using deepmd_dpa4c::Profile;

#define DPA4C_CHECK_LAUNCH(name)                                              \
  do {                                                                        \
    const cudaError_t error = cudaGetLastError();                             \
    TORCH_CHECK(error == cudaSuccess, name, ": ", cudaGetErrorString(error)); \
  } while (0)

/// Every width the host must reproduce to validate one operator invocation.
struct Dimensions {
  int moment_width;
  int state_stride;
  int output_width;
  int output_stride;
  int divisor_offset;
  int degree_one;
  int coupling_records;
  int spin_channels;
  int basis;
  int spin_mode;
};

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

deepmd_dpa4c::SpinLayout spin_layout_of(std::uint8_t spin_mode) {
  using deepmd_dpa4c::SpinLayout;
  TORCH_CHECK(spin_mode <= 2, "dpa4c_graph_compress: unsupported spin_mode ",
              static_cast<int>(spin_mode));
  return spin_mode == 0 ? SpinLayout::None : SpinLayout::Inline;
}

template <int Channels, int Lmax, deepmd_dpa4c::SpinLayout Layout>
void launch_for_layout(bool backward,
                       const Arguments& arguments,
                       cudaStream_t stream) {
  if (backward) {
    deepmd_dpa4c::launch_backward<Channels, Lmax, Layout>(arguments, stream);
  } else {
    deepmd_dpa4c::launch_forward<Channels, Lmax, Layout>(arguments, stream);
  }
}

void dispatch(int channels,
              bool backward,
              const Arguments& arguments,
              cudaStream_t stream) {
  using deepmd_dpa4c::SpinLayout;
  const SpinLayout layout = spin_layout_of(arguments.spin_mode);
#define DPA4C_BISPECTRUM_FIRST(C, L, LAYOUT)                      \
  if (channels == C && arguments.lmax == L && layout == LAYOUT) { \
    launch_for_layout<C, L, LAYOUT>(backward, arguments, stream); \
    DPA4C_CHECK_LAUNCH("dpa4c_graph_compress");                   \
    return;                                                       \
  }
#include "compiled_shapes.inc"
  TORCH_CHECK(false, "dpa4c_graph_compress: uncompiled CUDA shape (channels=",
              channels, ", lmax=", arguments.lmax,
              ", spin_mode=", static_cast<int>(arguments.spin_mode),
              "); rebuild with -DDEEPMD_ENABLE_DPA4_ALL_SHAPES=ON for "
              "non-preset custom shapes");
}

/// One stage of the first block of a descriptor of several blocks.
void dispatch_first_stage(int channels,
                          FirstStage stage,
                          const Arguments& arguments,
                          cudaStream_t stream) {
  using deepmd_dpa4c::SpinLayout;
  const SpinLayout layout = spin_layout_of(arguments.spin_mode);
#define DPA4C_BISPECTRUM_FIRST(C, L, LAYOUT)                                  \
  if (channels == C && arguments.lmax == L && layout == LAYOUT) {             \
    deepmd_dpa4c::launch_first_stage<C, L, LAYOUT>(stage, arguments, stream); \
    DPA4C_CHECK_LAUNCH("dpa4c first-block stage");                            \
    return;                                                                   \
  }
#include "compiled_shapes.inc"
  TORCH_CHECK(false,
              "dpa4c_graph_compress: uncompiled CUDA first-block shape "
              "(channels=",
              channels, ", lmax=", arguments.lmax,
              ", spin_mode=", static_cast<int>(arguments.spin_mode),
              "); rebuild with -DDEEPMD_ENABLE_DPA4_ALL_SHAPES=ON for "
              "non-preset custom shapes");
}

/// One stage of a further message-passing block.
void dispatch_block(int channels,
                    BlockStage stage,
                    const BlockArguments& arguments,
                    cudaStream_t stream) {
#define DPA4C_BISPECTRUM_BLOCK(C, L)                            \
  if (channels == C && arguments.edges.lmax == L) {             \
    deepmd_dpa4c::launch_block<C, L>(stage, arguments, stream); \
    DPA4C_CHECK_LAUNCH("dpa4c further-block stage");            \
    return;                                                     \
  }
#include "compiled_shapes.inc"
  TORCH_CHECK(false,
              "dpa4c_graph_compress: uncompiled CUDA further-block shape "
              "(channels=",
              channels, ", lmax=", arguments.edges.lmax,
              "); rebuild with -DDEEPMD_ENABLE_DPA4_ALL_SHAPES=ON for "
              "non-preset custom shapes");
}

/// Widths of the buffers and of the record of a further block.
struct BlockWidths {
  int source;
  int cotangent;
  int transport;
  int node;
  int record;
};

template <int Channels, int Lmax>
BlockWidths block_widths_of(int descriptor_stride) {
  using B = deepmd_dpa4c::BlockProfile<Channels, Lmax>;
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
  using deepmd_dpa4c::SpinLayout;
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

using deepmd_dpa4c::check_split_tensors;
using deepmd_dpa4c::Payload;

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

/// Call ``body`` with a value of the integer type that source indices of
/// ``kind`` take in the kernels: ``long`` for 64-bit indices and
/// ``std::uint32_t`` for 32-bit ones.
template <class Body>
void with_index_type(IndexKind kind, const Body& body) {
  if (kind == IndexKind::Bits64) {
    body(long{});
  } else {
    body(std::uint32_t{});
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
    TORCH_CHECK(widths.basis > 0, op, ": ",
                payload.spin.dim() == 2
                    ? std::string("a spin-conditioned descriptor admits")
                    : std::to_string(channels) + " channels admit",
                " no low-rank radial table");
    deepmd_dpa4c::check_shape(
        op, "basis_table", payload.basis_table,
        {payload.table.size(0),
         6 * (widths.degree_one + widths.basis + radial_modes)});
    deepmd_dpa4c::check_shape(op, "basis_matrix", payload.basis_matrix,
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
    deepmd_dpa4c::check_shape(op, "spin", payload.spin, {node_count, 3});
    deepmd_dpa4c::check_shape(
        op, "spin_pair", payload.spin_pair,
        {static_cast<long>(type_count) * type_count, widths.spin_channels, 2});
    deepmd_dpa4c::check_shape(op, "spin_type", payload.spin_type,
                              {type_count, 4});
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
    DPA4C_CHECK_LAUNCH("dpa4c node types");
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
    if (has_spin) {
      return {torch::zeros_like(edge_vec),
              torch::empty({node_count, 3}, float_options),
              torch::empty(edge_vec.sizes(), float_options), pair_energy};
    }
    return {torch::zeros_like(edge_vec), absent(), absent(), pair_energy};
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
  auto edge_gradient = torch::empty_like(edge_vec_float);
  auto moment_gradient = reuse_state ? state : torch::empty_like(state);
  auto spin_gradient =
      has_spin ? torch::empty({node_count, 3}, float_options) : absent();
  auto edge_spin_gradient =
      has_spin ? torch::empty_like(edge_vec_float) : absent();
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

// Threads of one block of the prologue and of the per-node results of a
// batch, and the logical threads whose nodes one block of the single-frame
// epilogue reduces. The epilogue reduces its totals in double precision,
// which most devices without a data-centre FP64 rate execute at a small
// fraction of the single-precision rate, so its node slices are kept to two
// warps and spread over as many multiprocessors as the node count allows.
constexpr int kEpilogueThreads = 64;
// Blocks of the epilogue reduction. The count follows the node count alone,
// so the summation order, and with it every rounding, is the same on every
// device.
constexpr long kEpilogueBlocks = 512;

using Extent = deepmd::LocalNodeExtent;
using Derivative = FittingRuns::Derivative;

// A program without a source transpose can return a frame virial only.
// This also applies to a direct invocation without a bound session.
Extent::Tally frame_tally(const torch::Tensor& n_local, bool source_rows) {
  const auto request = Extent::tally(n_local.data_ptr());
  return !source_rows && request == Extent::Tally::Atomic
             ? Extent::Tally::Global
             : request;
}

/// Words of one evaluation, allocated cleared: those of the scan of the node
/// types, which the prologue performs, and the arrivals counted by the
/// last-block reduction of the epilogue.
struct EvaluationWords {
  NodeTypeWords node_types;
  unsigned int arrivals;
};

__device__ __forceinline__ double fixed_point_value(unsigned long long word) {
  return static_cast<double>(static_cast<long long>(word)) *
         (1.0 / static_cast<double>(deepmd_dpa4c::kForceFixedScale));
}

// Per-node preparation of one evaluation: the node types with virtual atoms
// (negative types) mapped onto type zero, the ownership mask that selects the
// energy-contributing nodes -- a real atom among the leading ``n_local``
// nodes of its frame -- as the int32 output mask, as the fp64 cotangent that
// seeds the fitting backward and, unless ``charged`` is null, as the boolean
// mask of the nodes that carry the charges of a long-range module, and
// cleared fixed-point force totals. The frame of a node comes from
// ``frame_row_ptr`` when the batch holds several frames and is frame zero
// otherwise; nodes past the last frame are padding, which no frame owns.
__global__ void energy_force_prologue_kernel(
    long node_count,
    long frame_count,
    const long* __restrict__ n_local,
    const long* __restrict__ frame_row_ptr,
    const long* __restrict__ atype,
    long type_count,
    long* __restrict__ node_type,
    double* __restrict__ seed,
    int* __restrict__ mask,
    bool* __restrict__ charged,
    unsigned long long* __restrict__ force,
    unsigned long long* __restrict__ spin_force,
    EvaluationWords* __restrict__ words) {
  const long first = atype[0] < 0 ? 0 : atype[0];
  bool same = true;
  unsigned present[kTypeWords] = {};
  for (long node = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
       node < node_count; node += static_cast<long>(blockDim.x) * gridDim.x) {
    const long raw = atype[node];
    CUDA_KERNEL_ASSERT(raw < type_count);
    const long type = raw < 0 ? 0 : raw;
    node_type[node] = type;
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

// Frame totals the single-frame epilogue reduces: the energy and the nine
// virial components.
constexpr int kEpilogueTotals = 10;

// Long-range energy and explicit derivatives cover owned rows only.
struct ExplicitTerms {
  long count;
  const double* energy;
  const float* force;
  const double* frame_virial;
};

// Overflow of a fixed-point contribution marks the node energy and its frame.
__device__ __forceinline__ double node_energy(
    long node,
    const double* raw_energy,
    const double* seed,
    const unsigned long long* force_fixed,
    ExplicitTerms extra) {
  if (force_fixed && force_fixed[node * kForceWords + kForceRangeWord]) {
    return CUDART_NAN;
  }
  const double value = raw_energy[node] * seed[node];
  return node < extra.count ? value + extra.energy[node] : value;
}

__device__ __forceinline__ void write_force(
    long node,
    int component,
    const unsigned long long* force_fixed,
    const unsigned long long* spin_fixed,
    const float* spin_gradient,
    ExplicitTerms extra,
    double* force,
    double* force_mag) {
  const long entry = node * 3 + component;
  const long word = node * kForceWords + component;
  double value = fixed_point_value(force_fixed[word]);
  if (node < extra.count) {
    value += static_cast<double>(extra.force[entry]);
  }
  force[entry] = value;
  if (force_mag) {
    // The magnetic force negates both on-site and source moment gradients.
    force_mag[entry] = -(static_cast<double>(spin_gradient[entry]) +
                         fixed_point_value(spin_fixed[word]));
  }
}

// Each block reduces its fixed slice in node order. A warp per total reduces
// the same logical thread indices by a fixed butterfly. The last block to
// arrive folds the partials in block order, independent of completion order.
template <int Totals>
__global__ void __launch_bounds__(kEpilogueThreads* Totals)
    energy_force_epilogue_kernel(
        long node_count,
        const long* __restrict__ n_node,
        const unsigned long long* __restrict__ force_fixed,
        const unsigned long long* __restrict__ spin_fixed,
        const float* __restrict__ spin_gradient,
        const double* __restrict__ raw_energy,
        const double* __restrict__ seed,
        const float* __restrict__ node_virial,
        ExplicitTerms extra,
        double* __restrict__ force,
        double* __restrict__ force_mag,
        double* __restrict__ atom_energy,
        double* __restrict__ partial,
        EvaluationWords* __restrict__ words,
        double* __restrict__ energy,
        double* __restrict__ virial) {
  constexpr int kWarps = kEpilogueThreads / 32;
  const long frame_end = n_node[0];
  const int total = threadIdx.x / kEpilogueThreads;
  const int logical = threadIdx.x % kEpilogueThreads;
  const int lane = threadIdx.x % 32;
  const int warp = logical / 32;
  // Total 0 is the energy and total 1 + c the virial component c; the warps
  // of totals 1 to 3 also write force component total - 1.
  const int component = total - 1;
  double sum = 0.0;
  for (long node = blockIdx.x * static_cast<long>(kEpilogueThreads) + logical;
       node < node_count;
       node += static_cast<long>(kEpilogueThreads) * gridDim.x) {
    if (Totals == 1 || total == 0) {
      const double value = node_energy(
          node, raw_energy, seed, Totals > 1 ? force_fixed : nullptr, extra);
      atom_energy[node] = value;
      if (node < frame_end) {
        sum += value;
      }
      continue;
    }
    if (component < 3) {
      write_force(node, component, force_fixed, spin_fixed, spin_gradient,
                  extra, force, force_mag);
    }
    if (node < frame_end) {
      sum += static_cast<double>(node_virial[node * 9 + component]);
    }
  }

  // === Block totals in a fixed order ===
  __shared__ double warp_totals[kWarps][Totals];
  __shared__ bool last_block;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum += __shfl_down_sync(0xffffffffu, sum, offset);
  }
  if (lane == 0) {
    warp_totals[warp][total] = sum;
  }
  __syncthreads();
  if (threadIdx.x < Totals) {
    double value = 0.0;
    for (int w = 0; w < kWarps; ++w) {
      value += warp_totals[w][threadIdx.x];
    }
    partial[blockIdx.x * Totals + threadIdx.x] = value;
  }
  // === The last block to arrive folds the block totals ===
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    last_block = atomicAdd(&words->arrivals, 1u) == gridDim.x - 1;
  }
  __syncthreads();
  if (!last_block) {
    return;
  }
  __threadfence();
  // Warp k of the block folds total k.
  __shared__ double totals[Totals];
  const int fold = threadIdx.x / 32;
  if (fold < Totals) {
    double value = 0.0;
    for (int block = lane; block < static_cast<int>(gridDim.x); block += 32) {
      value += __ldcg(partial + block * Totals + fold);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    if (lane == 0) {
      if (fold && extra.frame_virial) {
        value += extra.frame_virial[fold - 1];
      }
      totals[fold] = value;
      if (fold == 0) {
        energy[0] = value;
      } else {
        virial[fold - 1] = value;
      }
    }
  }
  if constexpr (Totals == 1) {
    return;
  }
  __syncthreads();
  // A fixed-point force word cannot hold a non-finite value. A non-finite
  // descriptor makes the energy non-finite, and a non-finite edge gradient,
  // from which every force follows, the virial of its destination, so a
  // frame whose totals are not finite reports every force of its nodes as
  // not a number. Nodes past the frame belong to none and keep their forces,
  // as in the multi-frame path.
  bool finite = true;
#pragma unroll
  for (int index = 0; index < Totals; ++index) {
    finite = finite && isfinite(totals[index]);
  }
  if (!finite) {
    const long frame_entries =
        3 * (frame_end < node_count ? frame_end : node_count);
    for (long index = threadIdx.x; index < frame_entries; index += blockDim.x) {
      force[index] = CUDART_NAN;
      if (force_mag != nullptr) {
        force_mag[index] = CUDART_NAN;
      }
    }
  }
}

// Per-node results of a batch of several frames; the frame totals follow
// from the segment reductions of the caller.
__global__ void energy_force_nodes_kernel(
    long node_count,
    const unsigned long long* __restrict__ force_fixed,
    const unsigned long long* __restrict__ spin_fixed,
    const float* __restrict__ spin_gradient,
    const double* __restrict__ raw_energy,
    const double* __restrict__ seed,
    ExplicitTerms extra,
    double* __restrict__ force,
    double* __restrict__ force_mag,
    double* __restrict__ atom_energy) {
  for (long node = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
       node < node_count; node += static_cast<long>(blockDim.x) * gridDim.x) {
#pragma unroll
    for (int component = 0; component < 3; ++component) {
      write_force(node, component, force_fixed, spin_fixed, spin_gradient,
                  extra, force, force_mag);
    }
    atom_energy[node] = node_energy(node, raw_energy, seed, force_fixed, extra);
  }
}

int epilogue_blocks(long node_count) {
  return static_cast<int>(std::max<long>(
      1, std::min<long>((node_count + kEpilogueThreads - 1) / kEpilogueThreads,
                        kEpilogueBlocks)));
}

// A fixed-point force word cannot hold a non-finite value, so a frame of a
// batch whose energy or virial is not finite reports every force of its
// nodes, and every magnetic force unless ``force_mag`` is null, as not a
// number (see energy_force_epilogue_kernel). Nodes past the last frame
// belong to none and keep their forces.
void mark_broken_frames(const torch::Tensor& energy,
                        const torch::Tensor& virial,
                        const torch::Tensor& frame_row_ptr,
                        long node_count,
                        torch::Tensor& force,
                        torch::Tensor* force_mag) {
  const auto broken =
      torch::cat({torch::logical_not(torch::isfinite(energy).all(1).logical_and(
                      torch::isfinite(virial).flatten(1).all(1))),
                  torch::zeros({1}, energy.options().dtype(torch::kBool))});
  const auto frame =
      torch::searchsorted(frame_row_ptr,
                          torch::arange(node_count, frame_row_ptr.options()),
                          /*out_int32=*/false, /*right=*/true) -
      1;
  const auto node_broken = broken.index_select(0, frame).unsqueeze(1);
  force.masked_fill_(node_broken, std::numeric_limits<double>::quiet_NaN());
  if (force_mag != nullptr) {
    force_mag->masked_fill_(node_broken,
                            std::numeric_limits<double>::quiet_NaN());
  }
}

// The state of a fused energy-force evaluation that its epilogue reads.
struct EpilogueInputs {
  const torch::Tensor& n_node;
  const torch::Tensor& frame_row_ptr;
  const torch::Tensor& force_fixed;
  const torch::Tensor& raw_energy;
  const torch::Tensor& seed;
  torch::Tensor& node_virial;
  EvaluationWords* evaluation_words;
};

// The magnetic terms of a native-spin model: the fixed-point totals and the
// on-site gradient that forms the magnetic force.
struct SpinTerms {
  const torch::Tensor& fixed;
  const torch::Tensor& gradient;
  torch::Tensor& force_mag;
};

// The inputs of the per-atom virial, which the source CSR attributes to the
// source nodes of the edges.
struct SourceVirialTerms {
  const torch::Tensor& edge_gradient;
  const torch::Tensor& edge_vec;
  const torch::Tensor& row_ptr;
  const torch::Tensor& order;
};

// The node results and the frame totals of a fused energy-force evaluation
// (energy_force_epilogue_kernel for a single frame, energy_force_nodes_kernel
// and segment reductions for several), and the per-atom virial
// ``atom_virial_output``, which is zero without ``source_virial``. ``spin`` is
// null for a model without spin and ``long_range`` for a model without a
// long-range module.
void finish_energy_force(cudaStream_t stream,
                         long node_count,
                         int blocks,
                         const EpilogueInputs& step,
                         const SpinTerms* spin,
                         const SourceVirialTerms* source_virial,
                         const lr::InteractionTerms* long_range,
                         torch::Tensor& energy,
                         torch::Tensor& atom_energy,
                         torch::Tensor& force,
                         torch::Tensor& virial,
                         torch::Tensor& atom_virial_output) {
  const auto* force_words = step.force_fixed.numel()
                                ? reinterpret_cast<const unsigned long long*>(
                                      step.force_fixed.data_ptr<int64_t>())
                                : nullptr;
  const auto* spin_words = spin != nullptr
                               ? reinterpret_cast<const unsigned long long*>(
                                     spin->fixed.data_ptr<int64_t>())
                               : nullptr;
  const float* spin_gradient =
      spin != nullptr ? spin->gradient.data_ptr<float>() : nullptr;
  double* force_mag =
      spin != nullptr ? spin->force_mag.data_ptr<double>() : nullptr;
  ExplicitTerms extra{};
  if (long_range) {
    extra.count = long_range->atom_energy.size(0);
    extra.energy = long_range->atom_energy.data_ptr<double>();
    if (long_range->force.defined()) {
      extra.force = long_range->force.data_ptr<float>();
    }
    if (long_range->frame_virial.defined()) {
      extra.frame_virial = long_range->frame_virial.data_ptr<double>();
    }
  }
  const auto frames = step.n_node.size(0);
  if (frames == 1) {
    energy = torch::empty({1, 1}, atom_energy.options());
    virial = torch::empty({1, 3, 3}, atom_energy.options());
    const auto launch = [&](auto totals) {
      constexpr int count = decltype(totals)::value;
      auto partial = torch::empty({blocks, count}, energy.options());
      energy_force_epilogue_kernel<count>
          <<<blocks, kEpilogueThreads * count, 0, stream>>>(
              node_count, step.n_node.data_ptr<long>(), force_words, spin_words,
              spin_gradient, step.raw_energy.data_ptr<double>(),
              step.seed.data_ptr<double>(), step.node_virial.data_ptr<float>(),
              extra, force.data_ptr<double>(), force_mag,
              atom_energy.data_ptr<double>(), partial.data_ptr<double>(),
              step.evaluation_words, energy.data_ptr<double>(),
              virial.data_ptr<double>());
    };
    if (force_words) {
      launch(std::integral_constant<int, kEpilogueTotals>{});
    } else {
      launch(std::integral_constant<int, 1>{});
    }
    DPA4C_CHECK_LAUNCH("dpa4c energy-force epilogue");
  } else {
    if (!force_words) {
      auto values = atom_energy.view({node_count});
      at::mul_out(values, step.raw_energy, step.seed);
      virial = torch::empty({frames, 3, 3}, atom_energy.options());
      if (long_range) {
        atom_energy.narrow(0, 0, extra.count).add_(long_range->atom_energy);
      }
      energy = frame_energy_virial(atom_energy, {}, step.frame_row_ptr).first;
      return;
    }
    energy_force_nodes_kernel<<<blocks, kEpilogueThreads, 0, stream>>>(
        node_count, force_words, spin_words, spin_gradient,
        step.raw_energy.data_ptr<double>(), step.seed.data_ptr<double>(), extra,
        force.data_ptr<double>(), force_mag, atom_energy.data_ptr<double>());
    DPA4C_CHECK_LAUNCH("dpa4c energy-force nodes");
    auto totals =
        frame_energy_virial(atom_energy, step.node_virial, step.frame_row_ptr);
    energy = std::move(totals.first);
    virial = totals.second.view({-1, 3, 3});
    if (extra.frame_virial) {
      virial.view({-1, 9}).add_(long_range->frame_virial);
    }
    mark_broken_frames(energy, virial, step.frame_row_ptr, node_count, force,
                       spin != nullptr ? &spin->force_mag : nullptr);
  }
  if (source_virial != nullptr) {
    canonical_source_virial(source_virial->edge_gradient,
                            source_virial->edge_vec, source_virial->row_ptr,
                            source_virial->order, atom_virial_output);
    if (long_range && long_range->atom_virial.defined()) {
      auto virial_slice = atom_virial_output.narrow(0, 0, extra.count);
      virial_slice.add_(long_range->atom_virial.reshape(virial_slice.sizes()));
    }
  }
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

/// The further message-passing blocks of a call: their records, one row per
/// further block and none for a descriptor of one block, and the cutoff in Å
/// of every further block.
struct FurtherBlocks {
  torch::Tensor records;
  std::vector<double> cutoffs;
  BlockWidths widths;

  long count() const { return records.defined() ? records.size(0) : 0; }
};

__global__ void check_block_cutoff(const float* record, float cutoff) {
  CUDA_KERNEL_ASSERT(record[deepmd_dpa4c::kCutoff] == cutoff);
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
  further.cutoffs = block_rcut.value_or(std::vector<double>(count, rcut));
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
    DPA4C_CHECK_LAUNCH("dpa4c block cutoff validation");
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

// === Edges of a further block ===
//
// A further block reads the edges of the graph inside its own cutoff, which
// may lie below that of the graph: every message of an edge beyond it carries
// the envelope of the block, which vanishes there with its slope. A block of
// a smaller cutoff therefore scans a graph of its own, which holds the edges
// of every row inside the cutoff in the order of the row, so that its scans
// visit no edge whose messages vanish.

constexpr int kSelectThreads = 256;
constexpr int kSelectWarps = kSelectThreads / deepmd_dpa4c::kWarpSize;

/// A graph of compact rows: the row pointers, (rows + 1), the source of every
/// edge and its vector, (storage) and (storage, 3), whose storage may exceed
/// the edges of the rows.
struct EdgeGraph {
  IndexKind index_kind;
  torch::Tensor row_ptr;
  torch::Tensor source;
  torch::Tensor edge_vec;
};

/// Whether an edge lies inside the cutoff whose square, widened by a relative
/// 1e-5, is ``bound``. The regularized length of edge_geometry is at least
/// the length of the vector, so every edge that the envelope of the cutoff
/// reads inside it is kept, and the edges kept beyond it carry an envelope of
/// zero.
__device__ __forceinline__ bool inside_cutoff(const float* edge_vec,
                                              long position,
                                              float bound) {
  const float x = edge_vec[position * 3 + 0];
  const float y = edge_vec[position * 3 + 1];
  const float z = edge_vec[position * 3 + 2];
  return x * x + y * y + z * z < bound;
}

/// The number of edges of every row inside the cutoff, into
/// ``counts[row + 1]``. One warp counts one row.
__global__ void __launch_bounds__(kSelectThreads)
    count_block_edges_kernel(const long* row_ptr,
                             const float* edge_vec,
                             long rows,
                             float bound,
                             long* counts) {
  const long row =
      static_cast<long>(blockIdx.x) * kSelectWarps + threadIdx.x / 32;
  if (row >= rows) {
    return;
  }
  const int lane = threadIdx.x % 32;
  int count = 0;
  for (long position = row_ptr[row] + lane; position < row_ptr[row + 1];
       position += 32) {
    count += inside_cutoff(edge_vec, position, bound) ? 1 : 0;
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    count += __shfl_xor_sync(0xffffffffu, count, offset);
  }
  if (lane == 0) {
    counts[row + 1] = count;
  }
}

/// The edges of every row inside the cutoff, in the order of the row, from
/// ``block_row_ptr[row]`` on. One warp moves one row, 32 edges at a time, each
/// kept edge to its rank among the kept edges before it.
template <typename index_t>
__global__ void __launch_bounds__(kSelectThreads)
    gather_block_edges_kernel(const long* row_ptr,
                              const index_t* source,
                              const float* edge_vec,
                              long rows,
                              float bound,
                              const long* block_row_ptr,
                              index_t* block_source,
                              float* block_vec) {
  const long row =
      static_cast<long>(blockIdx.x) * kSelectWarps + threadIdx.x / 32;
  if (row >= rows) {
    return;
  }
  const int lane = threadIdx.x % 32;
  const unsigned before = (1u << lane) - 1u;
  const long end = row_ptr[row + 1];
  long target = block_row_ptr[row];
  for (long first = row_ptr[row]; first < end; first += 32) {
    const long position = first + lane;
    const bool keep =
        position < end && inside_cutoff(edge_vec, position, bound);
    const unsigned kept = __ballot_sync(0xffffffffu, keep);
    if (keep) {
      const long slot = target + __popc(kept & before);
      block_source[slot] = source[position];
      block_vec[slot * 3 + 0] = edge_vec[position * 3 + 0];
      block_vec[slot * 3 + 1] = edge_vec[position * 3 + 1];
      block_vec[slot * 3 + 2] = edge_vec[position * 3 + 2];
    }
    target += __popc(kept);
  }
}

/// The edges of ``graph`` inside ``cutoff`` in Å, in the storage of ``graph``.
EdgeGraph select_block_edges(const EdgeGraph& graph,
                             double cutoff,
                             cudaStream_t stream) {
  const long rows = graph.row_ptr.numel() - 1;
  const float bound = static_cast<float>(cutoff * cutoff * (1.0 + 1e-5));
  auto counts = torch::zeros({rows + 1}, graph.row_ptr.options());
  EdgeGraph selected{graph.index_kind, torch::Tensor(),
                     torch::empty_like(graph.source),
                     torch::empty_like(graph.edge_vec)};
  if (rows == 0) {
    selected.row_ptr = counts;
    return selected;
  }
  const int blocks = static_cast<int>((rows + kSelectWarps - 1) / kSelectWarps);
  count_block_edges_kernel<<<blocks, kSelectThreads, 0, stream>>>(
      graph.row_ptr.data_ptr<long>(), graph.edge_vec.data_ptr<float>(), rows,
      bound, counts.data_ptr<long>());
  DPA4C_CHECK_LAUNCH("dpa4c count of the edges of a further block");
  selected.row_ptr = counts.cumsum(0);
  with_index_type(graph.index_kind, [&](auto index) {
    using index_t = decltype(index);
    gather_block_edges_kernel<index_t><<<blocks, kSelectThreads, 0, stream>>>(
        graph.row_ptr.data_ptr<long>(),
        static_cast<const index_t*>(graph.source.data_ptr()),
        graph.edge_vec.data_ptr<float>(), rows, bound,
        selected.row_ptr.data_ptr<long>(),
        static_cast<index_t*>(selected.source.data_ptr()),
        selected.edge_vec.data_ptr<float>());
  });
  DPA4C_CHECK_LAUNCH("dpa4c gather of the edges of a further block");
  return selected;
}

// === Rows that read halo rows ===
//
// On a node set whose halo rows arrive from other processes, an edge scan
// first visits the rows whose entries are all owned rows, which read nothing
// of the halo, while the halo rows are exchanged, and the other rows once the
// exchange completes. A canonical graph holds both directions of every bond,
// so the same rows serve the forward, which reads the source features of the
// entries, and the backward, which reads their destination cotangents.

/// The rows of a run of ``count`` rows of a graph, ascending: those whose
/// entries are all owned (inner), then the others (border), each list in a
/// row of ``rows`` (2, count), and their numbers in ``counts`` (2), both on
/// the device.
struct DynamicRows {
  torch::Tensor rows;
  torch::Tensor counts;
};

/// Whether every row of the run reads only owned rows, into ``inner``: one
/// warp checks the entries of one row.
template <typename index_t>
__global__ void __launch_bounds__(kSelectThreads)
    inner_rows_kernel(const long* row_ptr,
                      const index_t* source,
                      long rows,
                      long owned,
                      int* inner) {
  const long row =
      static_cast<long>(blockIdx.x) * kSelectWarps + threadIdx.x / 32;
  if (row >= rows) {
    return;
  }
  const int lane = threadIdx.x % 32;
  bool reads_halo = false;
  for (long position = row_ptr[row] + lane; position < row_ptr[row + 1];
       position += 32) {
    reads_halo |= static_cast<long>(source[position]) >= owned;
  }
  const bool any = __any_sync(0xffffffffu, reads_halo);
  if (lane == 0) {
    inner[row] = any ? 0 : 1;
  }
}

/// Every row of the run into its list, at the rank the inclusive counts
/// ``inner_rank`` give it, and the numbers of both lists.
__global__ void split_rows_kernel(const int* inner,
                                  const int* inner_rank,
                                  long rows,
                                  int* lists,
                                  int* counts) {
  const long row = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= rows) {
    return;
  }
  const int before = inner_rank[row] - inner[row];
  if (inner[row] != 0) {
    lists[before] = static_cast<int>(row);
  } else {
    lists[rows + row - before] = static_cast<int>(row);
  }
  if (row == rows - 1) {
    counts[0] = inner_rank[row];
    counts[1] = static_cast<int>(rows) - inner_rank[row];
  }
}

/// Split the first run at the current cutoff on an unprepared graph.
DynamicRows split_rows(const EdgeGraph& graph,
                       long count,
                       long owned,
                       cudaStream_t stream) {
  const auto i32 = graph.row_ptr.options().dtype(torch::kInt32);
  auto inner = torch::empty({count}, i32);
  DynamicRows split{torch::empty({2, count}, i32), torch::empty({2}, i32)};
  const int blocks =
      static_cast<int>((count + kSelectWarps - 1) / kSelectWarps);
  const long* row_ptr = graph.row_ptr.data_ptr<long>();
  with_index_type(graph.index_kind, [&](auto index) {
    using index_t = decltype(index);
    inner_rows_kernel<index_t><<<blocks, kSelectThreads, 0, stream>>>(
        row_ptr, static_cast<const index_t*>(graph.source.data_ptr()), count,
        owned, inner.data_ptr<int>());
  });
  DPA4C_CHECK_LAUNCH("dpa4c inner rows of a further block");
  const auto rank = inner.cumsum(0, torch::kInt32);
  split_rows_kernel<<<static_cast<int>((count + 255) / 256), 256, 0, stream>>>(
      inner.data_ptr<int>(), rank.data_ptr<int>(), count,
      split.rows.data_ptr<int>(), split.counts.data_ptr<int>());
  DPA4C_CHECK_LAUNCH("dpa4c row split of a further block");
  return split;
}

/// A tiled scan overlaps only its first run with communication. In each
/// sorted list the rows of that run form a prefix. Its two lengths follow
/// from one lower bound on the inner rows without a device-to-host read.
__global__ void first_run_counts(const int* rows,
                                 int inner,
                                 int run,
                                 int* counts) {
  int first = 0;
  int last = min(inner, run);
  while (first < last) {
    const int mid = first + (last - first) / 2;
    if (rows[mid] < run) {
      first = mid + 1;
    } else {
      last = mid;
    }
  }
  counts[0] = first;
  counts[1] = run - first;
}

// Local fitting consumes a descriptor tile and can overwrite it in place.
struct EnergyFitting {
  const FittingRuns& runs;
  cudaStream_t stream;
  const Dimensions& widths;
  const long* types;
  const double* seed;
  double* energy;

  void operator()(long begin,
                  long count,
                  const float* rows,
                  float* gradient) const {
    runs.output_and_cotangent(stream, begin, count, rows,
                              seed ? gradient : nullptr, widths.output_width,
                              types + begin, seed ? seed + begin : nullptr,
                              energy + begin, widths.output_stride);
  }
};

// Local fitting consumes each run immediately. A charge head waits for all
// owned descriptors before solving the field.
struct BlockHead {
  const EnergyFitting& run;
  std::function<void()> all;
  bool gradients;
};

/// Persistent inputs and run buffers of a multi-block evaluation.
struct BlockPass {
  const FurtherBlocks& further;
  double rcut;
  // The graph of the first block, its row pointers over the whole node set.
  const EdgeGraph& graph;
  const HaloPlan& halo;
  int channels;
  bool has_spin;
  const Dimensions& widths;
  long node_count;
  long run;
  const BlockHead& head;
  // The descriptor buffer of the operator, a run buffer or, under a deferred
  // head, a node buffer, and the run buffer of the moment gradient.
  const torch::Tensor& descriptor;
  const torch::Tensor& state;
  // Node buffer of the operator.
  const torch::Tensor& spin_gradient;
  unsigned long long* force;
  cudaStream_t stream;
};

/// Both block layouts scan the same receiver lists. A certified candidate
/// mask covers every cutoff in the stack and every step of the plan. Other
/// callers derive the lists from the instantaneous edges of each cutoff.
class BlockScans {
 public:
  explicit BlockScans(const BlockPass& pass) : halo_(pass.halo) {
    const long blocks = pass.further.records.size(0);
    graphs_.reserve(blocks);
    for (long b = 0; b < blocks; ++b) {
      const double previous = b == 0 ? pass.rcut : pass.further.cutoffs[b - 1];
      const EdgeGraph& before = b == 0 ? pass.graph : graphs_.back();
      graphs_.push_back(
          pass.further.cutoffs[b] < previous
              ? select_block_edges(before, pass.further.cutoffs[b], pass.stream)
              : before);
    }
    if (!halo_.owned || !halo_.crosses_processes()) {
      return;
    }
    const long count = std::min(pass.run, halo_.owned);
    split_ = halo_.row_split();
    if (split_.known) {
      if (split_.rows && count < halo_.owned) {
        counts_ = torch::empty(
            {2}, pass.graph.row_ptr.options().dtype(torch::kInt32));
        first_run_counts<<<1, 1, 0, pass.stream>>>(split_.rows, split_.inner,
                                                   static_cast<int>(count),
                                                   counts_.data_ptr<int>());
        DPA4C_CHECK_LAUNCH("dpa4c first run counts");
        split_.counts = counts_.data_ptr<int>();
      }
      return;
    }
    dynamic_.reserve(blocks);
    for (long b = 0; b < blocks; ++b) {
      dynamic_.push_back(
          b > 0 && graphs_[b].row_ptr.is_same(graphs_[b - 1].row_ptr)
              ? dynamic_.back()
              : split_rows(graphs_[b], count, halo_.owned, pass.stream));
    }
  }

  Arguments edges(long b, Arguments args) const {
    const EdgeGraph& graph = graphs_[b];
    args.destination_row_ptr = graph.row_ptr.data_ptr<long>() + args.node_begin;
    args.edge_index = graph.source.data_ptr();
    args.edge_vec = graph.edge_vec.data_ptr<float>();
    return args;
  }

  // A ghost-only rank may forward rows even though it has no runs.
  void exchange_without_runs(const torch::Tensor& exchanged) const {
    if (!halo_.owned) {
      halo_.exchange(exchanged);
    }
  }

  template <class Launch>
  void run(BlockStage stage,
           const BlockArguments& block,
           long b,
           long begin,
           const torch::Tensor& exchanged,
           const Launch& launch) const {
    if (begin != 0) {
      launch(stage, block);
      return;
    }
    if (!split_.rows && dynamic_.empty()) {
      halo_.exchange(exchanged);
      launch(stage, block);
      return;
    }
    BlockArguments part = block;
    part.scan_rows =
        split_.rows ? split_.rows : dynamic_[b].rows.data_ptr<int>();
    part.scan_row_count =
        split_.counts ? split_.counts : dynamic_[b].counts.data_ptr<int>();
    halo_.exchange({{{exchanged.data_ptr<float>(), exchanged.size(1)}}},
                   [&] { launch(stage, part); });
    if (split_.known && !split_.border) {
      return;
    }
    part.scan_rows += split_.rows ? split_.inner : dynamic_[b].rows.size(1);
    ++part.scan_row_count;
    launch(stage, part);
  }

 private:
  const HaloPlan& halo_;
  std::vector<EdgeGraph> graphs_;
  deepmd::RowSplit split_;
  torch::Tensor counts_;
  std::vector<DynamicRows> dynamic_;
};

/// The descriptor of several blocks (block_launch.h) with what it feeds and
/// its force, over the owned rows of the node set in runs of ``pass.run``
/// rows.
///
/// The forward evaluates the first block of every run, keeping its moments
/// for the whole node set, and the node maps of the second block. Block after
/// block, it then refreshes the source features of the halo rows and
/// evaluates the edge scan and the readout of every run, followed by the node
/// maps of the next block or, for the last block, by the head (BlockHead),
/// which replaces the descriptor by its cotangent, the readout VJP and the
/// destination cotangents of the block: in the same run, or, under a deferred
/// head, in a second pass over the runs once the head has formed the
/// cotangent of every owned row. The launch of each run addresses the rows of
/// the descriptor buffer that the run fills.
/// The backward visits the blocks in reverse: it refreshes the destination
/// cotangents of the halo rows, scans the source rows of every run, and pulls
/// the source cotangent back through the node maps and the readout of the
/// block before, into the destination cotangents of that block or, for the
/// first block, into the moment gradient from which its edge backward
/// assembles the force. The edge scans of a further block whose cutoff lies
/// below that of the block before read the edges inside it alone, selected
/// once from the edges of the block before.
///
/// ``first_arguments(begin, count)`` returns the launch of the first block
/// over a run, and ``attach_force(arguments, begin, count)`` adds the force
/// assembly to it. Returns the virial of the edges of the further blocks,
/// attributed to the node that emits each, (node_count, 9).
template <class FirstArguments, class AttachForce>
torch::Tensor evaluate_further_blocks(const BlockPass& pass,
                                      const FirstArguments& first_arguments,
                                      const AttachForce& attach_force) {
  const BlockWidths& sizes = pass.further.widths;
  const torch::Tensor& records = pass.further.records;
  const long block_count = records.size(0);
  const long node_count = pass.node_count;
  const long owned = pass.halo.owned;
  const long run = pass.run;
  const long state_stride = pass.widths.state_stride;
  const int channels = pass.channels;
  const cudaStream_t stream = pass.stream;
  const auto f32 = pass.descriptor.options();
  float* const state = pass.state.data_ptr<float>();
  const bool deferred = static_cast<bool>(pass.head.all);
  const bool gradients = pass.head.gradients;

  const BlockScans scans(pass);
  const auto launch = [&](BlockStage stage, const BlockArguments& block) {
    dispatch_block(channels, stage, block, stream);
  };

  // === Node buffers ===
  // The moments of the first block and of every block before the last, and
  // the transport of every such block, which the backward reads again; under
  // a deferred head those of the last block as well, which its readout VJP
  // and its destination cotangents read after the head.
  const long kept = block_count - 1 + (deferred && gradients);
  auto first_state = torch::empty({node_count, state_stride}, f32);
  auto states = torch::empty({kept, node_count, state_stride}, f32);
  auto transports = torch::empty({kept, node_count, sizes.transport}, f32);
  auto sources = torch::empty({block_count, node_count, sizes.source}, f32);
  auto centers = torch::empty({block_count, node_count, kBlockHeads}, f32);
  auto divisors = torch::empty({node_count, 2}, f32);
  // Adjacent attention blocks alternate read and write buffers. A single
  // attention block consumes its cotangents without a preceding writer.
  torch::Tensor cotangents, center_gradient, carried, onsite;
  if (gradients) {
    cotangents = torch::empty(
        {std::min<long>(block_count, 2), node_count, sizes.cotangent}, f32);
    center_gradient = torch::empty({node_count, kBlockHeads}, f32);
    carried = torch::empty({node_count, state_stride}, f32);
    if (pass.has_spin) {
      onsite = torch::empty({run, 3}, f32);
    }
  }
  auto transport = kept < block_count
                       ? torch::empty({run, sizes.transport}, f32)
                       : torch::Tensor();

  const auto rows = [](const torch::Tensor& buffer, long begin) {
    return buffer.data_ptr<float>() + begin * buffer.size(-1);
  };
  // The launch of further block ``b`` over the run of ``edges``.
  const auto block_arguments = [&](const Arguments& edges, long b) {
    BlockArguments block;
    block.edges = edges;
    block.record = records[b].data_ptr<float>();
    block.descriptor_width = pass.widths.output_width;
    block.descriptor_stride = pass.widths.output_stride;
    block.descriptor_divisor_offset = pass.widths.divisor_offset;
    block.moment_width = pass.widths.moment_width;
    block.state_stride = static_cast<int>(state_stride);
    block.first_state = first_state.data_ptr<float>();
    block.previous_state = b == 0 ? first_state.data_ptr<float>()
                                  : states[b - 1].data_ptr<float>();
    block.sources = sources[b].data_ptr<float>();
    block.centers = centers[b].data_ptr<float>();
    block.divisors = divisors.data_ptr<float>();
    if (gradients) {
      block.cotangents = cotangents[b % 2].data_ptr<float>();
      block.carried = carried.data_ptr<float>();
      block.center_gradient = rows(center_gradient, edges.node_begin);
    }
    return block;
  };
  // Every readout VJP of a run adds the on-site magnetic gradient of its
  // invariants.
  const auto node_backward = [&](Arguments node, long begin, long count) {
    if (pass.has_spin) {
      node.spin_gradient = onsite.data_ptr<float>();
    }
    dispatch_first_stage(channels, FirstStage::NodeBackward, node, stream);
    if (pass.has_spin) {
      pass.spin_gradient.narrow(0, begin, count)
          .add_(onsite.narrow(0, 0, count));
    }
  };

  // The launch of further block ``b`` over the run of ``count`` rows from
  // ``begin``, which writes the moments and the transport of the block to
  // the node rows of the run, or, for the last block of a head that completes
  // each run in turn, to run buffers.
  const auto further_run = [&](long b, long begin, long count) {
    Arguments edges = scans.edges(b, first_arguments(begin, count));
    BlockArguments block = block_arguments(edges, b);
    block.state_out = b < kept ? rows(states[b], begin) : state;
    block.transport =
        b < kept ? rows(transports[b], begin) : transport.data_ptr<float>();
    return std::make_pair(edges, block);
  };
  // The readout VJP of the last block over a run, from the cotangent that the
  // head left in the descriptor rows of the run, and the destination
  // cotangents of the block, which its backward reads.
  const auto finish_last_run = [&](Arguments edges, BlockArguments block,
                                   long begin, long count) {
    edges.descriptor_gradient = edges.descriptor;
    edges.state = block.state_out;
    edges.moment_gradient = state;
    node_backward(edges, begin, count);
    block.moment_gradient = state;
    block.accumulate_carried = false;
    dispatch_block(channels, BlockStage::Cotangents, block, stream);
  };

  // === Forward: the first block and the node maps of the second ===
  for (long begin = 0; begin < owned; begin += run) {
    const long count = std::min(run, owned - begin);
    Arguments first = first_arguments(begin, count);
    first.state_out = rows(first_state, begin);
    dispatch(channels, false, first, stream);
    BlockArguments maps = block_arguments(first, 0);
    maps.descriptor = first.descriptor;
    dispatch_block(channels, BlockStage::Maps, maps, stream);
  }

  // === Forward: the further blocks ===
  for (long b = 0; b < block_count; ++b) {
    const bool last = b + 1 == block_count;
    scans.exchange_without_runs(sources[b]);
    for (long begin = 0; begin < owned; begin += run) {
      const long count = std::min(run, owned - begin);
      auto [edges, block] = further_run(b, begin, count);
      scans.run(BlockStage::Forward, block, b, begin, sources[b], launch);
      edges.state_out = block.state_out;
      edges.divisors = rows(divisors, begin);
      dispatch_first_stage(channels, FirstStage::Readout, edges, stream);
      if (!last) {
        BlockArguments maps = block_arguments(edges, b + 1);
        maps.descriptor = edges.descriptor;
        dispatch_block(channels, BlockStage::Maps, maps, stream);
        continue;
      }
      if (deferred) {
        continue;
      }
      // The cotangent replaces the descriptor, which the run no longer needs.
      pass.head.run(begin, count, edges.descriptor, edges.descriptor);
      if (gradients) {
        finish_last_run(edges, block, begin, count);
      }
    }
    if (last && deferred) {
      pass.head.all();
      if (!gradients) {
        return {};
      }
      for (long begin = 0; begin < owned; begin += run) {
        const long count = std::min(run, owned - begin);
        auto [edges, block] = further_run(b, begin, count);
        edges.state_out = block.state_out;
        edges.divisors = rows(divisors, begin);
        finish_last_run(edges, block, begin, count);
      }
    }
  }

  if (!gradients) {
    return {};
  }
  // === Backward: the further blocks in reverse, then the first block ===
  auto block_virial = torch::zeros({node_count, 9}, f32);
  auto source_gradient = torch::empty({run, sizes.source}, f32);
  auto keys_gradient = torch::empty({run, state_stride}, f32);
  auto map_cotangent = torch::empty({run, sizes.node}, f32);
  for (long b = block_count - 1; b >= 0; --b) {
    const torch::Tensor input = b == 0 ? first_state : states[b - 1];
    scans.exchange_without_runs(cotangents[b % 2]);
    for (long begin = 0; begin < owned; begin += run) {
      const long count = std::min(run, owned - begin);
      Arguments edges = scans.edges(b, first_arguments(begin, count));
      edges.force = pass.force;
      BlockArguments block = block_arguments(edges, b);
      block.source_gradient = source_gradient.data_ptr<float>();
      block.source_virial = rows(block_virial, begin);
      scans.run(BlockStage::Backward, block, b, begin, cotangents[b % 2],
                launch);

      // The invariants of the block before, which the node maps of the
      // block read, then their cotangent.
      edges.state_out = rows(input, begin);
      edges.divisors = rows(divisors, begin);
      dispatch_first_stage(channels, FirstStage::Readout, edges, stream);
      block.descriptor = edges.descriptor;
      block.descriptor_gradient = edges.descriptor;
      block.keys_gradient = keys_gradient.data_ptr<float>();
      block.map_cotangent = map_cotangent.data_ptr<float>();
      dispatch_block(channels, BlockStage::MapBackward, block, stream);
      edges.descriptor_gradient = block.descriptor_gradient;
      edges.state = rows(input, begin);
      edges.moment_gradient = state;
      node_backward(edges, begin, count);
      auto gradient = pass.state.narrow(0, 0, count);
      gradient.add_(keys_gradient.narrow(0, 0, count));
      if (b > 0) {
        BlockArguments before = block_arguments(edges, b - 1);
        before.moment_gradient = state;
        before.transport = rows(transports[b - 1], begin);
        before.accumulate_carried = true;
        dispatch_block(channels, BlockStage::Cotangents, before, stream);
        continue;
      }
      gradient.add_(carried.narrow(0, begin, count));
      Arguments first = first_arguments(begin, count);
      first.moment_gradient = state;
      attach_force(first, begin, count);
      dispatch_first_stage(channels, FirstStage::EdgeBackward, first, stream);
    }
  }

  return block_virial;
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
// A force contribution of 2^30 eV/Å or more lies outside the range of the
// fixed-point force totals, and marks its frame like a non-finite total (see
// kForceFixedLimit for the scope of the check).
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
  // A pointer-output caller that omits the atomic tally never reads this
  // result. Preserve its declared dimensions without a dense zero buffer.
  const auto tally = frame_tally(n_local, source_rows);
  const bool gradients = Extent::forces(tally);
  const bool atom_virial = tally == Extent::Tally::Atomic;
  auto atom_virial_output =
      atom_virial ? torch::empty({node_count, 3, 3}, f32)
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
  if (node_count) {
    energy_force_prologue_kernel<<<blocks_of_epilogue, kEpilogueThreads, 0,
                                   stream>>>(
        node_count, frame_count, n_local.data_ptr<long>(),
        frame_count > 1 ? frame_row_ptr.data_ptr<long>() : nullptr,
        atype.data_ptr<long>(), type_count, node_type.data_ptr<long>(),
        seed.data_ptr<double>(), mask.data_ptr<int>(),
        charge ? charged.data_ptr<bool>() : nullptr,
        reinterpret_cast<unsigned long long*>(force_fixed.data_ptr<int64_t>()),
        has_spin ? reinterpret_cast<unsigned long long*>(
                       spin_fixed.data_ptr<int64_t>())
                 : nullptr,
        evaluation_words);
    DPA4C_CHECK_LAUNCH("dpa4c energy-force prologue");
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

  // Runs share the whole-system schedule so tiling preserves summation order.
  const auto first_arguments = [&](long begin, long count) {
    TORCH_CHECK(begin >= 0 && count >= 0 && begin <= owned - count, op,
                ": invalid node window (", begin, ", ", count, ") for ", owned,
                " owned nodes");
    Arguments arguments = base;
    arguments.node_begin = begin;
    arguments.node_count = count;
    arguments.destination_row_ptr += begin;
    arguments.descriptor =
        descriptor.data_ptr<float>() + (charge ? begin * stride : 0);
    arguments.state_out = state.data_ptr<float>();
    return arguments;
  };
  // The force assembly of the edge backward of the first block over a run,
  // and the analytical pair term: the fitting forward has assigned the energy
  // rows of the run, and the seed is the cotangent the fitting backward
  // consumed.
  const auto attach_force = [&](Arguments& arguments, long begin, long count) {
    arguments.force =
        reinterpret_cast<unsigned long long*>(force_fixed.data_ptr<int64_t>());
    arguments.node_virial = node_virial.data_ptr<float>() + begin * 9;
    arguments.edge_gradient =
        atom_virial ? edge_gradient.data_ptr<float>() : nullptr;
    if (has_spin) {
      // Node-indexed like the energy, so the run addresses its own slice.
      arguments.spin_gradient = spin_gradient.data_ptr<float>() + begin * 3;
      arguments.spin_force =
          reinterpret_cast<unsigned long long*>(spin_fixed.data_ptr<int64_t>());
    }
    // Only the final run reaches the reserved edge slots; its row pointer ends
    // at the last physical edge, which is exactly where the padding begins.
    arguments.clear_padding = begin + count == owned;
    if (has_pair) {
      arguments.pair_table = pair_table.data_ptr<float>();
      arguments.pair_seed = seed.data_ptr<double>() + begin;
      arguments.pair_energy = raw_energy.data_ptr<double>() + begin;
    }
  };

  const EnergyFitting energy_fitting{
      runs,
      stream,
      widths,
      node_type.data_ptr<long>(),
      gradients ? seed.data_ptr<double>() : nullptr,
      raw_energy.data_ptr<double>()};
  lr::InteractionTerms terms;
  BlockHead head{energy_fitting, {}, gradients};
  if (charge) {
    head.all = [&] {
      const lr::FrameInputs frame{
          owned,  node_type,     charged, charge->coord,        charge->box,
          n_node, frame_row_ptr, n_local, charge->communicator, stream,
          tally};
      const lr::DescriptorLayout layout{widths.output_width, stride, run};
      const auto apply = [&](const lr::FeatureReadout& response) {
        evaluate_frame(response, owned, run, gradients, energy_fitting,
                       descriptor.data_ptr<float>(), stride);
      };
      charge->head.evaluate(frame, layout, charge->interaction, terms,
                            std::move(charge->routes), apply);
    };
  }
  torch::Tensor block_virial;
  if (block_count > 0) {
    const EdgeGraph graph{base.index_kind, destination_row_ptr, source,
                          edge_vec_float};
    const BlockPass pass{
        further,
        payload.rcut,
        graph,
        halo,
        channels,
        has_spin,
        widths,
        node_count,
        run,
        head,
        descriptor,
        state,
        spin_gradient,
        reinterpret_cast<unsigned long long*>(force_fixed.data_ptr<int64_t>()),
        stream};
    block_virial = evaluate_further_blocks(pass, first_arguments, attach_force);
  } else if (charge && !owned) {
    // Empty domains participate in the same field solve as their peers.
    head.all();
  } else {
    const long batch = charge ? owned : run;
    for (long begin = 0; begin < owned; begin += batch) {
      const long count = std::min(batch, owned - begin);
      Arguments arguments = first_arguments(begin, count);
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
        attach_force(arguments, begin, count);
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
  const EpilogueInputs step{n_node, frame_row_ptr, force_fixed,     raw_energy,
                            seed,   node_virial,   evaluation_words};
  const SpinTerms spin_terms{spin_fixed, spin_gradient, force_mag};
  const SourceVirialTerms source_terms{edge_gradient, edge_vec_float,
                                       source_row_ptr, source_order};
  finish_energy_force(stream, node_count, blocks_of_epilogue, step,
                      has_spin ? &spin_terms : nullptr,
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
