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
#include <c10/cuda/CUDACachingAllocator.h>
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
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "block_launch.h"
#include "canonical_binding.h"
#include "comm/border_exchange.h"
#include "comm/communicator.h"
#include "comm/halo_plan.h"
#include "device/cuda_device_profile.h"
#include "fitting/fitting_runs.h"
#include "fold_readout.h"
#include "fused_node/launch.h"
#include "graph/canonical_index.h"
#include "graph/canonical_pair.h"
#include "graph/edge_force_virial.h"
#include "graph/node_type_summary.h"
#include "graph_compress.cuh"
#include "graph_compress_launch.h"
#include "half_scan.cuh"
#include "local_node_extent.h"
#include "long_range/charge_readout.h"
#include "long_range/domain_exchange.h"
#include "long_range/readout_tiles.h"

#ifndef DEEPMD_ENABLE_DPA4_ALL_SHAPES
#define DEEPMD_ENABLE_DPA4_ALL_SHAPES 0
#endif

struct deepmd::DirectEdges::Parameters {
  std::optional<torch::Tensor> radial, readout, packed, transpose;
};

namespace {

using Parameters = deepmd::DirectEdges::Parameters;

// The model serializes preparation. A later graph can be captured on a
// different stream, so finish building the immutable table before publishing.
template <class Prepare>
const torch::Tensor& direct_constant(std::optional<torch::Tensor>& slot,
                                     Prepare prepare) {
  const auto stream = at::cuda::getCurrentCUDAStream();
  if (!slot) {
    cudaStreamCaptureStatus status;
    C10_CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
    TORCH_CHECK(status == cudaStreamCaptureStatusNone,
                "dpa4c: prepare immutable constants outside graph capture");
    torch::NoGradGuard guard;
    auto table = prepare();
    stream.synchronize();
    slot = std::move(table);
  } else if (slot->defined()) {
    c10::cuda::CUDACachingAllocator::recordStream(slot->storage().data_ptr(),
                                                  stream);
  }
  return *slot;
}

namespace lr = deepmd::long_range;
using deepmd::FittingNetwork;
using deepmd::FittingRuns;
using deepmd::take_transposed_weights;
using deepmd::long_range::ReadoutTiles;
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

using deepmd_dpa4c::FrameCheck;
using deepmd_dpa4c::HalfScan;
using deepmd_dpa4c::hermite_suffix;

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
          deepmd_dpa4c::coupling_record_count(Lmax),
          P::Cs,
          P::Basis,
          SpinMode};
}

template <int Channels, int SpinMode>
Dimensions dimensions_for(int lmax) {
  switch (lmax) {
    case 2:
      return dimensions_of<Channels, 2, SpinMode>();
    case 3:
      return dimensions_of<Channels, 3, SpinMode>();
    case 4:
      return dimensions_of<Channels, 4, SpinMode>();
    default:
      TORCH_CHECK(false, "dpa4c_graph_compress: unsupported lmax ", lmax);
  }
}

/// Whether the edge scans prefetch the bond vectors of a canonical graph whose
/// edge storage holds `bytes` of them: when they exceed the L2 cache of the
/// current device, as those of a graph that fills the storage then stream from
/// DRAM.
bool prefetches_bonds(long bytes) {
  return bytes > deepmd::current_device_caps().l2_bytes;
}

Dimensions profile_dimensions(int channels,
                              int lmax,
                              bool has_spin,
                              long output_width = 0,
                              long spin_type_rows = 0,
                              long type_count = 0) {
#define DPA4C_DIMENSIONS(width)                                        \
  if (channels == width) {                                             \
    if (!has_spin) return dimensions_for<width, 0>(lmax);              \
    const Dimensions inline_orbit = dimensions_for<width, 1>(lmax);    \
    if (output_width == inline_orbit.output_width) {                   \
      TORCH_CHECK(type_count == 0 || spin_type_rows == type_count,     \
                  "dpa4c_graph_compress: orbit spin_type must have "   \
                  "shape (type_count, 4)");                            \
      return inline_orbit;                                             \
    }                                                                  \
    const Dimensions inline_exchange = dimensions_for<width, 2>(lmax); \
    TORCH_CHECK(output_width == inline_exchange.output_width,          \
                "dpa4c_graph_compress: invalid spin output width ",    \
                output_width);                                         \
    TORCH_CHECK(type_count == 0 || spin_type_rows == type_count,       \
                "dpa4c_graph_compress: exchange spin_type must have "  \
                "shape (type_count, 4)");                              \
    return inline_exchange;                                            \
  }
  DPA4C_FOR_EACH_CHANNEL(DPA4C_DIMENSIONS)
#undef DPA4C_DIMENSIONS
  TORCH_CHECK(false, "dpa4c_graph_compress: unsupported channels ", channels);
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
#define DPA4C_BISPECTRUM_FIRST(C, L, TAG, LAYOUT)                 \
  if (channels == C && arguments.lmax == L && layout == LAYOUT) { \
    launch_for_layout<C, L, LAYOUT>(backward, arguments, stream); \
    DPA4C_CHECK_LAUNCH("dpa4c_graph_compress");                   \
    return;                                                       \
  }
#include "kernel_shapes.def"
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
#define DPA4C_BISPECTRUM_FIRST(C, L, TAG, LAYOUT)                             \
  if (channels == C && arguments.lmax == L && layout == LAYOUT) {             \
    deepmd_dpa4c::launch_first_stage<C, L, LAYOUT>(stage, arguments, stream); \
    DPA4C_CHECK_LAUNCH("dpa4c first-block stage");                            \
    return;                                                                   \
  }
#include "kernel_shapes.def"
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
#include "kernel_shapes.def"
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

template <int Channels>
BlockWidths block_widths_for(int lmax, int descriptor_stride) {
  switch (lmax) {
    case 2:
      return block_widths_of<Channels, 2>(descriptor_stride);
    case 3:
      return block_widths_of<Channels, 3>(descriptor_stride);
    case 4:
      return block_widths_of<Channels, 4>(descriptor_stride);
    default:
      TORCH_CHECK(false, "dpa4c_graph_compress: unsupported lmax ", lmax);
  }
}

BlockWidths block_widths(int channels, int lmax, int descriptor_stride) {
#define DPA4C_WIDTHS(width)                                  \
  if (channels == width) {                                   \
    return block_widths_for<width>(lmax, descriptor_stride); \
  }
  DPA4C_FOR_EACH_CHANNEL(DPA4C_WIDTHS)
#undef DPA4C_WIDTHS
  TORCH_CHECK(false, "dpa4c_graph_compress: unsupported channels ", channels);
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
#define DPA4C_BISPECTRUM_FIRST(C, L, TAG, LAYOUT)       \
  if (channels == C && lmax == L && layout == LAYOUT) { \
    has_first = true;                                   \
  }
#include "kernel_shapes.def"
  if (!has_first) {
    return false;
  }
  if (has_blocks) {
    bool has_block = false;
#define DPA4C_BISPECTRUM_BLOCK(C, L) \
  if (channels == C && lmax == L) {  \
    has_block = true;                \
  }
#include "kernel_shapes.def"
    if (!has_block) {
      return false;
    }
  }
  return true;
}

/// Immutable tensors and scalars shared by both directions of the operator.
struct Payload {
  torch::Tensor edge_index;
  torch::Tensor edge_mask;
  torch::Tensor destination_order;
  torch::Tensor destination_row_ptr;
  torch::Tensor atype;
  torch::Tensor table;
  // Low-rank table of the single-type and slotted scans and its expansion,
  // empty together when the descriptor carries none.
  torch::Tensor basis_table;
  torch::Tensor basis_matrix;
  torch::Tensor pair_film;
  torch::Tensor pair_mixing;
  torch::Tensor type_embedding;
  torch::Tensor readout_matrices;
  torch::Tensor coupling_meta;
  torch::Tensor coupling_entry;
  torch::Tensor coupling_value;
  torch::Tensor output_mean;
  torch::Tensor output_inv_std;
  // Native spin inputs. Empty together when the descriptor is spin free.
  torch::Tensor spin;
  torch::Tensor spin_pair;
  torch::Tensor spin_type;
  // Data edge in Å of every ordered type pair, row `center * type_count +
  // neighbor` of the type table; empty without a contact clamp.
  torch::Tensor contact_edges;
  bool canonical;
  int64_t lmax;
  double table_stride;
  double table_max;
  double rcut;
  double eps;
  double degree_floor;
  // Inner fraction of the contact clamp, in (0, 1) for a launch with edges.
  double contact_inner;
  int64_t node_begin = 0;
};

IndexKind index_kind_of(const torch::Tensor& edge_index) {
  switch (edge_index.scalar_type()) {
    case torch::kInt32:
    case torch::kUInt32:
      return IndexKind::Bits32;
    case torch::kInt64:
      return IndexKind::Bits64;
    default:
      TORCH_CHECK(false,
                  "dpa4c_graph_compress: edge indices must be int32, uint32, "
                  "or int64");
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

Arguments build_arguments(const Payload& payload,
                          const torch::Tensor& edge_vec,
                          int channels,
                          const Dimensions& widths) {
  // A tiled caller passes a slice of the destination row pointer, so the run
  // length follows the slice while the type table stays system-wide.
  const long node_count = payload.destination_row_ptr.numel() - 1;
  const int type_count = static_cast<int>(payload.type_embedding.size(0));
  const int radial_modes = payload.pair_mixing.numel() == 0
                               ? 0
                               : static_cast<int>(payload.pair_mixing.size(2));

  const torch::Device device = edge_vec.device();
  for (const torch::Tensor* tensor :
       {&edge_vec, &payload.edge_index, &payload.edge_mask,
        &payload.destination_order, &payload.destination_row_ptr,
        &payload.atype, &payload.table, &payload.basis_table,
        &payload.basis_matrix, &payload.pair_film, &payload.pair_mixing,
        &payload.type_embedding, &payload.readout_matrices,
        &payload.coupling_meta, &payload.coupling_entry,
        &payload.coupling_value, &payload.output_mean, &payload.output_inv_std,
        &payload.contact_edges}) {
    TORCH_CHECK(tensor->is_cuda() && tensor->device() == device,
                "dpa4c_graph_compress: every tensor input must be a CUDA "
                "tensor on the device of edge_vec");
    TORCH_CHECK(tensor->is_contiguous(),
                "dpa4c_graph_compress: all tensor inputs must be contiguous");
  }
  TORCH_CHECK(payload.destination_order.scalar_type() ==
                  payload.edge_index.scalar_type(),
              "dpa4c_graph_compress: destination_order dtype must match "
              "edge_index");
  TORCH_CHECK(payload.canonical ||
                  payload.destination_order.numel() == edge_vec.size(0),
              "dpa4c_graph_compress: non-canonical input requires one "
              "destination_order entry per edge");
  TORCH_CHECK(payload.edge_mask.scalar_type() == torch::kBool,
              "dpa4c_graph_compress: edge_mask must be bool");
  TORCH_CHECK(
      payload.destination_row_ptr.scalar_type() == torch::kInt64 &&
          payload.atype.scalar_type() == torch::kInt64,
      "dpa4c_graph_compress: row pointers and atom types must be int64");
  TORCH_CHECK(payload.atype.dim() == 1,
              "dpa4c_graph_compress: atype must be one-dimensional");
  TORCH_CHECK(payload.coupling_meta.scalar_type() == torch::kInt32 &&
                  payload.coupling_entry.scalar_type() == torch::kInt32,
              "dpa4c_graph_compress: the coupling layout must be int32");
  for (const torch::Tensor* tensor :
       {&payload.table, &payload.basis_table, &payload.basis_matrix,
        &payload.pair_film, &payload.pair_mixing, &payload.type_embedding,
        &payload.readout_matrices, &payload.coupling_value,
        &payload.output_mean, &payload.output_inv_std,
        &payload.contact_edges}) {
    TORCH_CHECK(tensor->scalar_type() == torch::kFloat32,
                "dpa4c_graph_compress: tables and weights must be fp32");
  }
  TORCH_CHECK(payload.lmax >= 2 && payload.lmax <= 4,
              "dpa4c_graph_compress: lmax must be 2, 3, or 4");
  TORCH_CHECK(std::isfinite(payload.table_stride) && payload.table_stride > 0.0,
              "dpa4c_graph_compress: table_stride must be positive and "
              "finite, got ",
              payload.table_stride);
  TORCH_CHECK(payload.contact_edges.numel() == 0 ||
                  (payload.contact_inner > 0.0 && payload.contact_inner < 1.0),
              "dpa4c_graph_compress: the inner fraction of the contact clamp "
              "must lie strictly between 0 and 1, got ",
              payload.contact_inner);
  // The shared mode cache is sized from a compile-time maximum and the split
  // spline row assumes an even table width, so the rank set is closed.
  TORCH_CHECK(radial_modes == 0 || radial_modes == 2 || radial_modes == 4 ||
                  radial_modes == 8,
              "dpa4c_graph_compress: radial_modes must be 0, 2, 4, or 8, got ",
              radial_modes);
  TORCH_CHECK(edge_vec.dim() == 2 && edge_vec.size(1) == 3,
              "dpa4c_graph_compress: edge_vec must have shape (E, 3)");
  TORCH_CHECK(payload.table.dim() == 2 && payload.table.size(0) > 0 &&
                  payload.table.size(1) == 6 * (channels + radial_modes),
              "dpa4c_graph_compress: invalid radial table shape");
  // The scans bound the bond-length windows of a row by the table reach, so
  // the reach lies within the knots of the table.
  const double table_extent =
      static_cast<double>(payload.table.size(0)) * payload.table_stride;
  TORCH_CHECK(payload.table_max >= payload.rcut &&
                  payload.table_max <= table_extent * (1.0 + 1e-12),
              "dpa4c_graph_compress: table_max must cover rcut within the ",
              payload.table.size(0), " intervals of the radial table, got ",
              payload.table_max, " for rcut ", payload.rcut, " and stride ",
              payload.table_stride);
  // A low-rank table shares the knots of the radial table and holds the
  // degree-one channels, the basis functions and the modes.
  if (payload.basis_table.numel() != 0) {
    TORCH_CHECK(widths.basis > 0, "dpa4c_graph_compress: ",
                payload.spin.dim() == 2
                    ? std::string("a spin-conditioned descriptor admits")
                    : std::to_string(channels) + " channels admit",
                " no low-rank radial table");
    TORCH_CHECK(payload.basis_table.dim() == 2 &&
                    payload.basis_table.size(0) == payload.table.size(0) &&
                    payload.basis_table.size(1) ==
                        6 * (widths.degree_one + widths.basis + radial_modes),
                "dpa4c_graph_compress: invalid low-rank radial table shape");
    TORCH_CHECK(
        payload.basis_matrix.sizes() ==
            torch::IntArrayRef({widths.basis, channels - widths.degree_one}),
        "dpa4c_graph_compress: the low-rank expansion must have "
        "shape (",
        widths.basis, ", ", channels - widths.degree_one, ")");
  } else {
    TORCH_CHECK(payload.basis_matrix.numel() == 0,
                "dpa4c_graph_compress: a low-rank expansion requires its "
                "table");
  }
  TORCH_CHECK(payload.type_embedding.dim() == 2 && type_count > 1,
              "dpa4c_graph_compress: invalid type embedding shape");
  TORCH_CHECK(
      payload.pair_film.sizes() ==
          torch::IntArrayRef(
              {static_cast<long>(type_count) * type_count, channels, 2}),
      "dpa4c_graph_compress: invalid PairFiLM cache shape");
  TORCH_CHECK(
      radial_modes == 0 ||
          payload.pair_mixing.sizes() ==
              torch::IntArrayRef({static_cast<long>(type_count) * type_count,
                                  channels, radial_modes}),
      "dpa4c_graph_compress: invalid mode-mixing cache shape");
  // The kernel addresses the packed projections with a fixed degree-one
  // stride, so the padded block must have exactly that extent.
  TORCH_CHECK(payload.readout_matrices.sizes() ==
                  torch::IntArrayRef({8, widths.degree_one, widths.degree_one}),
              "dpa4c_graph_compress: invalid readout matrix shape");
  TORCH_CHECK(payload.coupling_meta.dim() == 2 &&
                  payload.coupling_meta.size(1) == 8 &&
                  payload.coupling_meta.size(0) == widths.coupling_records,
              "dpa4c_graph_compress: the coupling layout must describe ",
              widths.coupling_records, " degree triples");
  TORCH_CHECK(payload.coupling_entry.numel() == payload.coupling_value.numel(),
              "dpa4c_graph_compress: coupling coordinates and values must "
              "have equal length");
  TORCH_CHECK(payload.output_mean.numel() == widths.output_width &&
                  payload.output_inv_std.numel() == widths.output_width,
              "dpa4c_graph_compress: invalid output calibration shape");
  TORCH_CHECK(
      payload.contact_edges.numel() == 0 ||
          payload.contact_edges.sizes() ==
              torch::IntArrayRef({static_cast<long>(type_count) * type_count}),
      "dpa4c_graph_compress: contact_edges must be empty or have "
      "shape (type_count^2,)");
  // The scans read the radial tables, the low-rank expansion, the mode mixing
  // and the per-type spin table as float4, and the PairFiLM and ordered spin
  // caches as float2.
  const auto aligned = [](const torch::Tensor& tensor, std::uintptr_t bytes) {
    return tensor.numel() == 0 ||
           reinterpret_cast<std::uintptr_t>(tensor.data_ptr()) % bytes == 0;
  };
  TORCH_CHECK(
      aligned(payload.table, 16) && aligned(payload.basis_table, 16) &&
          aligned(payload.basis_matrix, 16) &&
          aligned(payload.pair_mixing, 16) && aligned(payload.spin_type, 16) &&
          aligned(payload.pair_film, 8) && aligned(payload.spin_pair, 8),
      "dpa4c_graph_compress: the radial tables, the low-rank "
      "expansion, the mode mixing and the per-type spin table must be "
      "16-byte aligned, and the PairFiLM and ordered spin caches "
      "8-byte aligned");
  // A run covers ``node_count`` destination rows starting at ``node_begin``;
  // the type table is system-wide because neighbor lookups index it with
  // absolute source indices. Whole-system entry points additionally require
  // the two to describe the same node axis.
  TORCH_CHECK(payload.atype.size(0) >= payload.node_begin + node_count,
              "dpa4c_graph_compress: atype does not cover the destination "
              "node window");

  // === Native spin ===
  const bool has_spin = payload.spin.dim() == 2;
  if (has_spin) {
    for (const torch::Tensor* tensor :
         {&payload.spin, &payload.spin_pair, &payload.spin_type}) {
      TORCH_CHECK(tensor->is_cuda() && tensor->device() == device &&
                      tensor->is_contiguous() &&
                      tensor->scalar_type() == torch::kFloat32,
                  "dpa4c_graph_compress: spin inputs must be contiguous fp32 "
                  "CUDA tensors on the device of edge_vec");
    }
    TORCH_CHECK(payload.spin.dim() == 2 && payload.spin.size(1) == 3 &&
                    payload.spin.size(0) == payload.atype.size(0),
                "dpa4c_graph_compress: spin must have shape (N_all, 3)");
    TORCH_CHECK(
        payload.spin_pair.sizes() ==
            torch::IntArrayRef({static_cast<long>(type_count) * type_count,
                                widths.spin_channels, 2}),
        "dpa4c_graph_compress: invalid ordered spin cache shape");
    TORCH_CHECK(payload.spin_type.sizes() ==
                    torch::IntArrayRef({static_cast<long>(type_count), 4}),
                "dpa4c_graph_compress: invalid per-type spin table shape");
  } else {
    TORCH_CHECK(
        payload.spin.dim() == 1 && payload.spin.numel() == 0 &&
            payload.spin_pair.numel() == 0 && payload.spin_type.numel() == 0,
        "dpa4c_graph_compress: absent spin must be a rank-one empty tensor, "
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
    arguments.bridged = true;
  }
  arguments.canonical = payload.canonical;
  arguments.prefetch_bonds =
      payload.canonical &&
      prefetches_bonds(edge_vec.size(0) * 3 * static_cast<long>(sizeof(float)));
  arguments.index_kind = index_kind_of(payload.edge_index);
  arguments.edge_index = payload.edge_index.data_ptr();
  arguments.destination_order = payload.destination_order.numel() != 0
                                    ? payload.destination_order.data_ptr()
                                    : nullptr;
  arguments.edge_vec = edge_vec.data_ptr<float>();
  arguments.edge_mask = payload.edge_mask.numel() != 0
                            ? payload.edge_mask.data_ptr<bool>()
                            : nullptr;
  arguments.destination_row_ptr = payload.destination_row_ptr.data_ptr<long>();
  if (payload.basis_table.numel() != 0) {
    arguments.basis_table = payload.basis_table.data_ptr<float>();
    arguments.basis_matrix = payload.basis_matrix.data_ptr<float>();
  }
  arguments.node_begin = payload.node_begin;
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

void check_pair_table(const torch::Tensor& table,
                      const torch::Device& device,
                      long types) {
  TORCH_CHECK(table.is_cuda() && table.device() == device &&
                  table.is_contiguous() &&
                  table.scalar_type() == torch::kFloat32 &&
                  table.sizes() ==
                      torch::IntArrayRef({types * types, deepmd::kPairRow}),
              "dpa4c_graph_compress: pair_table must be a contiguous fp32 "
              "CUDA tensor on the device of edge_vec with shape "
              "(type_count^2, 16)");
}

/// Attach the analytical pair potential to one backward launch.
///
/// \param arguments Launch bundle of the run.
/// \param pair_table Series constants and truncation of every ordered type
///                   pair with shape `((T + 1)^2, kPairRow)`, fp32.
/// \param device Device of the edge vectors, which the table must share.
/// \param pair_seed Energy cotangent of the first node of the run, fp64.
/// \param pair_energy Energy of the first node of the run, fp64; the scan
///                    adds the pair energy onto it.
void attach_pair_term(Arguments& arguments,
                      const torch::Tensor& pair_table,
                      const torch::Device& device,
                      const double* pair_seed,
                      double* pair_energy) {
  check_pair_table(pair_table, device, arguments.type_count);
  arguments.pair_table = pair_table.data_ptr<float>();
  arguments.pair_seed = pair_seed;
  arguments.pair_energy = pair_energy;
  arguments.bridged = true;
}

void add_pair_energy(const Payload& payload,
                     const torch::Tensor& vectors,
                     const torch::Tensor& table,
                     const torch::Tensor& mask,
                     const torch::Tensor& energy,
                     long owned,
                     cudaStream_t stream) {
  if (!table.numel()) {
    return;
  }
  const long types = payload.type_embedding.size(0);
  check_pair_table(table, vectors.device(), types);
  deepmd::add_pair_energy(
      stream, owned, payload.destination_row_ptr.data_ptr<long>(),
      payload.edge_index.data_ptr(),
      index_kind_of(payload.edge_index) == IndexKind::Bits32,
      vectors.data_ptr<float>(), payload.atype.data_ptr<long>(), types,
      mask.data_ptr<int>(), table.data_ptr<float>(), nullptr,
      energy.data_ptr<double>());
}
using deepmd::dpa4c::NodeTypeWords;
using deepmd::dpa4c::publish_node_types;
static_assert(kTypeWords == NodeTypeWords::count);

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

void check_split_tensors(
    const std::optional<std::vector<torch::Tensor>>& split_tensors) {
  TORCH_CHECK(!split_tensors.has_value() || split_tensors->empty(),
              "DPA4C CUDA operators do not support non-empty split_tensors");
}

}  // namespace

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
  check_split_tensors(split_tensors);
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
  const long node_count = destination_row_ptr.numel() - 1;
  // The destination row pointer defines the node axis; the type table must
  // describe exactly that axis, or the two disagree on how many nodes exist.
  TORCH_CHECK(atype.size(0) == destination_row_ptr.numel() - 1,
              "dpa4c_graph_compress: atype and destination_row_ptr describe "
              "different node counts");
  TORCH_CHECK(edge_vec.is_cuda(),
              "dpa4c_graph_compress: edge_vec must be a CUDA tensor");
  const c10::cuda::CUDAGuard device_guard(edge_vec.device());
  const bool has_spin = spin.dim() == 2;
  const int channels = static_cast<int>(type_embedding.size(1));
  const Dimensions widths = profile_dimensions(
      channels, static_cast<int>(lmax), has_spin, output_inv_std.numel(),
      spin_type.dim() == 2 ? spin_type.size(0) : 0, type_embedding.size(0));
  auto options = edge_vec.options().dtype(torch::kFloat32);
  if (node_count == 0) {
    return {torch::empty({0, widths.output_width}, options),
            torch::empty({0, widths.state_stride}, options)};
  }
  auto descriptor_buf =
      torch::empty({node_count, widths.output_stride}, options);
  auto state = torch::empty({node_count, widths.state_stride}, options);
  auto edge_vec_float = edge_vec.to(torch::kFloat32).contiguous();
  const auto stream = at::cuda::getCurrentCUDAStream();
  Arguments arguments =
      build_arguments(payload, edge_vec_float, channels, widths);
  arguments.descriptor = descriptor_buf.data_ptr<float>();
  arguments.state_out = state.data_ptr<float>();
  const torch::Tensor node_types =
      canonical ? scan_node_types(atype, arguments, stream) : torch::Tensor();
  dispatch(channels, false, arguments, stream);
  auto descriptor =
      widths.output_stride == widths.output_width
          ? descriptor_buf
          : descriptor_buf.narrow(1, 0, widths.output_width).contiguous();
  return {descriptor, state};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
dpa4c_graph_compress_backward_impl(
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
    std::optional<std::vector<torch::Tensor>> split_tensors,
    bool reuse_state) {
  check_split_tensors(split_tensors);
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
  const bool has_spin = spin.dim() == 2;
  const long node_count = destination_row_ptr.numel() - 1;
  // The destination row pointer defines the node axis; the type table must
  // describe exactly that axis, or the two disagree on how many nodes exist.
  TORCH_CHECK(
      atype.size(0) == destination_row_ptr.numel() - 1,
      "dpa4c_graph_compress_backward: atype and destination_row_ptr describe "
      "different node counts");
  TORCH_CHECK(edge_vec.is_cuda(),
              "dpa4c_graph_compress_backward: edge_vec must be a CUDA tensor");
  const c10::cuda::CUDAGuard device_guard(edge_vec.device());
  const int channels = static_cast<int>(type_embedding.size(1));
  const Dimensions widths = profile_dimensions(
      channels, static_cast<int>(lmax), has_spin, output_inv_std.numel(),
      spin_type.dim() == 2 ? spin_type.size(0) : 0, type_embedding.size(0));
  TORCH_CHECK(state.is_cuda() && state.device() == edge_vec.device() &&
                  state.is_contiguous() &&
                  state.scalar_type() == torch::kFloat32 &&
                  state.sizes() ==
                      torch::IntArrayRef({node_count, widths.state_stride}),
              "dpa4c_graph_compress_backward: invalid saved state");
  TORCH_CHECK(
      descriptor_gradient.is_cuda() &&
          descriptor_gradient.device() == edge_vec.device() &&
          descriptor_gradient.numel() == node_count * widths.output_width,
      "dpa4c_graph_compress_backward: invalid descriptor gradient");
  auto float_options = edge_vec.options().dtype(torch::kFloat32);
  const auto absent = [&float_options] {
    return torch::empty({0}, float_options);
  };
  const bool has_pair = pair_table.numel() != 0;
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
  auto edge_vec_float = edge_vec.to(torch::kFloat32).contiguous();
  auto edge_gradient = torch::empty_like(edge_vec_float);
  auto moment_gradient = reuse_state ? state : torch::empty_like(state);
  auto spin_gradient =
      has_spin ? torch::empty({node_count, 3}, float_options) : absent();
  auto edge_spin_gradient =
      has_spin ? torch::empty_like(edge_vec_float) : absent();
  const auto stream = at::cuda::getCurrentCUDAStream();
  auto pair_seed_c = pair_seed.contiguous();
  Arguments arguments =
      build_arguments(payload, edge_vec_float, channels, widths);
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
                "dpa4c_graph_compress_backward: pair_seed must be an fp64 "
                "CUDA tensor on the device of edge_vec with one entry per "
                "node");
    attach_pair_term(arguments, pair_table, edge_vec.device(),
                     pair_seed_c.data_ptr<double>(),
                     pair_energy.data_ptr<double>());
  }
  const torch::Tensor node_types =
      canonical ? scan_node_types(atype, arguments, stream) : torch::Tensor();
  dispatch(channels, true, arguments, stream);
  return {edge_gradient.to(edge_vec.scalar_type()), spin_gradient,
          edge_spin_gradient, pair_energy};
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
  return dpa4c_graph_compress_backward_impl(
      descriptor_gradient, state, edge_vec, edge_index, edge_mask,
      destination_order, destination_row_ptr, atype, table, basis_table,
      basis_matrix, pair_film, pair_mixing, type_embedding, readout_matrices,
      coupling_meta, coupling_entry, coupling_value, output_mean,
      output_inv_std, spin, spin_pair, spin_type, contact_edges, canonical,
      lmax, table_stride, table_max, rcut, eps, degree_floor, contact_inner,
      pair_table, pair_seed, std::move(split_tensors), false);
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
  source = deepmd::canonical_index_view(source);
  TORCH_CHECK(source.dim() == 1 && source.numel() == edge_vec.size(0),
              "dpa4c_canonical_compress: source and edge_vec must share the "
              "edge axis");
  auto edge_mask = torch::empty({0}, edge_vec.options().dtype(torch::kBool));
  auto destination_order = torch::empty({0}, source.options());
  return dpa4c_graph_compress(
      edge_vec, source, edge_mask, destination_order, destination_row_ptr,
      atype, table, basis_table, basis_matrix, pair_film, pair_mixing,
      type_embedding, readout_matrices, coupling_meta, coupling_entry,
      coupling_value, output_mean, output_inv_std, spin, spin_pair, spin_type,
      contact_edges, true, lmax, table_stride, table_max, rcut, eps,
      degree_floor, contact_inner, std::move(split_tensors));
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
dpa4c_canonical_compress_backward_common(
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
    std::optional<std::vector<torch::Tensor>> split_tensors,
    bool reuse_state) {
  source = deepmd::canonical_index_view(source);
  TORCH_CHECK(source.dim() == 1 && source.numel() == edge_vec.size(0),
              "dpa4c_canonical_compress_backward: source and edge_vec must "
              "share the edge axis");
  auto edge_mask = torch::empty({0}, edge_vec.options().dtype(torch::kBool));
  auto destination_order = torch::empty({0}, source.options());
  // The compact descriptor operators carry no analytical pair potential; the
  // fused energy-force operator evaluates it on this ABI.
  auto no_pair = torch::empty({0}, edge_vec.options().dtype(torch::kFloat32));
  auto [edge_gradient, spin_gradient, edge_spin_gradient, pair_energy] =
      dpa4c_graph_compress_backward_impl(
          descriptor_gradient, state, edge_vec, source, edge_mask,
          destination_order, destination_row_ptr, atype, table, basis_table,
          basis_matrix, pair_film, pair_mixing, type_embedding,
          readout_matrices, coupling_meta, coupling_entry, coupling_value,
          output_mean, output_inv_std, spin, spin_pair, spin_type,
          contact_edges, true, lmax, table_stride, table_max, rcut, eps,
          degree_floor, contact_inner, no_pair, no_pair,
          std::move(split_tensors), reuse_state);
  return {edge_gradient, spin_gradient, edge_spin_gradient};
}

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
  return dpa4c_canonical_compress_backward_common(
      descriptor_gradient, state, edge_vec, source, destination_row_ptr, atype,
      table, basis_table, basis_matrix, pair_film, pair_mixing, type_embedding,
      readout_matrices, coupling_meta, coupling_entry, coupling_value,
      output_mean, output_inv_std, spin, spin_pair, spin_type, contact_edges,
      lmax, table_stride, table_max, rcut, eps, degree_floor, contact_inner,
      std::move(split_tensors), false);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
dpa4c_canonical_compress_backward_inplace(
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
  return dpa4c_canonical_compress_backward_common(
      descriptor_gradient, state, edge_vec, source, destination_row_ptr, atype,
      table, basis_table, basis_matrix, pair_film, pair_mixing, type_embedding,
      readout_matrices, coupling_meta, coupling_entry, coupling_value,
      output_mean, output_inv_std, spin, spin_pair, spin_type, contact_edges,
      lmax, table_stride, table_max, rcut, eps, degree_floor, contact_inner,
      std::move(split_tensors), true);
}

namespace {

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

using deepmd::dpa4c::EvaluationWords;
static_assert(deepmd::dpa4c::DirectWorkspace::force_words == kForceWords);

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
    const long type = raw < 0 ? 0 : raw;
    node_type[node] = type;
    same &= deepmd::scan_node_type(raw < 0 ? raw : type, first, present);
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

// Per-node results of one evaluation of a single frame, and its totals: the
// fixed-point force (and magnetic force) totals in fp64, the node energies
// masked by ownership, zeros for a per-atom virial nobody asked for, and the
// frame energy and virial. Each block reduces a fixed slice of the nodes in a
// fixed order, the last block to finish folds the block partials in a fixed
// order, and only the nodes of the frame, ``[0, n_node[0])``, contribute.
//
// The slice of a block is that of kEpilogueThreads logical threads, and every
// total of a logical thread is carried by a warp of its own: thread ``t`` of
// the warps of total ``k`` accumulates total ``k`` of the nodes of logical
// thread ``t`` in node order, each warp reduces its 32 values by the same
// butterfly, and the warp sums and the block partials combine in the same
// order whichever warp holds them. The order of every sum is therefore the
// one of a block of kEpilogueThreads threads carrying all totals, while the
// double-precision work, which most devices run at a small fraction of the
// single-precision rate, spreads over kEpilogueTotals times as many warps.
// The warps of a total also write the per-node results that pair with it.
//
// The long-range energy and explicit derivatives occupy the owned prefix.
// Halo rows receive only the descriptor forces and source virials.
template <class Real>
struct ExplicitTerms {
  long count;
  const double* energy;
  const Real* force;
  const double* frame_virial;
};

// Full frames share a block with ten reductions. Three extra warps
// convert all owned and ghost forces through their grid-stride loop.
constexpr int kWritebackThreads = 3 * 32;
constexpr int kForceOnlyThreads = 256;
// Preserve pre-existing owned forces. Ghost slots belong to this
// pair's reverse exchange and must not carry over from a prior step.
__device__ __forceinline__ void write_direct_force(double& dst,
                                                   double value,
                                                   bool owned) {
  dst = owned ? dst + value : value;
}

template <class Real, int Totals, bool Writeback = false>
__global__ void __launch_bounds__(kEpilogueThreads* Totals +
                                  (Writeback ? kWritebackThreads : 0))
    energy_force_epilogue_kernel(
        long node_count,
        const long* __restrict__ n_node,
        const unsigned long long* __restrict__ force_fixed,
        const unsigned long long* __restrict__ spin_fixed,
        const float* __restrict__ spin_gradient,
        const double* __restrict__ raw_energy,
        const double* __restrict__ seed,
        const float* __restrict__ node_virial,
        ExplicitTerms<Real> extra,
        double* __restrict__ force,
        double* __restrict__ force_mag,
        double* __restrict__ atom_energy,
        double* __restrict__ partial,
        EvaluationWords* __restrict__ words,
        double* __restrict__ energy,
        double* __restrict__ virial,
        deepmd::DirectBuffers output) {
  constexpr int kWarps = kEpilogueThreads / 32;
  const long frame_end =
      Writeback ? min(int(n_node[0]), *output.active) : n_node[0];
  const long owned = Writeback && output.local ? *output.local : node_count;
  if constexpr (Writeback) {
    if (output.overflow && *output.overflow) {
      return;
    }
    // All source rows must finish before the conversion. A packed direct
    // evaluation has no extra energy, force or virial terms.
    const long tid = blockIdx.x * kWritebackThreads + threadIdx.x;
    if (tid == 0) {
      *output.expired = 0;
    }
    for (long i = tid; threadIdx.x < kWritebackThreads && i < frame_end;
         i += kWritebackThreads * gridDim.x) {
      const long model = i < owned ? i : i + node_count - owned;
      const auto* row = force_fixed + model * kForceWords;
      if (row[kForceRangeWord]) {
        atomicExch(&words->bad_force, 1);
      }
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        double& dst = output.forces[3 * i + k];
        const double value = output.scale * fixed_point_value(row[k]);
        write_direct_force(dst, value, i < owned);
      }
    }
  }
  const int lane = threadIdx.x % 32;
  __shared__ double warp_totals[kWarps][Totals];
  __shared__ bool last_block;
  const int row = int(threadIdx.x) - (Writeback ? kWritebackThreads : 0);
  if (row >= 0) {
    const int total = row / kEpilogueThreads;
    const int logical = row % kEpilogueThreads;
    const int warp = logical / 32;
    // Total 0 is energy and total 1 + c is virial component c.
    const int component = total - 1;
    double sum = 0.0;
    for (long node = blockIdx.x * static_cast<long>(kEpilogueThreads) + logical;
         node < owned;
         node += static_cast<long>(kEpilogueThreads) * gridDim.x) {
      if (Totals == 1 || total == 0) {
        // A node whose force contributions left the range of the fixed-point
        // totals reports its energy as not a number, which marks the forces of
        // its frame.
        double value =
            (Writeback ? atom_energy[node] : raw_energy[node]) * seed[node];
        if constexpr (Totals > 1) {
          if (force_fixed[node * kForceWords + kForceRangeWord] != 0) {
            value = CUDART_NAN;
          }
        }
        if (node < extra.count) {
          value += extra.energy[node];
        }
        atom_energy[node] = value;
        if constexpr (Writeback) {
          output.energies[node] = value;
        }
        if (node < frame_end) {
          sum += value;
        }
        continue;
      }
      if (!Writeback && component < 3) {
        double value =
            fixed_point_value(force_fixed[node * kForceWords + component]);
        if (node < extra.count) {
          value += static_cast<double>(extra.force[node * 3 + component]);
        }
        force[node * 3 + component] = value;
        if (force_mag != nullptr) {
          // The magnetic force is minus the energy gradient with respect to the
          // moment: its on-site part and the neighbour part of its sources.
          force_mag[node * 3 + component] =
              -(static_cast<double>(spin_gradient[node * 3 + component]) +
                fixed_point_value(spin_fixed[node * kForceWords + component]));
        }
      }
      if (node < frame_end) {
        sum += static_cast<double>(node_virial[node * 9 + component]);
      }
    }

    // === Block totals in a fixed order ===
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      sum += __shfl_down_sync(0xffffffffu, sum, offset);
    }
    if (lane == 0) {
      warp_totals[warp][total] = sum;
    }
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
        if constexpr (Writeback) {
          output.virial[fold - 1] = value;
        }
      }
      if constexpr (Writeback) {
        // Energy followed by xx, yy, zz, xy, xz, yz in LAMMPS order.
        constexpr int slot[] = {0, 1, -1, -1, 4, 2, -1, 5, 6, 3};
        if (output.thermo && slot[fold] >= 0) {
          output.thermo[slot[fold]] = output.energy_scale * value;
        }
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
  bool finite = !Writeback || !__ldcg(&words->bad_force);
#pragma unroll
  for (int index = 0; index < Totals; ++index) {
    finite = finite && isfinite(totals[index]);
  }
  if (!finite) {
    const long frame_entries =
        3 * (Writeback || frame_end < node_count ? frame_end : node_count);
    for (long index = threadIdx.x; index < frame_entries; index += blockDim.x) {
      (Writeback ? output.forces : force)[index] = CUDART_NAN;
      if (force_mag != nullptr) {
        force_mag[index] = CUDART_NAN;
      }
    }
  }
}

// The force-only half scan publishes these failures during its pullback.
// Other scans record them per node. Check the whole frame before scattering.
__global__ void check_direct_force(long owned,
                                   const long* n_node,
                                   const unsigned long long* force_fixed,
                                   const double* energy,
                                   EvaluationWords* words,
                                   deepmd::DirectBuffers out) {
  const long live = min(int(*n_node), *out.active);
  const long local = out.local ? *out.local : owned;
  for (long i = blockIdx.x * blockDim.x + threadIdx.x; i < live;
       i += gridDim.x * blockDim.x) {
    const long row = i < local ? i : i + owned - local;
    if (force_fixed[row * kForceWords + kForceRangeWord] ||
        (i < local && !isfinite(energy[i]))) {
      atomicExch(&words->bad_force, 1);
    }
  }
}

__global__ void __launch_bounds__(kForceOnlyThreads)
    force_only_epilogue_kernel(long owned,
                               const long* n_node,
                               const unsigned long long* force_fixed,
                               const EvaluationWords* words,
                               deepmd::DirectBuffers out) {
  if (out.overflow && *out.overflow) {
    return;
  }
  const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid == 0) {
    *out.expired = 0;
  }
  // Three blocks per group advance the grid by whole XYZ triples.
  static_assert(kForceWords == 4);
  const long live = min(int(*n_node), *out.active);
  const long local = out.local ? *out.local : owned;
  const long shift = kForceWords * (owned - local);
  const unsigned step = gridDim.x * blockDim.x;
  const bool bad = words->bad_force != 0;
  for (long i = tid / 3, k = tid; i < live; i += step / 3, k += step) {
    const auto word = k + i + (i < local ? 0 : shift);
    const double value =
        bad ? CUDART_NAN : out.scale * fixed_point_value(force_fixed[word]);
    write_direct_force(out.forces[k], value, i < local);
  }
}

// Per-node results of a batch of several frames; the frame totals follow
// from the segment reductions of the caller.
template <class Real>
__global__ void energy_force_nodes_kernel(
    long node_count,
    const unsigned long long* __restrict__ force_fixed,
    const unsigned long long* __restrict__ spin_fixed,
    const float* __restrict__ spin_gradient,
    const double* __restrict__ raw_energy,
    const double* __restrict__ seed,
    ExplicitTerms<Real> extra,
    double* __restrict__ force,
    double* __restrict__ force_mag,
    double* __restrict__ atom_energy) {
  for (long node = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
       node < node_count; node += static_cast<long>(blockDim.x) * gridDim.x) {
#pragma unroll
    for (int component = 0; component < 3; ++component) {
      double value =
          fixed_point_value(force_fixed[node * kForceWords + component]);
      if (node < extra.count) {
        value += static_cast<double>(extra.force[node * 3 + component]);
      }
      force[node * 3 + component] = value;
      if (force_mag != nullptr) {
        force_mag[node * 3 + component] =
            -(static_cast<double>(spin_gradient[node * 3 + component]) +
              fixed_point_value(spin_fixed[node * kForceWords + component]));
      }
    }
    double value = force_fixed[node * kForceWords + kForceRangeWord] != 0
                       ? CUDART_NAN
                       : raw_energy[node] * seed[node];
    if (node < extra.count) {
      value += extra.energy[node];
    }
    atom_energy[node] = value;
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
template <class Real = float>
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
  ExplicitTerms<Real> extra{};
  if (long_range) {
    extra.count = long_range->atom_energy.size(0);
    extra.energy = long_range->atom_energy.data_ptr<double>();
    if (long_range->force.defined()) {
      extra.force = long_range->force.data_ptr<Real>();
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
      energy_force_epilogue_kernel<Real, count>
          <<<blocks, kEpilogueThreads * count, 0, stream>>>(
              node_count, step.n_node.data_ptr<long>(), force_words, spin_words,
              spin_gradient, step.raw_energy.data_ptr<double>(),
              step.seed.data_ptr<double>(), step.node_virial.data_ptr<float>(),
              extra, force.data_ptr<double>(), force_mag,
              atom_energy.data_ptr<double>(), partial.data_ptr<double>(),
              step.evaluation_words, energy.data_ptr<double>(),
              virial.data_ptr<double>(), {});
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

  long count() const { return records.defined() ? records.size(0) : 0; }
};

__global__ void check_block_cutoff(const float* record, float cutoff) {
  CUDA_KERNEL_ASSERT(record[0] == cutoff);
}

/// The further blocks of ``blocks`` and ``block_rcut``, whose cutoffs must not
/// rise from block to block above ``rcut``, that of the first block. Without
/// the cutoffs, every block scans the edges of the first, whose messages
/// beyond its own cutoff vanish with its envelope.
FurtherBlocks further_blocks(
    const char* op,
    const std::optional<torch::Tensor>& blocks,
    const std::optional<std::vector<double>>& block_rcut,
    double rcut) {
  FurtherBlocks further{blocks.value_or(torch::Tensor()), {}};
  TORCH_CHECK(!further.records.defined() || further.records.dim() == 2, op,
              ": the records of the further blocks must form a matrix, got ",
              further.records.sizes());
  const long count = further.count();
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
    TORCH_CHECK(
        further.records.is_cuda() && further.records.is_contiguous() &&
            further.records.scalar_type() == torch::kFloat32 &&
            further.records.get_device() == c10::cuda::current_device() &&
            further.records.size(1) > 0,
        op,
        ": block records must be a contiguous float32 matrix on "
        "the graph's CUDA device");
    for (long b = 0; b < count; ++b) {
      check_block_cutoff<<<1, 1, 0, at::cuda::getCurrentCUDAStream()>>>(
          further.records.data_ptr<float>() + b * further.records.size(1),
          static_cast<float>(further.cutoffs[b]));
    }
    DPA4C_CHECK_LAUNCH("dpa4c block cutoff validation");
  }
  return further;
}

/// A node buffer of a fused energy-force operator. With further blocks the
/// runs cover the owned rows alone, so a buffer that the epilogue reads for
/// every node starts cleared.
torch::Tensor node_buffer(long block_count,
                          at::IntArrayRef shape,
                          const torch::TensorOptions& options) {
  return block_count > 0 ? torch::zeros(shape, options)
                         : torch::empty(shape, options);
}

/// The launch of the first block of a fused energy-force operator over the run
/// of ``count`` rows from ``begin``, from ``payload``, the canonical payload of
/// the whole node set: the run writes its descriptor at ``descriptor`` and its
/// moments at ``state``, and reads the node types that the prologue of the
/// call scanned into ``words``. The row split of its scans, which sets their
/// summation order, follows from ``system_nodes``, the rows that the call
/// evaluates in all, so that every run of a tiled call sums alike.
Arguments first_block_run(Payload payload,
                          const torch::Tensor& edge_vec,
                          int channels,
                          const Dimensions& widths,
                          long system_nodes,
                          long begin,
                          long count,
                          float* descriptor,
                          float* state,
                          EvaluationWords* words) {
  payload.destination_row_ptr =
      payload.destination_row_ptr.slice(0, begin, begin + count + 1);
  payload.node_begin = begin;
  Arguments arguments = build_arguments(payload, edge_vec, channels, widths);
  arguments.system_node_count = system_nodes;
  arguments.descriptor = descriptor;
  arguments.state_out = state;
  arguments.type_mismatch = &words->node_types.type_mismatch;
  arguments.type_present = present_types(arguments, &words->node_types);
  return arguments;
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
  torch::Tensor row_ptr;
  torch::Tensor source;
  torch::Tensor edge_vec;
};

/// Whether an edge lies inside the cutoff whose square, widened by a relative
/// 1e-5, is ``bound``. The regularized length of block_geometry is at least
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
  EdgeGraph selected{torch::Tensor(), torch::empty_like(graph.source),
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
  with_index_type(index_kind_of(graph.source), [&](auto index) {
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
  with_index_type(index_kind_of(graph.source), [&](auto index) {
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

/// Both block layouts scan the same receiver lists. A certified candidate
/// mask covers every cutoff in the stack and every step of the plan. Other
/// callers derive the lists from the instantaneous edges of each cutoff.
class BlockScans {
 public:
  template <class Pass>
  explicit BlockScans(const Pass& pass) : halo_(pass.halo) {
    // Packed images keep the original rows and evaluate block cutoffs in
    // the panel. They never cross a feature-exchange boundary.
    if (pass.direct) {
      return;
    }
    const long blocks = pass.records.size(0);
    graphs_.reserve(blocks);
    for (long b = 0; b < blocks; ++b) {
      const double previous = b == 0 ? pass.rcut : pass.block_rcut[b - 1];
      const EdgeGraph& before = b == 0 ? pass.graph : graphs_.back();
      graphs_.push_back(
          pass.block_rcut[b] < previous
              ? select_block_edges(before, pass.block_rcut[b], pass.stream)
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
    if (args.packed_images) {
      return args;
    }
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

  template <class Block, class Launch>
  void run(BlockStage stage,
           const Block& block,
           long b,
           long begin,
           const torch::Tensor& exchanged,
           const Launch& launch,
           bool refresh = true) const {
    if (begin != 0) {
      launch(stage, block);
      return;
    }
    if (!split_.rows && dynamic_.empty()) {
      if (refresh) {
        halo_.exchange(exchanged);
      }
      launch(stage, block);
      return;
    }
    Block part = block;
    part.scan_rows =
        split_.rows ? split_.rows : dynamic_[b].rows.data_ptr<int>();
    part.scan_row_count =
        split_.counts ? split_.counts : dynamic_[b].counts.data_ptr<int>();
    // Replay uses the same row groups and the already refreshed sources.
    // Its tile count is rank-local and cannot initiate another exchange.
    if (refresh) {
      halo_.exchange({{{exchanged.data_ptr<float>(), exchanged.size(1)}}},
                     false, [&] { launch(stage, part); });
    } else {
      launch(stage, part);
    }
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

// A local energy fitting can retire a descriptor tile in place. A head
// that borrows the original features receives a separate gradient tile.
struct TerminalReadout {
  const float* gain = nullptr;
  const float* tensor = nullptr;
  const float* vector = nullptr;

  void attach(Arguments& a) const {
    a.readout_gain = gain;
    a.tensor_probe = tensor;
    a.vector_probe = vector;
  }
};

struct EnergyFitting {
  const FittingRuns& runs;
  cudaStream_t stream;
  const Dimensions& widths;
  const long* types;
  const double* seed;
  double* energy;
  long folded_width = 0;

  void operator()(long begin,
                  long count,
                  const float* rows,
                  float* gradient) const {
    runs.output_and_cotangent(
        stream, begin, count, rows, seed ? gradient : nullptr,
        folded_width ? folded_width : widths.output_width, types + begin,
        seed ? seed + begin : nullptr, energy + begin,
        folded_width ? folded_width : widths.output_stride);
  }
};

// A resident head consumes all owner rows in one call. A tiled head
// projects each run before its solve and accepts the scalar and Cartesian
// cotangents at different stages of the descriptor pullback.
struct BlockHead {
  const EnergyFitting& run;
  std::function<void()> all;
  bool gradients;
  TerminalReadout readout{};
};

/// What the further blocks of a descriptor share with the run loop of the
/// fused energy-force operator ``op``, which names it in their diagnostics.
struct BlockPass {
  const char* op;
  const torch::Tensor& records;
  // Cutoff in Å of the first block, that of the graph, and of every further
  // block, one per record and none above the one before.
  double rcut;
  const std::vector<double>& block_rcut;
  // The graph of the first block, its row pointers over the whole node set.
  const EdgeGraph& graph;
  const HaloPlan& halo;
  int channels;
  int lmax;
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
  bool direct = false;
  double* destination_virial = nullptr;
  const HalfScan* half = nullptr;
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
  const BlockWidths sizes =
      block_widths(pass.channels, pass.lmax, pass.widths.output_stride);
  const torch::Tensor& records = pass.records;
  TORCH_CHECK(records.device() == pass.descriptor.device() &&
                  records.scalar_type() == torch::kFloat32 &&
                  records.dim() == 2 && records.size(1) == sizes.record &&
                  records.is_contiguous(),
              pass.op,
              ": the records of the further blocks must be a contiguous "
              "float32 matrix of ",
              sizes.record, " columns on the device of the graph, got ",
              records.sizes());
  const long block_count = records.size(0);
  const long node_count = pass.node_count;
  const long owned = pass.halo.owned;
  const long run = pass.run;
  const long state_width = pass.widths.moment_width + 2;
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

  // Retain intermediate invariants for the map pullback only while the
  // complete checkpoint fits in L2. Larger frames recompute them per run.
  const long stride = pass.widths.output_stride;
  const bool save =
      gradients && owned &&
      owned <= at::cuda::getCurrentDeviceProperties()->l2CacheSize /
                   long(sizeof(float)) / stride / block_count;
  auto saved =
      save ? torch::empty({block_count, owned, stride}, f32) : torch::Tensor();
  const auto checkpoint = [&](long block, long begin) {
    return saved.data_ptr<float>() + (block * owned + begin) * stride;
  };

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
    block.state_width = static_cast<int>(state_width);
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
    if (save) {
      first.descriptor = checkpoint(0, begin);
    }
    if (pass.half) {
      (*pass.half)(first, stream);
      dispatch_first_stage(channels, FirstStage::Readout, first, stream);
    } else {
      dispatch(channels, false, first, stream);
    }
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
      if (last) {
        pass.head.readout.attach(edges);
      } else if (save) {
        edges.descriptor = checkpoint(b + 1, begin);
      }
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
      block.destination_virial = pass.destination_virial;
      scans.run(BlockStage::Backward, block, b, begin, cotangents[b % 2],
                launch);

      // The invariants of the block before, which the node maps of the
      // block read, then their cotangent.
      edges.state_out = rows(input, begin);
      edges.divisors = rows(divisors, begin);
      if (save) {
        edges.descriptor = checkpoint(b, begin);
      } else {
        dispatch_first_stage(channels, FirstStage::Readout, edges, stream);
      }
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
      if (pass.half) {
        (*pass.half)(first, stream);
      } else {
        dispatch_first_stage(channels, FirstStage::EdgeBackward, first, stream);
      }
    }
  }

  return block_virial;
}

}  // namespace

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
// Nothing is recomputed: the fitting seed is the ownership mask, known up
// front.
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
    std::optional<std::vector<torch::Tensor>> split_tensors,
    int64_t products,
    std::optional<torch::Tensor> packed_weights,
    std::optional<torch::Tensor> folded_readout,
    std::optional<torch::Tensor> packed_images,
    double image_scale,
    bool force_only) {
  check_fitting_products(products);
  check_split_tensors(split_tensors);
  const bool source_rows = deepmd::check_canonical_inputs(
      "dpa4c_canonical_compress_energy_force", edge_vec, source,
      destination_row_ptr, source_row_ptr, source_order, n_node, n_local,
      atype);
  const c10::cuda::CUDAGuard device_guard(edge_vec.device());
  const long node_count = atype.size(0);
  TORCH_CHECK_INDEX(!node_count || bias_atom_e.numel(),
                    "dpa4c_canonical_compress_energy_force: empty atomic bias");
  const int channels = static_cast<int>(type_embedding.size(1));
  const bool has_spin = spin.dim() == 2;
  const Dimensions widths = profile_dimensions(
      channels, static_cast<int>(lmax), has_spin, output_inv_std.numel(),
      spin_type.dim() == 2 ? spin_type.size(0) : 0, type_embedding.size(0));
  const long frame_count = n_node.size(0);
  const FurtherBlocks further = further_blocks(
      "dpa4c_canonical_compress_energy_force", blocks, block_rcut, rcut);
  const long block_count = further.count();
  const HaloPlan halo =
      halo_plan("dpa4c_canonical_compress_energy_force", halo_send, halo_swaps,
                communicator, node_count, frame_count, block_count, n_local);
  const long owned = halo.owned;
  TORCH_CHECK(!force_only || packed_images,
              "dpa4c: force_only requires reciprocal packed images");
  if (packed_images) {
    const auto& images = *packed_images;
    TORCH_CHECK(!source_rows && !has_spin && !block_count && frame_count == 1 &&
                    !pair_table.numel() && !contact_edges.numel() &&
                    index_kind_of(source) == IndexKind::Bits32 &&
                    images.device() == edge_vec.device() &&
                    images.scalar_type() == torch::kInt32 &&
                    images.dim() == 2 && images.size(1) == 4 &&
                    images.size(0) >= node_count && images.is_contiguous() &&
                    reinterpret_cast<std::uintptr_t>(images.data_ptr()) %
                            alignof(uint4) ==
                        0 &&
                    std::isnormal(float(image_scale)) && image_scale > 0.0,
                "dpa4c: packed images require contiguous int32 [images,4], "
                "positive scale and one reciprocal single-block frame without "
                "source CSR, spin, pair potential or contact clamp");
    const auto owners = images.select(1, 3);
    const auto ids = source.view(torch::kInt32);
    at::_assert_async(((owners >= 0) & (owners < node_count)).all() &
                          ((ids >= 0) & (ids < images.size(0))).all(),
                      "dpa4c: packed source or owner outside its row extent");
  }
  const auto f32 = edge_vec.options().dtype(torch::kFloat32);
  const auto f64 = edge_vec.options().dtype(torch::kFloat64);
  const auto i64 = edge_vec.options().dtype(torch::kInt64);
  auto edge_vec_float = edge_vec.to(torch::kFloat32).contiguous();
  const auto stream = at::cuda::getCurrentCUDAStream();

  // Every output receives its own allocation, so that no two of the seven
  // unannotated results share storage.
  auto* direct = deepmd::DirectEdges::Binding::lookup(source.data_ptr());
  auto* sink = direct ? direct->writeback : nullptr;
  const auto* work = sink ? &sink->workspace : nullptr;
  if (direct) {
    TORCH_CHECK(!packed_images && work && work->force && work->words &&
                    work->seed && direct->row_ptr && direct->packed_images &&
                    !source_rows && !has_spin && frame_count == 1 &&
                    index_kind_of(source) == IndexKind::Bits32 &&
                    direct->storage >= source.numel() &&
                    work->type_count <=
                        std::min(type_embedding.size(0), bias_atom_e.numel()),
                "dpa4c: incompatible packed canonical buffers");
    direct->used = true;
    if (direct->parameters && !*direct->parameters) {
      *direct->parameters = std::make_shared<Parameters>();
    }
  }
  auto* parameters =
      direct && direct->parameters ? direct->parameters->get() : nullptr;
  torch::Tensor energy, virial;
  auto atom_energy = torch::empty({node_count, 1}, f64);
  // A packed caller consumes the writeback buffers. Its program still
  // declares force and mask outputs with the full node shape.
  auto force = work ? torch::empty({}, f64).expand({node_count, 3})
                    : torch::empty({node_count, 3}, f64);
  // A pointer-output caller that omits the atomic tally never reads this
  // result. Preserve its declared dimensions without a dense zero buffer.
  const auto tally = frame_tally(n_local, source_rows);
  const bool gradients = Extent::forces(tally);
  TORCH_CHECK(!packed_images || gradients,
              "dpa4c: reciprocal packed images require force evaluation");
  const bool atom_virial = tally == Extent::Tally::Atomic;
  auto atom_virial_output =
      (atom_virial || sink) ? torch::empty({node_count, 3, 3}, f32)
                            : torch::zeros({}, f32).expand({node_count, 3, 3});
  auto force_mag =
      has_spin ? torch::empty({node_count, 3}, f64) : torch::empty({0}, f32);
  const auto i32 = edge_vec.options().dtype(torch::kInt32);
  auto mask = work ? torch::empty({}, i32).expand({node_count})
                   : torch::empty({node_count}, i32);

  // With further blocks the runs cover the owned rows alone, and every node
  // backward adds its on-site magnetic gradient, so the node buffers the
  // epilogue reads start cleared.
  const bool clear_rows = block_count > 0 || (!sink && owned < node_count);
  auto raw_energy = sink ? atom_energy.view({node_count})
                         : node_buffer(clear_rows, {node_count}, f64);
  auto seed = work ? torch::from_blob(work->seed, {node_count}, f64)
                   : torch::empty({node_count}, f64);
  auto node_type = sink ? atype : torch::empty({node_count}, i64);
  const auto reverse_rows = gradients ? node_count : 0;
  auto force_fixed =
      work ? torch::from_blob(work->force, {node_count, kForceWords}, i64)
           : torch::empty({reverse_rows, kForceWords}, i64);
  auto node_virial = sink ? atom_virial_output.view({node_count, 9})
                          : node_buffer(clear_rows, {reverse_rows, 9}, f32);
  if (sink && clear_rows) {
    raw_energy.zero_();
    node_virial.zero_();
  }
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
  const int blocks_of_epilogue = epilogue_blocks(sink ? owned : node_count);
  auto words =
      work ? torch::Tensor()
           : torch::zeros(
                 {static_cast<long>(sizeof(EvaluationWords) / sizeof(int))},
                 i32);
  auto* evaluation_words =
      work ? work->words
           : reinterpret_cast<EvaluationWords*>(words.data_ptr<int>());
  if (node_count == 0) {
    energy = torch::zeros({frame_count, 1}, f64);
    virial = torch::zeros({frame_count, 3, 3}, f64);
    return {energy,    atom_energy, force, virial, atom_virial_output,
            force_mag, mask};
  }
  const torch::Tensor frame_row_ptr =
      frame_count > 1 ? frame_row_pointer(n_node) : torch::Tensor();
  if (!work) {
    energy_force_prologue_kernel<<<blocks_of_epilogue, kEpilogueThreads, 0,
                                   stream>>>(
        node_count, frame_count, n_local.data_ptr<long>(),
        frame_count > 1 ? frame_row_ptr.data_ptr<long>() : nullptr,
        atype.data_ptr<long>(), node_type.data_ptr<long>(),
        seed.data_ptr<double>(), mask.data_ptr<int>(), nullptr,
        reinterpret_cast<unsigned long long*>(force_fixed.data_ptr<int64_t>()),
        has_spin ? reinterpret_cast<unsigned long long*>(
                       spin_fixed.data_ptr<int64_t>())
                 : nullptr,
        evaluation_words);
    DPA4C_CHECK_LAUNCH("dpa4c energy-force prologue");
  }

  const auto wt = take_transposed_weights(ws, bs.size());
  const auto plan = fitting_layer_plan(ws, act);
  TORCH_CHECK(plan.n_layer > 0 && ws[0].size(0) == widths.output_width,
              "dpa4c_canonical_compress_energy_force: first fitting weight "
              "does not match the descriptor width");
  const long run = tile > 0 ? std::max<long>(1, std::min<long>(tile, owned))
                            : std::max<long>(1, owned);
  auto* cached =
      parameters && !wt && !products ? &parameters->transpose : nullptr;
  FittingNetwork fitting{plan,
                         ws,
                         cached ? *cached : wt,
                         bs,
                         resnets,
                         w_head,
                         b_head,
                         bias_atom_e,
                         act,
                         products,
                         std::move(packed_weights)};
  const auto width = plan.width_max;
  const auto original_first = ws.front();
  auto folded = folded_readout.value_or(torch::Tensor());
  const deepmd_dpa4c::ReadoutLayout layout{
      widths.output_width - channels, width, type_embedding.size(0),
      widths.degree_one, deepmd_dpa4c::degree_two_width(channels)};
  // Older programs supply only the original weights. Rebuild their frozen
  // projection once per program and charge state, before stream capture.
  if (parameters && products && !fitting.packed_weights && !folded.defined()) {
    const bool uniform =
        std::all_of(ws.begin() + 1, ws.end(), [&](const auto& w) {
          return w.size(0) == plan.hidden_width() && w.size(1) == width;
        });
    if (uniform && width % 16 == 0 &&
        output_mean.numel() == original_first.size(0) &&
        !(resnets.front() && original_first.size(0) == width)) {
      const auto& projection = direct_constant(parameters->readout, [&] {
        return deepmd_dpa4c::fold_readout(readout_matrices, output_mean,
                                          output_inv_std, type_embedding,
                                          original_first, bs.front());
      });
      if (projection.numel()) {
        folded = projection;
      }
    }
    const auto& packed = direct_constant(parameters->packed, [&] {
      auto weights = ws;
      if (folded.defined()) {
        weights.front() = layout.weight(folded);
      }
      return fitting_split(plan, weights, products, std::nullopt, 0,
                           plan.gated())
          .weights;
    });
    if (packed.defined()) {
      fitting.packed_weights = packed;
    }
  }
  FittingSplit prepared_split;
  TerminalReadout readout;
  dpa4c_fused_node::LaunchPlan node_plan;
  bool node_fused = false;
  if (folded.defined()) {
    TORCH_CHECK(
        products && !has_spin && !resnets.empty() &&
            !(resnets.front() && ws.front().size(0) == width) &&
            folded.dim() == 1 && folded.device() == edge_vec.device() &&
            folded.scalar_type() == torch::kFloat32 && folded.is_contiguous() &&
            (folded.numel() == layout.size() ||
             (layout.c1 == layout.c2 && folded.numel() == layout.vector())),
        "dpa4c: incompatible frozen readout");
    const bool fits = gradients && !block_count && run <= INT_MAX - 32 &&
                      dpa4c_fused_node::fits(
                          channels, lmax, width, plan.n_layer, products, act,
                          *at::cuda::getCurrentDeviceProperties(), node_plan);
    ws.front() = layout.weight(folded);
    prepared_split = fitting_split(plan, ws, products, fitting.packed_weights,
                                   fits ? 0 : run, plan.gated());
    TORCH_CHECK(prepared_split.weights.defined(),
                "dpa4c: cannot execute the requested folded fitting");
    const auto* params = folded.data_ptr<float>();
    prepared_split.first_bias = params + layout.bias();
    readout.gain = params + layout.gain();
    readout.tensor = params + layout.tensor();
    if (folded.numel() == layout.size()) {
      readout.vector = params + layout.vector();
    }
    node_fused = fits && !prepared_split.row_major();
    // The reduced width may equal H, but no new residual is implied.
    resnets.front() = 0;
  }
  const FittingRuns runs(stream, fitting, run, owned, std::move(fitting_routes),
                         f32,
                         gradients ? Derivative::Immediate : Derivative::None,
                         std::move(prepared_split));
  // Only a fused FP32 pullback materializes a missing archive transpose.
  if (cached && runs.transpose().defined()) {
    direct_constant(*cached, [&] { return runs.transpose(); });
  }
  const long folded_width = readout.gain ? layout.rows : 0;
  auto descriptor =
      torch::empty({run, node_fused ? 2 : widths.output_stride}, f32);
  auto state = torch::empty({run, widths.state_stride}, f32);

  auto empty_index = torch::empty({0}, source.options());
  auto empty_mask = torch::empty({0}, edge_vec.options().dtype(torch::kBool));
  const Payload payload{source,
                        empty_mask,
                        empty_index,
                        destination_row_ptr,
                        node_type,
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
  // The launch bundle of the first block over the run of ``count`` owned rows
  // from ``begin``, into the run buffers.
  const auto first_arguments = [&](long begin, long count) {
    Arguments args =
        first_block_run(payload, edge_vec_float, channels, widths, owned, begin,
                        count, descriptor.data_ptr<float>(),
                        state.data_ptr<float>(), evaluation_words);
    if (direct) {
      // The exported model receives an empty graph with a short view of
      // source. The real image rows use global offsets, even in tiled runs.
      args.edge_count = direct->storage;
      args.edge_index = direct->source;
      args.destination_row_ptr = direct->row_ptr + begin;
      args.edge_vec = nullptr;
      args.prefetch_bonds = false;
      args.cutoff_squared = static_cast<float>(direct->cutoff2);
      args.packed_images = direct->packed_images;
      args.length_scale = direct->length_scale;
    }
    if (packed_images) {
      args.edge_vec = nullptr;
      args.prefetch_bonds = false;
      args.cutoff_squared = static_cast<float>(rcut * rcut);
      args.packed_images = packed_images->data_ptr<std::int32_t>();
      args.length_scale = static_cast<float>(image_scale);
    }
    return args;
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
    if (pair_table.numel() != 0) {
      attach_pair_term(arguments, pair_table, edge_vec.device(),
                       seed.data_ptr<double>() + begin,
                       raw_energy.data_ptr<double>() + begin);
    }
  };

  const EnergyFitting energy_fitting{
      runs,
      stream,
      widths,
      node_type.data_ptr<long>(),
      gradients ? seed.data_ptr<double>() : nullptr,
      raw_energy.data_ptr<double>(),
      folded_width};
  HalfScan half;
  const bool modes = pair_mixing.numel() != 0;
  // A single species shares one mode projection across every bond of a
  // row. With several ordered type pairs, use the directed type slots.
  const auto* species = Extent::species(n_local.data_ptr());
  const bool shared_modes = modes && species && species->types.size() == 1;
  if (owned && (packed_images ||
                (direct && direct->reciprocal && !pair_table.numel() &&
                 !contact_edges.numel() &&
                 (modes ? shared_modes && products : !basis_table.numel())))) {
    half.prepare(channels, lmax, modes, block_count && run < owned ? 0 : run,
                 i32);
    half.force_only =
        half && !block_count && (force_only || (sink && sink->force_only));
    TORCH_CHECK(!packed_images || (half && gradients),
                "dpa4c: unsupported reciprocal scan profile");
    if (parameters && half && !modes && runs.split().weights.defined()) {
      const auto args = first_arguments(0, std::min(owned, run));
      auto prepare = [&] { return hermite_suffix(table, pair_film, args); };
      half.use_table(direct_constant(parameters->radial, prepare),
                     args.interval_count);
    }
  }
  auto* pair = atom_virial
                   ? deepmd::PairVirial::Binding::lookup(edge_vec.data_ptr())
                   : nullptr;
  torch::Tensor pair_output;
  if (pair) {
    pair_output = torch::from_blob(pair->output, {node_count, 9}, f64);
    if (block_count) {
      pair_output.zero_();
    }
  }
  torch::Tensor block_virial;
  if (block_count > 0) {
    const EdgeGraph graph{destination_row_ptr, source, edge_vec_float};
    const BlockHead head{energy_fitting, nullptr, gradients, readout};
    const BlockPass pass{
        "dpa4c_canonical_compress_energy_force",
        further.records,
        rcut,
        further.cutoffs,
        graph,
        halo,
        channels,
        static_cast<int>(lmax),
        has_spin,
        widths,
        node_count,
        run,
        head,
        descriptor,
        state,
        spin_gradient,
        reinterpret_cast<unsigned long long*>(force_fixed.data_ptr<int64_t>()),
        stream,
        direct != nullptr,
        pair ? pair->output : nullptr,
        half ? &half : nullptr};
    block_virial = evaluate_further_blocks(pass, first_arguments, attach_force);
  } else {
    const FittingSplit& split = runs.split();
    const bool packed = half.packed();
    auto adjoint = packed || node_fused ? torch::empty_like(state) : state;
    for (long begin = 0; begin < owned; begin += run) {
      const long count = std::min(run, owned - begin);
      Arguments arguments = first_arguments(begin, count);
      RECORD_USER_SCOPE_WITH_INPUTS(
          "deepmd::canonical_local_run",
          c10::ArrayRef<c10::IValue>({arguments.node_count}));
      arguments.defer_readout = node_fused;
      if (!node_fused) {
        readout.attach(arguments);
      }
      arguments.paired_adjoint = packed;
      if (half) {
        half(arguments, stream);
        if (!node_fused) {
          dispatch_first_stage(channels, FirstStage::Readout, arguments,
                               stream);
        }
      } else {
        dispatch(channels, false, arguments, stream);
      }

      const bool skip_energy = node_fused && half.force_only;
      const FrameCheck check{
          &evaluation_words->bad_force,
          skip_energy ? nullptr : raw_energy.data_ptr<double>() + begin,
          seed.data_ptr<double>() + begin};
      if (node_fused) {
        dpa4c_fused_node::Launch fused(arguments);
        fused.sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
        fused.vector_probe = readout.vector;
        fused.tensor_probe = readout.tensor;
        fused.gain = readout.gain;
        fused.unscaled_weight = original_first.data_ptr<float>();
        fused.unscaled_bias =
            bs.front().numel() ? bs.front().data_ptr<float>() : nullptr;
        fused.layers = plan.n_layer;
        fused.width = width;
        fused.act = act;
        for (int l = 0; l < plan.n_layer; ++l) {
          const float* bias = bs[l].numel() ? bs[l].data_ptr<float>() : nullptr;
          fused.w[l] = ws[l].data_ptr<float>();
          fused.b[l] = l ? bias : split.first_bias;
          fused.dt[l] =
              bs[l].dim() == 2 && bs[l].size(0) == 2 ? bias + width : nullptr;
          fused.residual[l] = l && resnets[l];
        }
        fused.w_head = w_head.data_ptr<float>();
        fused.b_head = b_head.numel() ? b_head.data_ptr<float>() : nullptr;
        fused.atom_bias = bias_atom_e.data_ptr<double>();
        fused.ntypes = std::min(bias_atom_e.numel(), type_embedding.size(0));
        fused.packed =
            reinterpret_cast<const __half*>(split.weights.data_ptr<at::Half>());
        fused.products = static_cast<int>(products);
        fused.atom_energy = raw_energy.data_ptr<double>() + begin;
        fused.dmom = adjoint.data_ptr<float>();
        fused.paired_adjoint = packed ? fused.dmom : nullptr;
        fused.seed = seed.data_ptr<double>() + begin;
        fused.bad_force = skip_energy ? check.bad_force : nullptr;
        C10_CUDA_CHECK(dpa4c_fused_node::launch(fused, node_plan, stream));
      } else {
        energy_fitting(begin, count, arguments.descriptor,
                       arguments.descriptor);
        if (!gradients) {
          continue;
        }
      }
      arguments.descriptor_gradient = descriptor.data_ptr<float>();
      arguments.state = state.data_ptr<float>();
      arguments.moment_gradient = adjoint.data_ptr<float>();
      attach_force(arguments, begin, count);
      if (half) {
        if (!node_fused) {
          dispatch_first_stage(channels, FirstStage::NodeBackward, arguments,
                               stream);
        }
        half(arguments, stream, check);
      } else if (node_fused) {
        dispatch_first_stage(channels, FirstStage::EdgeBackward, arguments,
                             stream);
      } else {
        dispatch(channels, true, arguments, stream);
      }
    }
  }

  if (sink) {
    energy = torch::empty({frame_count, 1}, f64);
    virial = torch::empty({frame_count, 3, 3}, f64);
  }
  if (sink && sink->force_only) {
    const auto* fixed =
        reinterpret_cast<const unsigned long long*>(work->force);
    if (!half.force_only) {
      check_direct_force<<<blocks_of_epilogue, kForceOnlyThreads, 0, stream>>>(
          owned, n_node.data_ptr<long>(), fixed, raw_energy.data_ptr<double>(),
          evaluation_words, sink->buffers);
      DPA4C_CHECK_LAUNCH("dpa4c direct force check");
    }
    force_only_epilogue_kernel<<<3 * blocks_of_epilogue, kForceOnlyThreads, 0,
                                 stream>>>(
        owned, n_node.data_ptr<long>(), fixed, evaluation_words, sink->buffers);
    DPA4C_CHECK_LAUNCH("dpa4c direct force epilogue");
    sink->written = sink->force_only_launched = true;
    return {energy,    atom_energy, force, virial, atom_virial_output,
            force_mag, mask};
  }

  if (force_only) {
    // Preserve the seven-output ABI without reading skipped energy or virial
    // rows.
    const auto xyz = force_fixed.narrow(1, 0, 3);
    force.copy_(xyz);
    force.mul_(1.0 / deepmd_dpa4c::kForceFixedScale);
    const auto flag = offsetof(EvaluationWords, bad_force) / sizeof(int);
    force.masked_fill_(words.narrow(0, flag, 1).ne(0), NAN);
    atom_energy.zero_();
    return {torch::zeros({1, 1}, f64),
            atom_energy,
            force,
            torch::zeros({1, 3, 3}, f64),
            atom_virial_output,
            force_mag,
            mask};
  }

  if (!gradients) {
    add_pair_energy(payload, edge_vec_float, pair_table, mask, raw_energy,
                    owned, stream);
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
  if (pair) {
    if (block_count) {
      pair_output.add_(node_virial);
    } else {
      pair_output.copy_(node_virial);
    }
  }
  if (sink) {
    auto partial = torch::empty({blocks_of_epilogue, kEpilogueTotals}, f64);
    constexpr int threads =
        kWritebackThreads + kEpilogueThreads * kEpilogueTotals;
    energy_force_epilogue_kernel<float, kEpilogueTotals, true>
        <<<blocks_of_epilogue, threads, 0, stream>>>(
            owned, n_node.data_ptr<long>(),
            reinterpret_cast<const unsigned long long*>(work->force), nullptr,
            nullptr, nullptr, seed.data_ptr<double>(),
            node_virial.data_ptr<float>(), {}, nullptr, nullptr,
            atom_energy.data_ptr<double>(), partial.data_ptr<double>(),
            evaluation_words, energy.data_ptr<double>(),
            virial.data_ptr<double>(), sink->buffers);
    DPA4C_CHECK_LAUNCH("dpa4c direct epilogue");
    sink->written = true;
    return {energy,    atom_energy, force, virial, atom_virial_output,
            force_mag, mask};
  }
  finish_energy_force(stream, node_count, blocks_of_epilogue, step,
                      has_spin ? &spin_terms : nullptr,
                      atom_virial ? &source_terms : nullptr, nullptr, energy,
                      atom_energy, force, virial, atom_virial_output);
  if (pair) {
    // LAMMPS scales the sum by one half for stress/atom.
    pair_output.add_(atom_virial_output.view({node_count, 9}));
    pair->written = true;
  }
  if (block_virial.defined() && atom_virial) {
    atom_virial_output.add_(block_virial.reshape({node_count, 3, 3}));
  }
  return {energy,    atom_energy, force, virial, atom_virial_output,
          force_mag, mask};
}

namespace {

using Tensor = torch::Tensor;
using Routes = std::optional<std::vector<int64_t>>;

// The field geometry and local fitting routes follow the projection
// weights in the operator schema.
struct FieldInputs {
  Tensor coord, total_charge;
  std::optional<Tensor> box;
  Tensor coefficient, communicator;
  int64_t kernel, channel;
  double prefactor;
  int64_t order;
  double spacing;
  Routes fitting_routes;
};

struct ChargeInputs {
  lr::ChargeHead weights;
  FieldInputs field;
  Routes routes;
};

// All owned projections precede one field solve. The energy fitting and
// the field projection share one descriptor pullback.
template <class Head, class... Parameters>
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
                     Parameters... parameters,
                     std::optional<torch::Tensor> blocks,
                     std::optional<torch::Tensor> halo_send,
                     std::optional<torch::Tensor> halo_swaps,
                     std::optional<std::vector<double>> block_rcut,
                     std::optional<torch::Tensor> pair_table,
                     std::optional<std::vector<torch::Tensor>> split_tensors) {
  check_split_tensors(split_tensors);
  constexpr const char* kOp =
      "dpa4c_canonical_compress_long_range_energy_force";
  Head projection{std::move(parameters)...};
  auto& field = projection.field;
  const auto& coord = field.coord;
  const auto& communicator = field.communicator;
  const bool source_rows = deepmd::check_canonical_inputs(
      kOp, edge_vec, source, destination_row_ptr, source_row_ptr, source_order,
      n_node, n_local, atype);
  const c10::cuda::CUDAGuard device_guard(edge_vec.device());
  TORCH_CHECK(spin.dim() != 2, kOp,
              ": a descriptor with a spin condition is not supported");
  const long node_count = atype.size(0);
  TORCH_CHECK(coord.is_cuda() && coord.device() == edge_vec.device() &&
                  coord.dim() == 2 && coord.size(0) == node_count &&
                  coord.size(1) == 3 && coord.scalar_type() == torch::kFloat64,
              kOp,
              ": coord must be a float64 tensor of shape (N, 3) on the device "
              "of edge_vec");
  const int channels = static_cast<int>(type_embedding.size(1));
  const Dimensions widths = profile_dimensions(channels, static_cast<int>(lmax),
                                               /*has_spin=*/false);
  const long frame_count = n_node.size(0);
  const FurtherBlocks further = further_blocks(kOp, blocks, block_rcut, rcut);
  const long block_count = further.count();
  // The halo exchange of the further blocks travels on the communicator of
  // the long range.
  const HaloPlan halo = halo_plan(
      kOp, halo_send, halo_swaps,
      halo_send.has_value() ? std::optional<torch::Tensor>(communicator)
                            : std::nullopt,
      node_count, frame_count, block_count, n_local);
  // A partition used only for force return has no incoming feature
  // packets. Its prepared domain still identifies the owned prefix.
  const long local = deepmd::long_range::domain_rows(communicator);
  const long owned = local < 0 ? halo.owned : local;
  TORCH_CHECK(owned <= node_count && (!block_count || owned == halo.owned),
              "Inconsistent long-range ownership and border plan");
  const auto f32 = edge_vec.options().dtype(torch::kFloat32);
  const auto f64 = edge_vec.options().dtype(torch::kFloat64);
  const auto i64 = edge_vec.options().dtype(torch::kInt64);
  auto edge_vec_float = edge_vec.to(torch::kFloat32).contiguous();
  const auto stream = at::cuda::getCurrentCUDAStream();

  // Every output receives its own allocation, so that no two of the six
  // unannotated results share storage.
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
  auto mask =
      torch::empty({node_count}, edge_vec.options().dtype(torch::kInt32));

  const bool clear_rows = block_count > 0 || owned < node_count;
  auto raw_energy = node_buffer(clear_rows, {node_count}, f64);
  auto seed = torch::empty({node_count}, f64);
  auto charged = torch::empty({node_count}, f32.dtype(torch::kBool));
  auto node_type = torch::empty({node_count}, i64);
  const auto reverse_rows = gradients ? node_count : 0;
  auto force_fixed = torch::empty({reverse_rows, kForceWords}, i64);
  auto node_virial = node_buffer(clear_rows, {reverse_rows, 9}, f32);
  auto edge_gradient =
      atom_virial ? torch::empty_like(edge_vec_float) : torch::Tensor();
  if (atom_virial && !owned) {
    edge_gradient.zero_();
  }
  const int epilogue = epilogue_blocks(node_count);
  auto words =
      torch::zeros({static_cast<long>(sizeof(EvaluationWords) / sizeof(int))},
                   edge_vec.options().dtype(torch::kInt32));
  auto* evaluation_words =
      reinterpret_cast<EvaluationWords*>(words.data_ptr<int>());
  const torch::Tensor frame_row_ptr =
      frame_count > 1 ? frame_row_pointer(n_node) : torch::Tensor();
  auto& charge_bias = projection.weights.bias;
  TORCH_CHECK(
      charge_bias.dim() == 1 && charge_bias.size(0) == bias_atom_e.size(0), kOp,
      ": the charge network must have one bias per type");
  if (node_count) {
    energy_force_prologue_kernel<<<epilogue, kEpilogueThreads, 0, stream>>>(
        node_count, frame_count, n_local.data_ptr<long>(),
        frame_count > 1 ? frame_row_ptr.data_ptr<long>() : nullptr,
        atype.data_ptr<long>(), node_type.data_ptr<long>(),
        seed.data_ptr<double>(), mask.data_ptr<int>(), charged.data_ptr<bool>(),
        reinterpret_cast<unsigned long long*>(force_fixed.data_ptr<int64_t>()),
        nullptr, evaluation_words);
    DPA4C_CHECK_LAUNCH("dpa4c long-range energy-force prologue");
  }

  const auto wt = take_transposed_weights(ws, bs.size());
  const FittingLayerPlan plan = fitting_layer_plan(ws);
  TORCH_CHECK(plan.n_layer > 0 && ws[0].size(0) == widths.output_width, kOp,
              ": energy fitting input must match the descriptor width");

  // The descriptor and the moment state of the owners or, with
  // further blocks, which keep their moments themselves, the moment gradient
  // of a run.
  const long run = tile > 0 ? std::max<long>(1, std::min<long>(tile, owned))
                            : std::max<long>(1, owned);
  const long width = widths.output_width;
  const long stride = widths.output_stride;
  auto descriptor = torch::empty({owned, stride}, f32);
  auto state =
      torch::empty({block_count > 0 ? run : owned, widths.state_stride}, f32);
  auto empty_index = torch::empty({0}, source.options());
  auto empty_mask = torch::empty({0}, edge_vec.options().dtype(torch::kBool));
  const Payload payload{source,
                        empty_mask,
                        empty_index,
                        destination_row_ptr,
                        node_type,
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

  const FittingNetwork fitting{plan,   ws,     wt,          bs, resnets,
                               w_head, b_head, bias_atom_e, act};
  const FittingRuns runs(stream, fitting, run, owned,
                         std::move(field.fitting_routes), f32,
                         gradients ? Derivative::Immediate : Derivative::None);
  const EnergyFitting energy_fitting{
      runs,
      stream,
      widths,
      node_type.data_ptr<long>(),
      gradients ? seed.data_ptr<double>() : nullptr,
      raw_energy.data_ptr<double>()};

  const lr::FrameInputs frame{owned,        node_type, charged,       coord,
                              field.box,    n_node,    frame_row_ptr, n_local,
                              communicator, stream,    tally};
  const lr::DescriptorLayout layout{width, stride, run};
  const lr::ChargeInteraction interaction{
      field.total_charge, field.coefficient, field.kernel,   field.channel,
      field.order,        field.spacing,     field.prefactor};
  lr::InteractionTerms terms;
  const auto finish_head = [&] {
    const auto apply = [&](const lr::FeatureReadout& response) {
      ReadoutTiles(&response, owned, run, gradients)
          .evaluate_frame(energy_fitting, descriptor.data_ptr<float>(), stride);
    };
    projection.weights.evaluate(frame, layout, interaction, terms,
                                std::move(projection.routes), apply);
  };

  torch::Tensor block_virial;
  if (block_count > 0) {
    const auto first_arguments = [&](long begin, long count) {
      return first_block_run(payload, edge_vec_float, channels, widths, owned,
                             begin, count,
                             descriptor.data_ptr<float>() + begin * stride,
                             state.data_ptr<float>(), evaluation_words);
    };
    const auto attach_force = [&](Arguments& arguments, long begin,
                                  long count) {
      arguments.force = reinterpret_cast<unsigned long long*>(
          force_fixed.data_ptr<int64_t>());
      arguments.node_virial = node_virial.data_ptr<float>() + begin * 9;
      arguments.edge_gradient =
          atom_virial ? edge_gradient.data_ptr<float>() : nullptr;
      arguments.clear_padding = begin + count == owned;
      if (pair_table.has_value() && pair_table->numel() != 0) {
        attach_pair_term(arguments, *pair_table, edge_vec.device(),
                         seed.data_ptr<double>() + begin,
                         raw_energy.data_ptr<double>() + begin);
      }
    };
    const EdgeGraph graph{destination_row_ptr, source, edge_vec_float};
    const BlockHead head{energy_fitting, finish_head, gradients};
    const torch::Tensor no_spin_gradient;
    const BlockPass pass{
        kOp,
        further.records,
        rcut,
        further.cutoffs,
        graph,
        halo,
        channels,
        static_cast<int>(lmax),
        /*has_spin=*/false,
        widths,
        node_count,
        run,
        head,
        descriptor,
        state,
        no_spin_gradient,
        reinterpret_cast<unsigned long long*>(force_fixed.data_ptr<int64_t>()),
        stream};
    block_virial = evaluate_further_blocks(pass, first_arguments, attach_force);
  } else if (!owned) {
    finish_head();
  } else {
    Arguments arguments =
        first_block_run(payload, edge_vec_float, channels, widths, owned, 0,
                        owned, descriptor.data_ptr<float>(),
                        state.data_ptr<float>(), evaluation_words);
    dispatch(channels, false, arguments, stream);

    finish_head();

    if (gradients) {
      arguments.descriptor_gradient = descriptor.data_ptr<float>();
      arguments.state = state.data_ptr<float>();
      arguments.moment_gradient = state.data_ptr<float>();
      arguments.force = reinterpret_cast<unsigned long long*>(
          force_fixed.data_ptr<int64_t>());
      arguments.node_virial = node_virial.data_ptr<float>();
      arguments.edge_gradient =
          atom_virial ? edge_gradient.data_ptr<float>() : nullptr;
      arguments.clear_padding = true;
      if (pair_table.has_value() && pair_table->numel() != 0) {
        attach_pair_term(arguments, *pair_table, edge_vec.device(),
                         seed.data_ptr<double>(),
                         raw_energy.data_ptr<double>());
      }
      dispatch(channels, true, arguments, stream);
    }
  }

  // An empty rank still participates in the field and border exchanges.
  if (node_count == 0) {
    energy = torch::zeros({frame_count, 1}, f64);
    virial = torch::zeros({frame_count, 3, 3}, f64);
    return {energy, atom_energy, force, virial, atom_virial_output, mask};
  }

  if (!gradients && pair_table) {
    add_pair_energy(payload, edge_vec_float, *pair_table, mask, raw_energy,
                    owned, stream);
  }

  // The further blocks attribute the virial of every edge to the node that
  // emits it, its source, which is how the per-atom virial attributes it, so
  // the frame virial and the per-atom virial take it as it is.
  if (block_virial.defined()) {
    node_virial.add_(block_virial);
  }
  const EpilogueInputs step{n_node, frame_row_ptr, force_fixed,     raw_energy,
                            seed,   node_virial,   evaluation_words};
  const SourceVirialTerms source_terms{edge_gradient, edge_vec_float,
                                       source_row_ptr, source_order};
  finish_energy_force(stream, node_count, epilogue, step, nullptr,
                      atom_virial ? &source_terms : nullptr, &terms, energy,
                      atom_energy, force, virial, atom_virial_output);
  if (block_virial.defined() && atom_virial) {
    atom_virial_output.add_(block_virial.reshape({node_count, 3, 3}));
  }
  return {energy, atom_energy, force, virial, atom_virial_output, mask};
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
               &dpa4c_canonical_compress_backward);
  library.impl("dpa4c_canonical_compress_backward_inplace", torch::kCUDA,
               &dpa4c_canonical_compress_backward_inplace);
  library.impl("dpa4c_canonical_compress_energy_force", torch::kCUDA,
               &dpa4c_canonical_compress_energy_force);
  library.impl(
      "dpa4c_canonical_compress_long_range_energy_force", torch::kCUDA,
      &coupled_energy_force<ChargeInputs, std::vector<Tensor>,
                            std::vector<Tensor>, std::vector<int64_t>, Tensor,
                            Tensor, Tensor, int64_t, Tensor, Tensor,
                            std::optional<Tensor>, Tensor, Tensor, int64_t,
                            int64_t, double, int64_t, double, Routes, Routes>);
}

}  // namespace
