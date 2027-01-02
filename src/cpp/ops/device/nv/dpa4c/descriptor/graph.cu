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

#include "device/nv/dispatch/device_profile.h"
#include "device/nv/dpa4c/attention/blocks.h"
#include "device/nv/dpa4c/attention/launch.h"
#include "device/nv/dpa4c/first/launch.h"
#include "device/nv/dpa4c/frames/energy_force.h"
#include "device/nv/dpa4c/frames/results.h"
#include "device/nv/graph/frames/frame.h"
#include "device/nv/graph/observables/pair_energy.h"
#include "device/nv/long_range/readout/charge_readout.h"
#include "device/nv/registration/operators.h"
#include "dpa4c/payload.h"
#include "exchange/border_exchange.h"
#include "graph.cuh"
#include "graph/node_type_summary.h"
#include "graph/pair_potential.h"
#include "graph/source_index.h"

#ifndef DEEPMD_ENABLE_DPA4_ALL_SHAPES
#define DEEPMD_ENABLE_DPA4_ALL_SHAPES 0
#endif

namespace deepmd_dpa4c {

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

void register_cuda_dpa4c(torch::Library& definitions, torch::Library& cuda) {
  definitions.def("dpa4c_all_shapes_available() -> bool",
                  &dpa4c_all_shapes_available);
  definitions.def(
      "dpa4c_shape_compiled(int channels, int lmax, bool has_blocks, "
      "int spin_mode) -> bool",
      &dpa4c_shape_compiled);
  cuda.impl("dpa4c_graph_compress", &dpa4c_graph_compress);
  cuda.impl("dpa4c_graph_compress_backward", &dpa4c_graph_compress_backward);
  cuda.impl("dpa4c_canonical_compress", &dpa4c_canonical_compress);
  cuda.impl("dpa4c_canonical_compress_backward",
            &dpa4c_canonical_compress_backward<false>);
  cuda.impl("dpa4c_canonical_compress_backward_inplace",
            &dpa4c_canonical_compress_backward<true>);
  register_energy_force(cuda);
}

}  // namespace deepmd_dpa4c
