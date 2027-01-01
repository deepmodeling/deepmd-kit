// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Torch bindings of the compressed DPA4C descriptor on the CPU.
//
// This translation unit owns the width derivation, the one-time table
// re-layout, the instruction-set selection, the thread partition, and the
// operator registration. The arithmetic lives in the per-level kernels.

#include "graph_compress.h"

#include <torch/torch.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include "device/cpu/dispatch.h"
#include "device/cpu/graph/partition.h"
#include "dpa4c/payload.h"
#include "ops/registration.h"

namespace deepmd_dpa4c_cpu {

namespace {

using deepmd_cpu::Isa;
using deepmd_dpa4c::check_split_tensors;
using deepmd_dpa4c::Payload;

/// Pad the coefficient-major CPU tables to the selected ISA block width.
Layout make_layout(const GeometryLayout& geometry,
                   int modes,
                   int type_count,
                   int spline_count,
                   int block) {
  Layout layout{geometry};
  layout.modes = modes;
  layout.type_count = type_count;
  layout.table_width = geometry.channels + modes;
  layout.spline_count = spline_count;
  layout.state_stride = (layout.moment_width + 2 + 7) / 8 * 8;
  layout.block = block;
  layout.channel_blocks = (geometry.channels + block - 1) / block;
  layout.padded_channels = layout.channel_blocks * block;
  // The mode coefficients follow the channel blocks inside one interval. The
  // stride is rounded to a cache line so that every interval, not only the
  // first, starts aligned.
  layout.mode_offset = layout.padded_channels * 6;
  constexpr int kLine = 16;
  layout.spline_stride =
      (layout.mode_offset + 6 * modes + kLine - 1) / kLine * kLine;
  return layout;
}

/// Reorder each packed spline row into blocks of six coefficient vectors,
/// followed by the shared modes.
AlignedFloats prepare_spline(const float* table, const Layout& layout) {
  const int width = layout.table_width;
  const int block = layout.block;
  AlignedFloats spline(
      static_cast<size_t>(layout.spline_count) * layout.spline_stride, 0.0f);
  for (int64_t interval = 0; interval < layout.spline_count; ++interval) {
    const float* source = table + interval * 6 * width;
    float* target = spline.data() + interval * layout.spline_stride;
    for (int channel = 0; channel < layout.channels; ++channel) {
      const int group = channel / block;
      const int lane = channel % block;
      float* out = target + group * 6 * block + lane;
      for (int order = 0; order < 4; ++order) {
        out[order * block] = source[4 * channel + order];
      }
      out[4 * block] = source[4 * width + 2 * channel];
      out[5 * block] = source[4 * width + 2 * channel + 1];
    }
    float* modes = target + layout.mode_offset;
    for (int mode = 0; mode < layout.modes; ++mode) {
      const int channel = layout.channels + mode;
      for (int order = 0; order < 4; ++order) {
        modes[6 * mode + order] = source[4 * channel + order];
      }
      modes[6 * mode + 4] = source[4 * width + 2 * channel];
      modes[6 * mode + 5] = source[4 * width + 2 * channel + 1];
    }
  }

  return spline;
}

/// Split the ordered scale and shift planes.
AlignedFloats prepare_film(const float* pair_film, const Layout& layout) {
  const int padded = layout.padded_channels;
  const int64_t pairs =
      static_cast<int64_t>(layout.type_count) * layout.type_count;
  AlignedFloats film(static_cast<size_t>(pairs) * 2 * padded, 0.0f);
  for (int64_t pair = 0; pair < pairs; ++pair) {
    const float* source = pair_film + pair * layout.channels * 2;
    float* scale = film.data() + pair * 2 * padded;
    float* shift = scale + padded;
    for (int channel = 0; channel < layout.channels; ++channel) {
      scale[channel] = source[2 * channel];
      shift[channel] = source[2 * channel + 1];
    }
  }

  return film;
}

/// Transpose the ordered mode weights to contiguous channel rows.
AlignedFloats prepare_mixing(const float* pair_mixing, const Layout& layout) {
  const int padded = layout.padded_channels;
  const int64_t pairs =
      static_cast<int64_t>(layout.type_count) * layout.type_count;
  AlignedFloats mixing(static_cast<size_t>(pairs) * layout.modes * padded,
                       0.0f);
  for (int64_t pair = 0; pair < pairs; ++pair) {
    const float* source = pair_mixing + pair * layout.channels * layout.modes;
    float* target = mixing.data() + pair * layout.modes * padded;
    for (int channel = 0; channel < layout.channels; ++channel) {
      for (int mode = 0; mode < layout.modes; ++mode) {
        target[mode * padded + channel] = source[channel * layout.modes + mode];
      }
    }
  }
  return mixing;
}

/// Resolve the kernels of the running CPU.
Kernels resolve_kernels(int lmax, bool has_modes, bool bridged) {
#ifdef DEEPMD_DPA4C_AVX
  switch (deepmd_cpu::host_isa()) {
    case Isa::kAvx512:
      return avx512::kernels(lmax, has_modes, bridged);
    case Isa::kAvx2:
      return avx2::kernels(lmax, has_modes, bridged);
    default:
      break;
  }
#endif
  return scalar::kernels(lmax, has_modes, bridged);
}

using PackedTable = std::shared_ptr<const AlignedFloats>;

struct PreparedTables {
  PackedTable spline;
  PackedTable film;
  PackedTable mixing;
};

/// A change of charge state replaces the ordered pair tables but leaves
/// the radial coefficients intact. Each table therefore tracks its own
/// storage, view, mutation version and packing dimensions. Inference tensors
/// have no version counter and represent immutable snapshots.
class TableCache {
 public:
  PreparedTables get(const torch::Tensor& table,
                     const torch::Tensor& pair_film,
                     const torch::Tensor& pair_mixing,
                     const Layout& layout) {
    std::lock_guard<std::mutex> guard(mutex_);
    return {pack(splines_, table, layout, prepare_spline),
            pack(films_, pair_film, layout, prepare_film),
            pack(mixing_, pair_mixing, layout, prepare_mixing)};
  }

 private:
  // A weak reference preserves the storage identity without retaining the
  // caller's data. Scans own their packed copies across concurrent eviction.
  struct Entry {
    c10::weak_intrusive_ptr<c10::StorageImpl> storage;
    int64_t version;
    std::tuple<const float*, int64_t, int, int, int> view;
    PackedTable packed;
  };

  static PackedTable pack(std::vector<Entry>& cache,
                          const torch::Tensor& tensor,
                          const Layout& layout,
                          AlignedFloats (*prepare)(const float*,
                                                   const Layout&)) {
    constexpr size_t kCapacity = 8;
    auto storage = tensor.storage().getWeakStorageImpl();
    const int64_t version = tensor.is_inference() ? -1 : tensor._version();
    cache.erase(std::remove_if(cache.begin(), cache.end(),
                               [&](const Entry& entry) {
                                 return entry.storage.expired() ||
                                        (entry.storage == storage &&
                                         entry.version != version);
                               }),
                cache.end());
    if (tensor.numel() == 0) {
      return nullptr;
    }
    // The validated element count fixes the number of intervals or ordered
    // pairs once the channel and mode widths are known.
    const auto* data = tensor.const_data_ptr<float>();
    const auto view = std::make_tuple(data, tensor.numel(), layout.block,
                                      layout.channels, layout.modes);
    for (const Entry& entry : cache) {
      if (entry.storage == storage && entry.view == view) {
        return entry.packed;
      }
    }
    auto packed = std::make_shared<const AlignedFloats>(prepare(data, layout));
    if (cache.size() >= kCapacity) {
      cache.erase(cache.begin());
    }
    cache.push_back({std::move(storage), version, view, packed});
    return packed;
  }

  std::mutex mutex_;
  std::vector<Entry> splines_;
  std::vector<Entry> films_;
  std::vector<Entry> mixing_;
};

TableCache& table_cache() {
  static TableCache cache;
  return cache;
}

/// Own every contiguous buffer borrowed by the scan, including copies made
/// for strided model tensors and the packed tables selected for this scan.
struct Inputs {
  torch::Tensor edge_vec;
  Payload model;
  Layout layout;
  Kernels kernels;
  PreparedTables tables;

  Arguments arguments() const {
    Arguments args{};
    args.edge_vec = edge_vec.const_data_ptr<float>();
    args.source = model.edge_index.const_data_ptr<int64_t>();
    if (!model.canonical) {
      args.destination_order =
          model.destination_order.const_data_ptr<int64_t>();
    }
    if (model.edge_mask.numel()) {
      args.edge_mask = model.edge_mask.const_data_ptr<bool>();
    }
    args.row_ptr = model.destination_row_ptr.const_data_ptr<int64_t>();
    args.atype = model.atype.const_data_ptr<int64_t>();
    args.spline = tables.spline->data();
    args.film = tables.film->data();
    args.mixing = tables.mixing ? tables.mixing->data() : nullptr;
    args.type_embedding = model.type_embedding.const_data_ptr<float>();
    args.readout = model.readout_matrices.const_data_ptr<float>();
    args.coupling_meta = model.coupling_meta.const_data_ptr<int32_t>();
    args.coupling_entry = model.coupling_entry.const_data_ptr<int32_t>();
    args.coupling_value = model.coupling_value.const_data_ptr<float>();
    args.output_mean = model.output_mean.const_data_ptr<float>();
    args.output_inv_std = model.output_inv_std.const_data_ptr<float>();
    if (model.contact_edges.numel()) {
      args.contact_edges = model.contact_edges.const_data_ptr<float>();
      args.contact_inner = static_cast<float>(model.contact_inner);
    }
    args.node_count = model.atype.size(0);
    args.table_stride = static_cast<float>(model.table_stride);
    args.table_max = static_cast<float>(model.table_max);
    args.rcut = static_cast<float>(model.rcut);
    args.eps = static_cast<float>(model.eps);
    args.degree_floor = static_cast<float>(model.degree_floor);
    return args;
  }
};

Inputs build_inputs(const char* op,
                    torch::Tensor edge_vec,
                    Payload model,
                    bool has_pair) {
  TORCH_CHECK(model.spin.dim() != 2, op,
              ": Compressed CPU inference does not support spin. "
              "Use the eager descriptor for spin-conditioned models.");
  TORCH_CHECK(edge_vec.dim() == 2 && edge_vec.size(1) == 3, op,
              ": edge_vec must have shape (E, 3), got ", edge_vec.sizes());
  TORCH_CHECK(model.atype.dim() == 1 &&
                  model.destination_row_ptr.numel() == model.atype.numel() + 1,
              op, ": expected one destination row per node");
  TORCH_CHECK(model.edge_index.dim() == 2 && model.edge_index.size(0) >= 1 &&
                  model.edge_index.size(1) == edge_vec.size(0),
              op, ": edge_index must include one source per edge");
  TORCH_CHECK(model.edge_mask.device().is_cpu() &&
                  (!model.edge_mask.numel() ||
                   model.edge_mask.numel() == edge_vec.size(0)),
              op, ": edge_mask must be empty or have one entry per edge");
  TORCH_CHECK(
      model.canonical || (model.destination_order.device().is_cpu() &&
                          model.destination_order.numel() == edge_vec.size(0)),
      op, ": expected one destination_order entry per edge");
  for (const auto* input :
       {&edge_vec, &model.edge_index, &model.atype, &model.destination_row_ptr,
        &model.contact_edges, &model.table, &model.pair_film,
        &model.pair_mixing}) {
    TORCH_CHECK(input->device().is_cpu(), op, ": expected CPU tensors");
  }
  for (auto* tensor :
       {&model.type_embedding, &model.readout_matrices, &model.coupling_meta,
        &model.coupling_entry, &model.coupling_value, &model.output_mean,
        &model.output_inv_std}) {
    TORCH_CHECK(tensor->device().is_cpu(), op, ": expected CPU model tensors");
    *tensor = tensor->contiguous();
  }

  const int channels = checked_channels(op, model);
  const GeometryLayout geometry(channels, static_cast<int>(model.lmax));
  const int modes =
      check_tables(op, model, geometry.channels, geometry.degree_channels[1],
                   geometry.coupling_count, geometry.output_width);
  const Kernels kernels = resolve_kernels(
      geometry.lmax, modes > 0, model.contact_edges.numel() != 0 || has_pair);
  const Layout layout =
      make_layout(geometry, modes, model.type_embedding.size(0),
                  model.table.size(0), kernels.block);
  model.edge_index =
      model.edge_index.select(0, 0).to(torch::kLong).contiguous();
  model.atype = model.atype.to(torch::kLong).contiguous();
  model.destination_row_ptr =
      model.destination_row_ptr.to(torch::kLong).contiguous();
  if (!model.canonical) {
    model.destination_order =
        model.destination_order.to(torch::kLong).contiguous();
  }
  model.edge_mask = model.edge_mask.to(torch::kBool).contiguous();
  auto tables =
      table_cache().get(model.table.contiguous(), model.pair_film.contiguous(),
                        model.pair_mixing.contiguous(), layout);
  return {edge_vec.to(torch::kFloat32).contiguous(), std::move(model), layout,
          kernels, std::move(tables)};
}

/// The forward evaluates a readout even on isolated nodes. The backward
/// emits only edge derivatives and skips empty rows.
void run_scan(ScanFunction scan,
              const Arguments& arguments,
              const Layout& layout,
              int64_t row_cost) {
  const int64_t nodes = arguments.node_count;
  const int threads = std::min<int64_t>(nodes, at::get_num_threads());
  if (threads <= 1 || arguments.row_ptr[nodes] == 0) {
    at::parallel_for(0, nodes, 1, [&](int64_t begin, int64_t end) {
      scan(arguments, layout, begin, end);
    });
    return;
  }
  const auto ranges =
      deepmd_cpu::balanced_ranges(arguments.row_ptr, nodes, threads, row_cost);
  at::parallel_for(0, static_cast<int64_t>(ranges.size()), 1,
                   [&](int64_t begin, int64_t end) {
                     for (int64_t part = begin; part < end; ++part) {
                       const auto range = ranges[part];
                       if (range.begin < range.end) {
                         scan(arguments, layout, range.begin, range.end);
                       }
                     }
                   });
}

// The CPU scans read the radial table directly. The low-rank table that the
// CUDA single-type scan reads instead belongs to the shared schema and is
// accepted unused.
std::tuple<torch::Tensor, torch::Tensor> forward(
    torch::Tensor edge_vec,
    torch::Tensor edge_index,
    torch::Tensor edge_mask,
    torch::Tensor destination_order,
    torch::Tensor destination_row_ptr,
    torch::Tensor atype,
    torch::Tensor table,
    torch::Tensor /*basis_table*/,
    torch::Tensor /*basis_matrix*/,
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
    torch::Tensor /*spin_pair*/,
    torch::Tensor /*spin_type*/,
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
  const Inputs inputs = build_inputs(op, edge_vec,
                                     {edge_index,
                                      edge_mask,
                                      destination_order,
                                      destination_row_ptr,
                                      atype,
                                      table,
                                      {},
                                      {},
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
                                      {},
                                      {},
                                      contact_edges,
                                      canonical,
                                      lmax,
                                      table_stride,
                                      table_max,
                                      rcut,
                                      eps,
                                      degree_floor,
                                      contact_inner},
                                     false);
  const Layout& layout = inputs.layout;
  auto options = edge_vec.options().dtype(torch::kFloat32);
  Arguments arguments = inputs.arguments();
  auto descriptor =
      torch::empty({arguments.node_count, layout.output_width}, options);
  auto state =
      torch::zeros({arguments.node_count, layout.state_stride}, options);
  arguments.descriptor = descriptor.data_ptr<float>();
  arguments.state_out = state.data_ptr<float>();
  // The fixed normalization and invariant readout cost roughly a dozen
  // edge evaluations per row, including rows with no neighbors.
  constexpr int64_t kReadoutCost = 12;
  run_scan(inputs.kernels.forward, arguments, layout, kReadoutCost);
  return {descriptor, state};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> backward(
    torch::Tensor descriptor_gradient,
    torch::Tensor state,
    torch::Tensor edge_vec,
    torch::Tensor edge_index,
    torch::Tensor edge_mask,
    torch::Tensor destination_order,
    torch::Tensor destination_row_ptr,
    torch::Tensor atype,
    torch::Tensor table,
    torch::Tensor /*basis_table*/,
    torch::Tensor /*basis_matrix*/,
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
    torch::Tensor /*spin_pair*/,
    torch::Tensor /*spin_type*/,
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
  const Inputs inputs = build_inputs(op, edge_vec,
                                     {edge_index,
                                      edge_mask,
                                      destination_order,
                                      destination_row_ptr,
                                      atype,
                                      table,
                                      {},
                                      {},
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
                                      {},
                                      {},
                                      contact_edges,
                                      canonical,
                                      lmax,
                                      table_stride,
                                      table_max,
                                      rcut,
                                      eps,
                                      degree_floor,
                                      contact_inner},
                                     pair_table.numel() != 0);
  const Layout& layout = inputs.layout;
  auto options = edge_vec.options().dtype(torch::kFloat32);
  auto edge_gradient = torch::empty({inputs.edge_vec.size(0), 3}, options);
  auto absent = torch::empty({0}, options);
  Arguments arguments = inputs.arguments();
  TORCH_CHECK(state.device().is_cpu() && descriptor_gradient.device().is_cpu(),
              op, ": state and descriptor_gradient must be CPU tensors");
  deepmd_dpa4c::check_shape(op, "state", state,
                            {arguments.node_count, layout.state_stride});
  TORCH_CHECK(
      descriptor_gradient.numel() == arguments.node_count * layout.output_width,
      op, ": expected ", arguments.node_count * layout.output_width,
      " descriptor gradients, got ", descriptor_gradient.numel());
  auto contiguous_gradient =
      descriptor_gradient.to(torch::kFloat32).contiguous();
  auto contiguous_state = state.to(torch::kFloat32).contiguous();
  arguments.descriptor_gradient = contiguous_gradient.const_data_ptr<float>();
  arguments.saved_state = contiguous_state.const_data_ptr<float>();
  arguments.edge_gradient = edge_gradient.data_ptr<float>();

  // The pair energy accumulates onto zeros here; a model without an analytical
  // pair potential passes an empty table and receives an empty energy.
  const bool has_pair = pair_table.numel() != 0;
  const int64_t node_count = arguments.node_count;
  auto pair_energy =
      has_pair ? torch::zeros({node_count, 1},
                              edge_vec.options().dtype(torch::kFloat64))
               : torch::empty({0}, edge_vec.options().dtype(torch::kFloat64));
  auto contiguous_table = pair_table.contiguous();
  auto contiguous_seed = pair_seed.contiguous();
  if (has_pair) {
    const int64_t pairs =
        static_cast<int64_t>(layout.type_count) * layout.type_count;
    TORCH_CHECK(
        contiguous_table.device().is_cpu() &&
            contiguous_table.scalar_type() == torch::kFloat32 &&
            contiguous_table.sizes() == torch::IntArrayRef({pairs, kPairRow}),
        "dpa4c_graph_compress_backward: pair_table must be CPU fp32 with "
        "shape (type_count^2, 16)");
    TORCH_CHECK(
        contiguous_seed.device().is_cpu() &&
            contiguous_seed.scalar_type() == torch::kFloat64 &&
            contiguous_seed.numel() == node_count,
        "dpa4c_graph_compress_backward: pair_seed must be CPU fp64 with "
        "one entry per node");
    arguments.pair_table = contiguous_table.const_data_ptr<float>();
    arguments.pair_seed = contiguous_seed.const_data_ptr<double>();
    arguments.pair_energy = pair_energy.data_ptr<double>();
  }

  // A masked edge sorts past the last destination row, so no row reaches it
  // and the scan never writes its slot. Both topology forms keep those slots
  // in the suffix of the destination permutation, which is the identity for
  // a canonical payload, so one pass over that suffix clears exactly the
  // uncovered set.
  const int64_t covered = arguments.row_ptr[node_count];
  const int64_t stored = edge_gradient.size(0);
  if (covered < stored) {
    float* gradient = edge_gradient.data_ptr<float>();
    if (arguments.destination_order == nullptr) {
      std::memset(gradient + 3 * covered, 0,
                  sizeof(float) * 3 * (stored - covered));
    } else {
      const int64_t* order = arguments.destination_order;
      at::parallel_for(covered, stored, 4096, [&](int64_t begin, int64_t end) {
        for (int64_t entry = begin; entry < end; ++entry) {
          float* slot = gradient + 3 * order[entry];
          slot[0] = 0.0f;
          slot[1] = 0.0f;
          slot[2] = 0.0f;
        }
      });
    }
  }
  if (covered > 0) {
    run_scan(inputs.kernels.backward, arguments, layout, 0);
  }
  return {edge_gradient.to(edge_vec.scalar_type()), absent, absent.clone(),
          pair_energy};
}

}  // namespace
}  // namespace deepmd_dpa4c_cpu

void deepmd::register_cpu_dpa4c(torch::Library& library) {
  library.impl("dpa4c_graph_compress", torch::kCPU, &deepmd_dpa4c_cpu::forward);
  library.impl("dpa4c_graph_compress_backward", torch::kCPU,
               &deepmd_dpa4c_cpu::backward);
}
