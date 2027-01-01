// SPDX-License-Identifier: LGPL-3.0-or-later
#include "species_tables.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGraphsC10Utils.h>
#include <c10/cuda/CUDAGuard.h>

#include <limits>
#include <utility>

#include "device/nv/workspace/graph_resources.h"
#include "graph/node_type_summary.h"

namespace deepmd {
namespace {

using Index = std::int64_t;

void require_warmup() {
  TORCH_CHECK(c10::cuda::currentStreamCaptureStatusMayInitCtx() ==
                  c10::cuda::CaptureStatus::None,
              "Prepare frozen species tables before CUDA graph capture");
}

at::Tensor select_record(const at::Tensor& table,
                         const at::Tensor& index,
                         Index count,
                         at::IntArrayRef widths) {
  std::vector<at::Tensor> parts;
  Index offset = 0;
  for (const Index width : widths) {
    const auto matrix = table.narrow(0, offset, count * width);
    parts.push_back(
        matrix.view({count, width}).index_select(0, index).flatten());
    offset += count * width;
  }
  parts.push_back(table.slice(0, offset));
  return at::cat(parts);
}

}  // namespace

SpeciesTables* SpeciesTables::bind(const at::Tensor& counts, Index real_types) {
  auto* species = LocalNodeExtent::species(counts.data_ptr());
  if (!species || species->types.empty()) {
    return nullptr;
  }
  TORCH_CHECK(counts.is_cuda(), "Expected CUDA counts for species selection");
  if (!species->tables) {
    species->tables.reset(
        new SpeciesTables(species->types, real_types, counts.device()));
  }
  auto* tables = dynamic_cast<SpeciesTables*>(species->tables.get());
  TORCH_CHECK(tables && tables->real_types_ == real_types &&
                  tables->device_ == counts.device(),
              "Frozen species binding changed within a model generation");
  return tables;
}

SpeciesTables::SpeciesTables(const std::vector<Index>& types,
                             Index real_types,
                             at::Device device)
    : size_(types.size()), real_types_(real_types), device_(device) {
  TORCH_CHECK(real_types < std::numeric_limits<Index>::max() &&
                  valid_mapped_types(types.data(), size_, real_types),
              "Expected sorted, unique model types in [0, ", real_types, ")");
  if (size_ == real_types) {
    return;
  }
  const c10::cuda::CUDAGuard guard(device_);
  require_warmup();
  auto selected = types;
  selected.push_back(real_types);
  std::vector<Index> remap(real_types + 1, size_);
  for (Index i = 0; i < size_; ++i) {
    remap[types[i]] = i;
  }
  const auto options = at::TensorOptions().device(device_).dtype(at::kLong);
  // Species tables persist across generations on the session and must not
  // bind into a transient warmup CapturePool.
  const runtime::PublicPoolScope public_pool;
  padded_ = at::tensor(selected, options);
  real_ = padded_.narrow(0, 0, size_);
  remap_ = at::tensor(remap, options);
}

at::Tensor SpeciesTables::select(const at::Tensor& table,
                                 Rows rows,
                                 at::IntArrayRef widths) {
  if (!table.defined() || (table.dim() == 1 && table.numel() == 0)) {
    return table;
  }
  const Index full = real_types_ + 1;
  Index count = rows == Rows::Real ? real_types_ : full;
  if (rows == Rows::OrderedPair) {
    TORCH_CHECK(full <= std::numeric_limits<Index>::max() / full,
                "Ordered species pair count exceeds int64");
    count = full * full;
  }
  TORCH_CHECK(table.device() == device_ && table.layout() == at::kStrided,
              "Expected a strided species table on ", device_, ", got ",
              table.layout(), " on ", table.device());
  if (widths.empty()) {
    TORCH_CHECK(table.dim() > 0 && table.size(0) == count,
                "Expected a species table with ", count, " rows, got ",
                table.sizes());
  } else {
    TORCH_CHECK(table.dim() == 1, "Expected a flat species record, got ",
                table.sizes());
    Index remaining = table.numel();
    for (const Index width : widths) {
      TORCH_CHECK(width > 0 && width <= remaining / count,
                  "Expected a species matrix of shape (", count, ", ", width,
                  ") within the remaining ", remaining, " record entries");
      remaining -= count * width;
    }
  }
  if (!remap_.defined()) {
    return table;
  }
  // A frozen program can wrap the same storage in distinct tensor handles.
  // Retaining the source keeps its address valid for every captured reader.
  for (const auto& entry : tables_) {
    const auto& src = entry.source;
    if (entry.rows == rows && src.data_ptr() == table.data_ptr() &&
        src.sizes() == table.sizes() && src.strides() == table.strides() &&
        src.scalar_type() == table.scalar_type() &&
        widths.equals(entry.widths)) {
      return entry.selected;
    }
  }
  const c10::cuda::CUDAGuard guard(device_);
  require_warmup();
  const runtime::PublicPoolScope public_pool;
  if (rows == Rows::OrderedPair && !pairs_.defined()) {
    pairs_ = (padded_.unsqueeze(1) * full + padded_).flatten();
  }
  const auto& index = rows == Rows::OrderedPair ? pairs_
                      : rows == Rows::Real      ? real_
                                                : padded_;
  auto selected = widths.empty() ? table.index_select(0, index)
                                 : select_record(table, index, count, widths);
  tables_.push_back({table, std::move(selected), rows, widths.vec()});
  return tables_.back().selected;
}

}  // namespace deepmd
