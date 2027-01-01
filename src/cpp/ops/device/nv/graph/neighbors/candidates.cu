// SPDX-License-Identifier: LGPL-3.0-or-later
#include "compact_rows.cuh"
#include "frame_graph.h"

namespace deepmd::neighbor_matrix {
namespace {

// The CSR producer supplies a complete directed candidate list. Its rows
// follow the flattened frame slots and its image shifts refer to the input
// coordinates. Each call rechecks the current geometry and padding.
struct Candidates {
  int64_t nodes, width, count;
  double cutoff2;
  const double *positions, *cells;
  const int64_t *types, *offsets, *sources, *shifts;

  __device__ int64_t degree(int64_t i) const {
    const int64_t begin = offsets[i], end = offsets[i + 1];
    CUDA_KERNEL_ASSERT(begin >= 0 && begin <= end && end <= count);
    return types[i] < 0 ? 0 : end - begin;
  }

  __device__ int64_t edge(int64_t i, int64_t col, double* dr) const {
    const int64_t slot = offsets[i] + col;
    const int64_t j = sources[slot];
    const int64_t frame = i / width;
    CUDA_KERNEL_ASSERT(j >= 0 && j < nodes && j / width == frame);
    if (types[j] < 0) {
      return -1;
    }
    const double r2 = Matrix::displacement(i, j, frame, slot, positions, shifts,
                                           cells, nullptr, dr);
    return r2 <= cutoff2 ? j : -1;
  }
};

}  // namespace
}  // namespace deepmd::neighbor_matrix

namespace deepmd::graph {

FrameGraph candidates(const std::vector<at::Tensor>& inputs,
                      double cutoff,
                      bool atomic_virial) {
  const auto positions = inputs[0].to(at::kDouble);
  const auto& types = inputs[1];
  const bool periodic = inputs.size() == 6;
  const auto cell = periodic ? inputs[2].to(at::kDouble) : at::Tensor{};
  const auto& offsets = inputs[inputs.size() - 3];
  const auto& source = inputs[inputs.size() - 2];
  const auto& shifts = inputs.back();
  const auto frames = types.size(0);
  const auto width = types.size(1);
  const auto nodes = types.numel();
  const auto edges = source.numel();
  TORCH_CHECK(
      nodes <= int64_t(INT32_MAX) * neighbor_matrix::WARPS_PER_BLOCK &&
          edges <= int64_t(INT32_MAX) * neighbor_matrix::EDGE_BLOCK_THREADS,
      "Candidate rows exceed the CUDA grid limit");
  const auto device = positions.device();
  const c10::cuda::CUDAGuard guard(device);
  const auto check = [&](const char* name, const at::Tensor& value,
                         at::ScalarType dtype, at::IntArrayRef shape) {
    check_tensor("candidates", name, value, device, dtype, shape);
  };
  check("positions", positions, at::kDouble, {frames, width, 3});
  check("atom_types", types, at::kLong, {frames, width});
  check("offsets", offsets, at::kLong, {nodes + 1});
  check("source", source, at::kLong, {edges});
  check("shifts", shifts, at::kLong, {edges, 3});
  if (periodic) {
    check("cell", cell, at::kDouble, {frames, 3, 3});
  }
  const neighbor_matrix::Candidates in{
      nodes,
      width,
      edges,
      cutoff * cutoff,
      positions.const_data_ptr<double>(),
      periodic ? cell.const_data_ptr<double>() : nullptr,
      types.const_data_ptr<int64_t>(),
      offsets.const_data_ptr<int64_t>(),
      source.const_data_ptr<int64_t>(),
      shifts.const_data_ptr<int64_t>()};
  // Inactive candidates occupy no row. A sentinel sorts them after all
  // physical sources when the atomic virial needs a source permutation.
  const auto options = source.options();
  auto row = at::empty_like(offsets);
  auto total = at::empty({}, options);
  auto vectors = at::empty({edges, 3}, options.dtype(at::kFloat));
  const bool narrow = nodes <= INT32_MAX;
  auto columns =
      at::empty({edges}, options.dtype(narrow ? at::kInt : at::kLong));
  auto reverse =
      atomic_virial ? at::empty_like(offsets) : at::zeros({2}, options);
  auto order = atomic_virial ? at::empty_like(source) : reverse;
  const neighbor_matrix::Storage out{
      edges,
      narrow ? columns.data_ptr<int32_t>() : nullptr,
      narrow ? nullptr : columns.data_ptr<int64_t>(),
      vectors.data_ptr(),
      true,
      row.data_ptr<int64_t>(),
      total.data_ptr<int64_t>(),
      nullptr,
      nullptr,
      atomic_virial ? reverse.data_ptr<int64_t>() : nullptr,
      atomic_virial ? order.data_ptr<int64_t>() : nullptr};
  const neighbor_matrix::Optional permutation =
      atomic_virial ? neighbor_matrix::Optional(order) : std::nullopt;
  if (edges <= INT32_MAX) {
    neighbor_matrix::compact(in, out, row, columns, total, permutation);
  } else {
    neighbor_matrix::compact<neighbor_matrix::Candidates, int64_t>(
        in, out, row, columns, total, permutation);
  }
  return {vectors, narrow ? columns.view(at::kUInt32) : columns,
          row,     reverse,
          order,   at::full({frames}, width, options)};
}

}  // namespace deepmd::graph
