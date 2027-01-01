// SPDX-License-Identifier: LGPL-3.0-or-later

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <algorithm>

#include "device/nv/registration.h"
#include "exclusive_scan.h"
#include "frame_graph.h"
#include "graph/nv_matrix.h"

namespace deepmd::nv_matrix {
namespace {

constexpr int WARP_SIZE = 32;
constexpr unsigned FULL_MASK = 0xffffffffu;
constexpr int WARPS_PER_BLOCK = 4;
constexpr int SEARCH_BLOCK_THREADS = WARPS_PER_BLOCK * WARP_SIZE;
constexpr int EDGE_BLOCK_THREADS = 256;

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

// A warp owns a destination row. Ballot ranks preserve the column order
// across both the count and fill passes without per-edge atomic updates.
template <bool Fill, typename Input, typename Count>
__global__ void compact_rows(Input input, Storage output, Count* degrees) {
  const int64_t i =
      (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / WARP_SIZE;
  if (i >= input.nodes) {
    return;
  }
  if constexpr (Fill) {
    if (*output.total > output.slots) {
      if ((threadIdx.x & 31) == 0) {
        output.row[i] = 0;
        if (i == 0) {
          output.row[input.nodes] = 0;
        }
      }
      return;
    }
  }
  const int lane = threadIdx.x & 31;
  const int64_t end = input.degree(i);
  int64_t offset = Fill ? output.row[i] : 0;
  for (int64_t start = 0; start < end; start += WARP_SIZE) {
    double dr[3];
    const auto j = start + lane < end ? input.edge(i, start + lane, dr) : -1;
    const unsigned valid = __ballot_sync(FULL_MASK, j >= 0);
    if constexpr (Fill) {
      if (j >= 0) {
        const int64_t e = offset + __popc(valid & ((1u << lane) - 1));
        output.write(e, i, j, dr, true);
      }
    }
    offset += __popc(valid);
  }
  if constexpr (!Fill) {
    if (!lane) {
      degrees[i] = static_cast<Count>(offset);
    }
  }
}

// Sorting a sentinel above every valid node places all guards after the
// physical permutation. An equal-key stable sort retains destination order.
__global__ void matrix_guards(Storage out, int64_t nodes) {
  const int64_t live = *out.total <= out.slots ? *out.total : 0;
  const int64_t e = live + int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= out.slots) {
    return;
  }
  const int64_t i = nodes ? e % nodes : 0;
  const double zero[3] = {};
  out.write(e, i, out.order ? nodes : i, zero, false);
}

template <typename Index>
__global__ void matrix_source_rows(Storage out,
                                   int64_t n,
                                   const Index* sorted) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t live = *out.total <= out.slots ? *out.total : 0;
  if (i <= n) {
    int64_t lo = 0, hi = live;
    while (lo < hi) {
      const int64_t mid = lo + (hi - lo) / 2;
      if (sorted[mid] < i) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    out.src_row[i] = lo;
  }
  const int64_t e = live + i;
  if (e < out.slots) {
    out.source(e, n ? e % n : 0);
  }
}

template <typename Input, typename Count = int32_t>
void compact(const Input& in,
             const Storage& out,
             const Tensor& row,
             const Tensor& source,
             const Tensor& total,
             const Optional& order) {
  const auto stream = at::cuda::getCurrentCUDAStream();
  const int blocks = (in.nodes + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
  if (in.nodes) {
    Tensor degrees = at::empty(
        {in.nodes}, row.options().dtype(c10::CppTypeToScalarType<Count>()));
    auto* counts = degrees.data_ptr<Count>();
    compact_rows<false>
        <<<blocks, SEARCH_BLOCK_THREADS, 0, stream>>>(in, out, counts);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if constexpr (sizeof(Count) == 4) {
      graph::exclusive_scan(degrees, row, total);
    } else {
      row.select(0, 0).zero_();
      auto ends = row.slice(0, 1);
      at::cumsum_out(ends, degrees, 0, at::kLong);
      total.copy_(row.select(0, in.nodes));
    }
    compact_rows<true>
        <<<blocks, SEARCH_BLOCK_THREADS, 0, stream>>>(in, out, counts);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  } else {
    row.zero_();
    total.zero_();
  }
  constexpr int threads = EDGE_BLOCK_THREADS;
  if (out.slots) {
    matrix_guards<<<(out.slots + threads - 1) / threads, threads, 0, stream>>>(
        out, in.nodes);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  if (order) {
    // Empty storage can have a null data pointer in either index width.
    const bool narrow = source.scalar_type() != at::kLong;
    auto keys = narrow ? source.view(at::kInt).view({out.slots}) : source;
    auto sorted = at::empty_like(keys);
    auto ranks = *order;
    at::sort_out(sorted, ranks, keys, true, 0, false);
    const auto grid =
        (std::max(out.slots, in.nodes + 1) + threads - 1) / threads;
    if (narrow) {
      matrix_source_rows<<<grid, threads, 0, stream>>>(
          out, in.nodes, sorted.data_ptr<int32_t>());
    } else {
      matrix_source_rows<<<grid, threads, 0, stream>>>(
          out, in.nodes, sorted.data_ptr<int64_t>());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

void convert_cuda(const Tensor& pos,
                  const Tensor& batch,
                  const Tensor& matrix,
                  const Tensor& counts,
                  const Optional& shifts,
                  const Optional& cell,
                  const Optional& pbc,
                  const Tensor& types,
                  const Optional& keep,
                  double cutoff,
                  const Tensor& row,
                  const Tensor& source,
                  const Tensor& vectors,
                  const Tensor& total,
                  const Optional& dst,
                  const Optional& mask,
                  const Optional& src_row,
                  const Optional& order) {
  TORCH_CHECK(pos.is_cuda(), "Expected CUDA positions");
  const c10::cuda::CUDAGuard guard(pos.device());
  const auto view = Conversion(pos, batch, matrix, counts, shifts, cell, pbc,
                               types, keep, cutoff, row, source, vectors, total,
                               dst, mask, src_row, order);
  compact(view.input, view.output, row, source, total, order);
}

}  // namespace
}  // namespace deepmd::nv_matrix

void deepmd::register_cuda_matrix(torch::Library& cuda) {
  cuda.impl("nv_matrix_to_canonical_into", &deepmd::nv_matrix::convert_cuda);
}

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
  TORCH_CHECK(nodes <= int64_t(INT32_MAX) * nv_matrix::WARPS_PER_BLOCK &&
                  edges <= int64_t(INT32_MAX) * nv_matrix::EDGE_BLOCK_THREADS,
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
  const nv_matrix::Candidates in{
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
  const nv_matrix::Storage out{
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
  const nv_matrix::Optional permutation =
      atomic_virial ? nv_matrix::Optional(order) : std::nullopt;
  if (edges <= INT32_MAX) {
    nv_matrix::compact(in, out, row, columns, total, permutation);
  } else {
    nv_matrix::compact<nv_matrix::Candidates, int64_t>(in, out, row, columns,
                                                       total, permutation);
  }
  return {vectors, narrow ? columns.view(at::kUInt32) : columns,
          row,     reverse,
          order,   at::full({frames}, width, options)};
}

}  // namespace deepmd::graph
