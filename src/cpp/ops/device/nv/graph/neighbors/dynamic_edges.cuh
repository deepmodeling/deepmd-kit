// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/types.h>

#include <limits>
#include <tuple>
#include <type_traits>

namespace deepmd::ragged_neighbors {
namespace {

using at::Tensor;

constexpr int WARP_SIZE = 32;
constexpr unsigned FULL_MASK = 0xFFFFFFFFu;
constexpr int WARPS_PER_BLOCK = 4;
constexpr int SEARCH_BLOCK_THREADS = WARPS_PER_BLOCK * WARP_SIZE;

// Only the endpoint, mask and displacement tensors include guards. Image
// and frame metadata refer to physical edges in differentiable periodic runs.
template <typename T, bool Periodic, bool Gradients>
struct DynamicEdges {
  using Scalar = T;
  int64_t* source;
  int64_t* destination;
  bool* mask;
  T* vectors;
  int32_t* shifts;
  int64_t* frames;
  int64_t count;

  // The caller supplies the total and offsets independently. A partition
  // must cover exactly the physical prefix, leaving both guards untouched.
  __device__ __forceinline__ int64_t row_start(const int64_t* rows,
                                               int i,
                                               int atoms) const {
    const int64_t first = rows[i];
    const int64_t end = rows[i + 1];
    CUDA_KERNEL_ASSERT(first >= 0 && first <= end && end <= count);
    CUDA_KERNEL_ASSERT(i != 0 || first == 0);
    CUDA_KERNEL_ASSERT(i + 1 != atoms || end == count);
    return first;
  }

  __device__ void guards() const {
    if (blockIdx.x == 0 && threadIdx.x < 2) {
      const int64_t slot = count + threadIdx.x;
      source[slot] = 0;
      destination[slot] = 0;
      mask[slot] = false;
      if constexpr (!Gradients) {
#pragma unroll
        for (int k = 0; k < 3; ++k) {
          vectors[3 * slot + k] = T(0);
        }
      }
    }
  }

  __device__ __forceinline__ void write(int64_t slot,
                                        int i,
                                        int j,
                                        int frame,
                                        T dx,
                                        T dy,
                                        T dz,
                                        int ix,
                                        int iy,
                                        int iz) const {
    source[slot] = j;
    destination[slot] = i;
    mask[slot] = true;
    if constexpr (!Gradients) {
      vectors[3 * slot] = dx;
      vectors[3 * slot + 1] = dy;
      vectors[3 * slot + 2] = dz;
    } else if constexpr (Periodic) {
      shifts[3 * slot] = ix;
      shifts[3 * slot + 1] = iy;
      shifts[3 * slot + 2] = iz;
      frames[slot] = frame;
    }
  }
};

template <typename Launch>
void dispatch_bool(bool value, const Launch& launch) {
  if (value) {
    launch(std::true_type{});
  } else {
    launch(std::false_type{});
  }
}

using EdgeTensors = std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor>;

// Both searches emit a contiguous physical prefix. Dynamic guards use node
// zero as their endpoint, so an empty node axis has no addressable guards.
EdgeTensors allocate_edges(const Tensor& coord,
                           int64_t count,
                           bool periodic,
                           bool write_grad_meta) {
  TORCH_CHECK(count >= 0 && count <= std::numeric_limits<int64_t>::max() - 2 &&
                  (coord.size(0) > 0 || count == 0),
              "Invalid edge count ", count, " for ", coord.size(0), " nodes");
  const int64_t slots = coord.size(0) ? count + 2 : 0;
  const auto i64 = coord.options().dtype(at::kLong);
  const auto i32 = coord.options().dtype(at::kInt);
  const bool images = periodic && write_grad_meta;
  return {at::empty({2, slots}, i64),
          write_grad_meta ? coord.new_empty({0}) : coord.new_empty({slots, 3}),
          at::empty({slots}, coord.options().dtype(at::kBool)),
          images ? at::empty({count, 3}, i32) : at::empty({0}, i32),
          at::empty({images ? count : 0}, i64)};
}

// Dynamic search and matrix decode share the edge layout and the frame
// indices. The native search additionally supplies a per-frame batch pointer.
template <class Launch>
EdgeTensors fill_edges(const Tensor& coord_norm,
                       const Tensor& batch_idx,
                       const Tensor& row_ptr,
                       const c10::optional<Tensor>& cell_opt,
                       int64_t e_valid,
                       bool write_grad_meta,
                       const Launch& launch) {
  TORCH_CHECK(
      coord_norm.is_cuda() && coord_norm.dim() == 2 && coord_norm.size(1) == 3,
      "coord_norm must be a CUDA tensor with shape (N, 3)");
  TORCH_CHECK(coord_norm.scalar_type() == torch::kFloat32 ||
                  coord_norm.scalar_type() == torch::kFloat64,
              "coord_norm must be float32 or float64");
  const int64_t n_atoms_i64 = coord_norm.size(0);
  TORCH_CHECK(n_atoms_i64 <= std::numeric_limits<int32_t>::max(),
              "n_atoms must fit in int32");
  TORCH_CHECK(batch_idx.is_cuda() &&
                  batch_idx.device() == coord_norm.device() &&
                  batch_idx.dim() == 1 && batch_idx.size(0) == n_atoms_i64 &&
                  batch_idx.scalar_type() == torch::kInt32,
              "batch_idx must be int32 (N,) on the same CUDA device");
  TORCH_CHECK(row_ptr.is_cuda() && row_ptr.device() == coord_norm.device() &&
                  row_ptr.dim() == 1 && row_ptr.size(0) == n_atoms_i64 + 1 &&
                  row_ptr.scalar_type() == torch::kInt64,
              "row_ptr must be int64 (N + 1,) on the same CUDA device");
  const bool periodic = cell_opt.has_value();
  if (periodic) {
    TORCH_CHECK(
        cell_opt->is_cuda() && cell_opt->device() == coord_norm.device() &&
            cell_opt->dim() == 3 && cell_opt->size(1) == 3 &&
            cell_opt->size(2) == 3 &&
            cell_opt->scalar_type() == coord_norm.scalar_type(),
        "cell must match coord_norm device/dtype with shape (nf, 3, 3)");
  }
  const c10::cuda::CUDAGuard guard(coord_norm.device());
  const int n_atoms = static_cast<int>(n_atoms_i64);
  auto edges = allocate_edges(coord_norm, e_valid, periodic, write_grad_meta);
  if (!n_atoms) {
    return edges;
  }
  const auto coord = coord_norm.contiguous();
  const auto batch = batch_idx.contiguous();
  const auto rows = row_ptr.contiguous();
  const auto cell = periodic ? cell_opt->contiguous() : Tensor{};
  const int blocks = 1 + (n_atoms - 1) / WARPS_PER_BLOCK;
  const auto stream = at::cuda::getCurrentCUDAStream();
  auto& [index, vectors, mask, shifts, frames] = edges;
  auto* src = index.data_ptr<int64_t>();
  auto* dst = src + index.size(1);
  auto* mask_ptr = mask.data_ptr<bool>();
  auto* shift_ptr = shifts.data_ptr<int32_t>();
  auto* frame_ptr = frames.data_ptr<int64_t>();
  auto* vector_ptr = vectors.data_ptr();
  AT_DISPATCH_FLOATING_TYPES(coord.scalar_type(), "ragged_neighbor_edges", [&] {
    const auto* lattice = periodic ? cell.data_ptr<scalar_t>() : nullptr;
    dispatch_bool(periodic, [&](auto pbc) {
      dispatch_bool(write_grad_meta, [&](auto grad) {
        const DynamicEdges<scalar_t, decltype(pbc)::value,
                           decltype(grad)::value>
            out{src,       dst,
                mask_ptr,  static_cast<scalar_t*>(vector_ptr),
                shift_ptr, frame_ptr,
                e_valid};
        launch(blocks, stream, n_atoms, coord.data_ptr<scalar_t>(), lattice,
               batch.data_ptr<int32_t>(), rows.data_ptr<int64_t>(), out);
      });
    });
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return edges;
}

}  // namespace
}  // namespace deepmd::ragged_neighbors
