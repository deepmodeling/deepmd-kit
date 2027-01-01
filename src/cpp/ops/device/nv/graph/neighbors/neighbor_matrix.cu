// SPDX-License-Identifier: LGPL-3.0-or-later
#include <torch/library.h>

#include "compact_rows.cuh"
#include "device/nv/registration/operators.h"
#include "dynamic_edges.cuh"

namespace deepmd::ragged_neighbors {
namespace {

template <typename scalar_t, bool PERIODIC, bool WRITE_GRAD_META>
__global__ void __launch_bounds__(SEARCH_BLOCK_THREADS) decode_matrix_kernel(
    const int32_t* __restrict__ neighbor_matrix,
    const int32_t* __restrict__ num_neighbors,
    const int32_t* __restrict__ shifts,
    const int64_t* __restrict__ row_ptr,
    const scalar_t* __restrict__ coord_norm,
    const scalar_t* __restrict__ cell,
    const int32_t* __restrict__ batch_idx,
    int n_atoms,
    int cap,
    int64_t frames,
    DynamicEdges<scalar_t, PERIODIC, WRITE_GRAD_META> out) {
  out.guards();
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int i = blockIdx.x * WARPS_PER_BLOCK + warp_in_blk;
  if (i >= n_atoms) {
    return;
  }

  const int64_t out_base = out.row_start(row_ptr, i, n_atoms);
  const int cnt = num_neighbors[i];
  CUDA_KERNEL_ASSERT(cnt <= cap && row_ptr[i + 1] - out_base == cnt);
  if (cnt == 0) {
    return;
  }
  const int64_t row_off = static_cast<int64_t>(i) * cap;
  const int f = batch_idx[i];
  if constexpr (PERIODIC) {
    CUDA_KERNEL_ASSERT(f >= 0 && f < frames);
  }

  scalar_t rx = 0, ry = 0, rz = 0;
  scalar_t a0x = 0, a0y = 0, a0z = 0;
  scalar_t a1x = 0, a1y = 0, a1z = 0;
  scalar_t a2x = 0, a2y = 0, a2z = 0;
  if constexpr (!WRITE_GRAD_META) {
    const int64_t i3 = static_cast<int64_t>(i) * 3;
    rx = coord_norm[i3 + 0];
    ry = coord_norm[i3 + 1];
    rz = coord_norm[i3 + 2];
    if constexpr (PERIODIC) {
      const scalar_t* c = cell + static_cast<int64_t>(f) * 9;
      a0x = c[0];
      a0y = c[1];
      a0z = c[2];
      a1x = c[3];
      a1y = c[4];
      a1z = c[5];
      a2x = c[6];
      a2y = c[7];
      a2z = c[8];
    }
  }

  for (int64_t slot = lane; slot < cnt; slot += WARP_SIZE) {
    const int64_t e = out_base + slot;
    const int64_t idx = row_off + slot;
    const int j = neighbor_matrix[idx];
    CUDA_KERNEL_ASSERT(j >= 0 && j < n_atoms && batch_idx[j] == f);
    int ix = 0, iy = 0, iz = 0;
    if constexpr (PERIODIC) {
      ix = shifts[3 * idx];
      iy = shifts[3 * idx + 1];
      iz = shifts[3 * idx + 2];
    }
    scalar_t dx = 0, dy = 0, dz = 0;
    if constexpr (!WRITE_GRAD_META) {
      const int64_t j3 = static_cast<int64_t>(j) * 3;
      dx = coord_norm[j3 + 0] - rx;
      dy = coord_norm[j3 + 1] - ry;
      dz = coord_norm[j3 + 2] - rz;
      if constexpr (PERIODIC) {
        const scalar_t s0 = static_cast<scalar_t>(ix);
        const scalar_t s1 = static_cast<scalar_t>(iy);
        const scalar_t s2 = static_cast<scalar_t>(iz);
        dx += s0 * a0x + s1 * a1x + s2 * a2x;
        dy += s0 * a0y + s1 * a1y + s2 * a2y;
        dz += s0 * a0z + s1 * a1z + s2 * a2z;
      }
    }
    out.write(e, i, j, f, dx, dy, dz, ix, iy, iz);
  }
}

std::tuple<at::Tensor, int64_t, int64_t> scan_num_neighbors_cuda(
    const at::Tensor& num_neighbors) {
  TORCH_CHECK(num_neighbors.is_cuda() && num_neighbors.dim() == 1 &&
                  num_neighbors.scalar_type() == torch::kInt32,
              "num_neighbors must be a 1D CUDA int32 tensor");
  c10::cuda::CUDAGuard device_guard(num_neighbors.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  auto nn_c = num_neighbors.contiguous();
  const int64_t n_atoms = nn_c.size(0);
  const auto i64_opts = nn_c.options().dtype(torch::kInt64);
  auto row_ptr = at::empty({n_atoms + 1}, i64_opts);
  auto stats_dev = at::zeros({2}, i64_opts);  // [max_found, e_valid]

  if (n_atoms == 0) {
    row_ptr.zero_();
    return std::make_tuple(row_ptr, int64_t{0}, int64_t{0});
  }
  graph::exclusive_scan(nn_c, row_ptr, stats_dev.select(0, 1),
                        stats_dev.select(0, 0));

  int64_t stats_host[2] = {0, 0};
  C10_CUDA_CHECK(cudaMemcpyAsync(stats_host, stats_dev.data_ptr<int64_t>(),
                                 2 * sizeof(int64_t), cudaMemcpyDeviceToHost,
                                 stream));
  C10_CUDA_CHECK(cudaStreamSynchronize(stream));
  return std::make_tuple(row_ptr, stats_host[0], stats_host[1]);
}

EdgeTensors decode_matrix_cuda(const at::Tensor& neighbor_matrix,
                               const at::Tensor& num_neighbors,
                               const c10::optional<at::Tensor>& shifts_opt,
                               const at::Tensor& row_ptr,
                               const at::Tensor& coord_norm,
                               const c10::optional<at::Tensor>& cell_opt,
                               const at::Tensor& batch_idx,
                               int64_t e_valid,
                               bool write_grad_meta) {
  const auto n_atoms_i64 = coord_norm.size(0);
  TORCH_CHECK(
      neighbor_matrix.is_cuda() &&
          neighbor_matrix.device() == coord_norm.device() &&
          neighbor_matrix.dim() == 2 &&
          neighbor_matrix.size(0) == n_atoms_i64 &&
          neighbor_matrix.size(1) <= std::numeric_limits<int32_t>::max() &&
          neighbor_matrix.scalar_type() == torch::kInt32,
      "neighbor_matrix must be int32 (N, cap) on the same CUDA device");
  TORCH_CHECK(num_neighbors.is_cuda() &&
                  num_neighbors.device() == coord_norm.device() &&
                  num_neighbors.dim() == 1 &&
                  num_neighbors.size(0) == n_atoms_i64 &&
                  num_neighbors.scalar_type() == torch::kInt32,
              "num_neighbors must be int32 (N,) on the same CUDA device");
  TORCH_CHECK(cell_opt.has_value() == shifts_opt.has_value(),
              "cell and shifts must either both be provided or both omitted");
  const bool periodic = cell_opt.has_value();
  if (periodic) {
    TORCH_CHECK(
        shifts_opt->is_cuda() && shifts_opt->device() == coord_norm.device() &&
            shifts_opt->dim() == 3 && shifts_opt->size(0) == n_atoms_i64 &&
            shifts_opt->size(1) == neighbor_matrix.size(1) &&
            shifts_opt->size(2) == 3 &&
            shifts_opt->scalar_type() == torch::kInt32,
        "shifts must be int32 (N, cap, 3) on the same CUDA device");
  }

  const auto neighbors = neighbor_matrix.contiguous();
  const auto counts = num_neighbors.contiguous();
  const auto shifts = periodic ? shifts_opt->contiguous() : Tensor{};
  const auto launch = [&](int blocks, cudaStream_t stream, int atoms,
                          const auto* coord, const auto* cell,
                          const int32_t* batch, const int64_t* rows, auto out) {
    decode_matrix_kernel<<<blocks, SEARCH_BLOCK_THREADS, 0, stream>>>(
        neighbors.data_ptr<int32_t>(), counts.data_ptr<int32_t>(),
        periodic ? shifts.data_ptr<int32_t>() : nullptr, rows, coord, cell,
        batch, atoms, static_cast<int>(neighbors.size(1)),
        periodic ? cell_opt->size(0) : 0, out);
  };
  return fill_edges(coord_norm, batch_idx, row_ptr, cell_opt, e_valid,
                    write_grad_meta, launch);
}

}  // namespace
}  // namespace deepmd::ragged_neighbors

namespace deepmd::neighbor_matrix {
namespace {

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
}  // namespace deepmd::neighbor_matrix

void deepmd::register_cuda_matrix(torch::Library& cuda) {
  cuda.impl("neighbor_matrix_to_csr_out",
            &deepmd::neighbor_matrix::convert_cuda);
  cuda.impl("neighbor_matrix_offsets",
            &deepmd::ragged_neighbors::scan_num_neighbors_cuda);
  cuda.impl("neighbor_matrix_edges",
            &deepmd::ragged_neighbors::decode_matrix_cuda);
}
