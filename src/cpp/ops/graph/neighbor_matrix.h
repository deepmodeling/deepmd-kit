// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/ATen.h>

#include <cstdint>
#include <limits>

#include "edge_response.h"

#ifdef __CUDACC__
#define DP_MATRIX_INLINE __host__ __device__ __forceinline__
#else
#define DP_MATRIX_INLINE inline
#endif

namespace deepmd {
namespace neighbor_matrix {

// Each matrix row names a destination. Columns contain flat source indices.
// The view holds no tensor owners and is passed by value to device kernels.
struct Matrix {
  int64_t nodes, width, frames;
  double cutoff2;
  const double* positions;
  const int32_t* frame;
  const int32_t* neighbors;
  const int32_t* counts32;
  const int64_t* counts64;
  const int32_t* shifts;
  const double* cells;
  const bool* periodic;
  const int64_t* types;
  const bool* keep;
  int64_t type_count;

  DP_MATRIX_INLINE int64_t degree(int64_t i) const {
    // A rebuild can report more neighbors than fit in a persistent row.
    // Validate the current count before reading any columns on each replay.
    const int64_t n = counts32 ? counts32[i] : counts64[i];
    if (n >= 0 && n <= width) {
      return n;
    }
#ifdef __CUDA_ARCH__
    // A warp shares a row. Report it once and keep all lanes out of the row.
    if (threadIdx.x % warpSize == 0) {
      CUDA_KERNEL_ASSERT(false &&
                         "MATRIX requires 0 <= num_neighbors <= max_neighbors");
    }
    return 0;
#else
    TORCH_CHECK(false, "Expected MATRIX num_neighbors[", i, "] in [0, ", width,
                "], got ", n, ". Rebuild with sufficient max_neighbors.");
#endif
  }

  // Separate rounding preserves the open-ball decision across host and GPU.
  DP_MATRIX_INLINE static double product(double x, double y) {
#ifdef __CUDA_ARCH__
    return __dmul_rn(x, y);
#else
    volatile double r = x * y;
    return r;
#endif
  }

  DP_MATRIX_INLINE int32_t edge(int64_t i, int64_t col, double* dr) const {
    const int64_t slot = i * width + col;
    const int32_t j = neighbors[slot];
    if (j < 0 || j >= nodes || frame[j] != frame[i]) {
      return -1;
    }
    if (keep) {
      const int64_t a = types[i], b = types[j];
      if (a < 0 || b < 0 || a >= type_count || b >= type_count ||
          !keep[a * type_count + b]) {
        return -1;
      }
    }
    const int64_t f = frame[i];
    if (cells && (f < 0 || f >= frames)) {
      return -1;
    }
    return displacement(i, j, f, slot, positions, shifts, cells, periodic,
                        dr) <= cutoff2
               ? j
               : -1;
  }

  template <typename Shift>
  DP_MATRIX_INLINE static double displacement(int64_t i,
                                              int64_t j,
                                              int64_t f,
                                              int64_t slot,
                                              const double* positions,
                                              const Shift* shifts,
                                              const double* cells,
                                              const bool* periodic,
                                              double* dr) {
    bool image = false;
    double r2 = 0;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      double d = positions[3LL * j + k] - positions[3 * i + k];
      if (shifts && cells) {
#pragma unroll
        for (int axis = 0; axis < 3; ++axis) {
          const auto s = shifts[3 * slot + axis];
          // Unused lattice rows may be undefined for partial periodicity.
          if (s && (!periodic || periodic[3 * f + axis])) {
            image = true;
            d += product(double(s), cells[9 * f + 3 * axis + k]);
          }
        }
      }
      dr[k] = d;
      r2 += product(d, d);
    }
    return i != j || image ? r2 : std::numeric_limits<double>::infinity();
  }
};

struct Storage {
  int64_t slots;
  int32_t* narrow;
  int64_t* wide;
  void* vectors;
  bool single;
  int64_t* row;
  int64_t* total;
  int64_t* dst;
  bool* mask;
  int64_t* src_row;
  int64_t* order;

  DP_MATRIX_INLINE void source(int64_t e, int64_t j) const {
    if (narrow) {
      narrow[e] = static_cast<int32_t>(j);
    } else {
      wide[e] = j;
    }
  }
  DP_MATRIX_INLINE void write(
      int64_t e, int64_t i, int64_t j, const double* dr, bool active) const {
    source(e, j);
    if (dst) {
      dst[e] = i;
      mask[e] = active;
    }
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      if (single) {
        static_cast<float*>(vectors)[3 * e + k] = static_cast<float>(dr[k]);
      } else {
        static_cast<double*>(vectors)[3 * e + k] = dr[k];
      }
    }
  }
};

using Tensor = at::Tensor;
using Optional = c10::optional<Tensor>;

struct Conversion {
  Matrix input;
  Storage output;

  Conversion(const Tensor& pos,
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
    const auto check = [&](const char* name, const Tensor& t,
                           at::ScalarType dtype, at::IntArrayRef shape) {
      graph::check_tensor("neighbor_matrix_to_csr_out", name, t, pos.device(),
                          dtype, shape);
    };
    TORCH_CHECK(
        matrix.dim() == 2 && vectors.dim() == 2 && cutoff > 0,
        "Expected a neighbor matrix, edge vectors and a positive cutoff");
    const int64_t n = matrix.size(0), k = matrix.size(1), s = vectors.size(0);
    const int64_t frames = cell ? cell->size(0) : 0;
    const int64_t nt = keep ? keep->size(0) : 0;
    TORCH_CHECK(n <= std::numeric_limits<int32_t>::max() &&
                    k <= std::numeric_limits<int32_t>::max(),
                "Neighbor matrix dimensions exceed int32");
    check("positions", pos, at::kDouble, {n, 3});
    check("matrix", matrix, at::kInt, {n, k});
    check("batch_idx", batch, at::kInt, {n});
    const bool wide_counts = counts.scalar_type() == at::kLong;
    check("counts", counts, wide_counts ? at::kLong : at::kInt, {n});
    check("types", types, at::kLong, {n});
    if (shifts) {
      check("shifts", *shifts, at::kInt, {n, k, 3});
    }
    if (cell) {
      check("cell", *cell, at::kDouble, {frames, 3, 3});
    }
    if (pbc) {
      check("pbc", *pbc, at::kBool, {frames, 3});
    }
    if (keep) {
      check("keep", *keep, at::kBool, {nt, nt});
    }
    check("row", row, at::kLong, {n + 1});
    check("total", total, at::kLong, {});
    const bool narrow = source.scalar_type() == at::kByte;
    if (narrow) {
      check("source", source, at::kByte, {s, 4});
    } else {
      check("source", source, at::kLong, {s});
    }
    TORCH_CHECK(!narrow || reinterpret_cast<uintptr_t>(source.data_ptr()) %
                                   alignof(int32_t) ==
                               0,
                "Canonical source words must be int32 aligned");
    const bool single = vectors.scalar_type() == at::kFloat;
    check("vectors", vectors, single ? at::kFloat : at::kDouble, {s, 3});
    TORCH_CHECK(
        bool(dst) == bool(mask) && bool(src_row) == bool(order),
        "Destination and mask, and source offsets and order, must be paired");
    if (dst) {
      check("dst", *dst, at::kLong, {s});
      check("mask", *mask, at::kBool, {s});
    }
    if (order) {
      check("src_row", *src_row, at::kLong, {n + 1});
      check("order", *order, at::kLong, {s});
    }
    input = {n,
             k,
             frames,
             cutoff * cutoff,
             pos.data_ptr<double>(),
             batch.data_ptr<int32_t>(),
             matrix.data_ptr<int32_t>(),
             wide_counts ? nullptr : counts.data_ptr<int32_t>(),
             wide_counts ? counts.data_ptr<int64_t>() : nullptr,
             shifts ? shifts->data_ptr<int32_t>() : nullptr,
             cell ? cell->data_ptr<double>() : nullptr,
             pbc ? pbc->data_ptr<bool>() : nullptr,
             types.data_ptr<int64_t>(),
             keep ? keep->data_ptr<bool>() : nullptr,
             nt};
    output = {s,
              narrow ? static_cast<int32_t*>(source.data_ptr()) : nullptr,
              narrow ? nullptr : source.data_ptr<int64_t>(),
              vectors.data_ptr(),
              single,
              row.data_ptr<int64_t>(),
              total.data_ptr<int64_t>(),
              dst ? dst->data_ptr<int64_t>() : nullptr,
              mask ? mask->data_ptr<bool>() : nullptr,
              src_row ? src_row->data_ptr<int64_t>() : nullptr,
              order ? order->data_ptr<int64_t>() : nullptr};
  }
};
}  // namespace neighbor_matrix
}  // namespace deepmd
#undef DP_MATRIX_INLINE
