// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>

#include <limits>

#include "device/nv/graph/indexing/exclusive_scan.h"
#include "graph/cell_grid.h"

namespace deepmd::ragged_neighbors {
namespace {

using Grid = graph::CellGrid<int>;

struct CellView {
  const Grid* grids;
  const int* bins;
  const int* offsets;
  const int64_t* atoms;
};

struct CellList {
  at::Tensor grids, bins, offsets, atoms;

  CellView view() const {
    if (!grids.defined()) {
      return {};
    }
    return {static_cast<const Grid*>(grids.data_ptr()), bins.data_ptr<int>(),
            offsets.data_ptr<int>(), atoms.data_ptr<int64_t>()};
  }
};

// Each frame uses at most its atom count in bins. Thus its first atom and
// first bin have the same offset, independent of its lattice or density.
template <class T, bool Periodic>
__global__ void make_grids(int frames,
                           int width,
                           double cutoff,
                           const double* inverse,
                           const int* shifts,
                           const T* bounds,
                           const T* lower,
                           const T* upper,
                           Grid* grids) {
  const int f = blockIdx.x * blockDim.x + threadIdx.x;
  if (f >= frames) {
    return;
  }
  Grid grid{};
  double span[3];
  double scale = cutoff;
  if constexpr (Periodic) {
    // The norm of each reciprocal column is the inverse face distance.
    for (int k = 0; k < 3; ++k) {
      const double* b = inverse + 9 * f + 3 * k;
      span[k] = 1.0 / sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
    }
    scale += bounds[4 * f + 3];
  } else {
    for (int k = 0; k < 3; ++k) {
      grid.origin[k] = lower[3 * f + k];
      span[k] = double(upper[3 * f + k]) - grid.origin[k];
      scale = fmax(scale, span[k]);
    }
  }
  // Account for endpoint rounding and image translation in bin selection
  // only. Count and fill use the same strict distance test as a full scan.
  const double radius = cutoff + 16 * std::numeric_limits<T>::epsilon() * scale;
  grid.subdivide(span, radius, width, Periodic);
  if constexpr (Periodic) {
    for (int k = 0; k < 3; ++k) {
      if (grid.divisions[k] == 1) {
        grid.reach[k] = shifts[3 * f + k];
      }
    }
  }
  grids[f] = grid;
}

template <class T, bool Periodic>
__global__ void bin_atoms(const T* coord,
                          const int64_t* types,
                          const double* inverse,
                          const Grid* grids,
                          int atoms,
                          int width,
                          int* bins,
                          int* keys,
                          int* counts) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= atoms) {
    return;
  }
  if (types[i] < 0) {
    keys[i] = atoms;
    return;
  }
  const int f = i / width;
  const auto& grid = grids[f];
  const T* r = coord + 3LL * i;
  auto* home = bins + 3LL * i;
  int index = 0;
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    double x = r[k];
    if constexpr (Periodic) {
      const double* b = inverse + 9 * f + 3 * k;
      x = r[0] * b[0] + r[1] * b[1] + r[2] * b[2];
    }
    home[k] = grid.bin(x, k);
    index = index * grid.divisions[k] + home[k];
  }
  keys[i] = f * width + index;
  atomicAdd(counts + keys[i], 1);
}

template <class T, bool Periodic>
CellList build_cell_list(const at::Tensor& coord,
                         const at::Tensor& types,
                         int frames,
                         const double* inverse,
                         const int* shifts,
                         const T* bounds,
                         double cutoff,
                         cudaStream_t stream) {
  const int atoms = coord.size(0);
  const int width = atoms / frames;
  const auto options = coord.options().dtype(at::kInt);
  auto grids = at::empty({frames, sizeof(Grid)}, options.dtype(at::kByte));
  auto bins = at::empty({atoms, 3}, options);
  auto keys = at::empty({atoms}, options);
  auto counts = at::zeros({atoms}, options);
  auto offsets = at::empty({int64_t(atoms) + 1}, options);
  at::Tensor lower, upper;
  if constexpr (!Periodic) {
    const auto positions = coord.view({frames, width, 3});
    const auto missing = types.view({frames, width, 1}) < 0;
    const auto inf = std::numeric_limits<T>::infinity();
    lower = positions.masked_fill(missing, inf).amin(1);
    upper = positions.masked_fill(missing, -inf).amax(1);
  }
  auto* grid = static_cast<Grid*>(grids.data_ptr());
  make_grids<T, Periodic><<<1 + (frames - 1) / 128, 128, 0, stream>>>(
      frames, width, cutoff, inverse, shifts, bounds,
      Periodic ? nullptr : lower.data_ptr<T>(),
      Periodic ? nullptr : upper.data_ptr<T>(), grid);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  bin_atoms<T, Periodic><<<1 + (atoms - 1) / 256, 256, 0, stream>>>(
      coord.data_ptr<T>(), types.data_ptr<int64_t>(), inverse, grid, atoms,
      width, bins.data_ptr<int>(), keys.data_ptr<int>(),
      counts.data_ptr<int>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  graph::exclusive_scan(counts, offsets);
  // Equal keys retain source order. Vacancies sort beyond the final offset.
  return {grids, bins, offsets, at::argsort(keys, true, 0, false)};
}

}  // namespace
}  // namespace deepmd::ragged_neighbors
