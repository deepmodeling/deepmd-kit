// SPDX-License-Identifier: LGPL-3.0-or-later
// Model-agnostic native-ragged CUDA neighbor-graph construction kernels.
//   - One- and two-level warp scans compute exclusive offsets and an
//     optional maximum.
//   - Fused per-frame FP64 cell inversion, shift-range computation, unit-cell
//     circumsphere computation, and batch metadata reduction into one 56-byte
//     D2H summary.
//   - Fused per-atom batch_idx assignment, phantom-atom detection, and exact
//     in-cell periodic coordinate wrapping directly on flat ragged (N, 3).
//   - Warp-per-atom two-pass CSR neighbor search (count -> exclusive scan ->
//     lock-free ballot/popc fill) emits destination-sorted edges. Installed
//     operations share one cell list between passes for wide frames.
//   - Fused warp-per-atom decode kernel converting nvalchemiops dense
//     (N, cap) neighbor matrices directly into destination-sorted NeighborGraph
//     edge tensors for large-frame batches.

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <torch/library.h>
#include <torch/types.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>
#include <type_traits>

#include "cell_list.cuh"
#include "device/nv/math/reduction.cuh"
#include "device/nv/registration.h"
#include "edge_force_virial.h"
#include "exclusive_scan.h"
#include "frame_graph.h"
#include "graph/canonical_frame.h"

namespace deepmd {
namespace ragged_nv_graph {
namespace {

using at::Tensor;

constexpr int WARP_SIZE = 32;
constexpr unsigned FULL_MASK = 0xFFFFFFFFu;
constexpr int WARPS_PER_BLOCK = 4;
constexpr int SEARCH_BLOCK_THREADS = WARPS_PER_BLOCK * WARP_SIZE;

// Crossover limits for native two-pass CSR search vs nvalchemiops fallback.
constexpr int NATIVE_MAX_ATOMS_PBC = 512;
constexpr int NATIVE_MAX_ATOMS_NOPBC = 1024;
constexpr int NATIVE_MAX_BATCHED_ATOMS = 8192;
constexpr int64_t NATIVE_MAX_WORK_PBC = 32768;

// One host transfer supplies the batch summary consumed by ragged.py.
enum MetaSlot : int {
  kWidest,
  kPhantom,
  kMaxWork,
  kSearch,
  kErrors,
  kMaxHalfShifts,
  kEdgeCount,
  kMetaSize,
};

enum SearchMode : unsigned long long {
  kMatrix = 0,  // Also the zero-initialized result for an empty batch.
  kNative = 1,
  kNativeDoubleSquare = 2,
};

enum SearchError : unsigned long long {
  kInvalidCellOrShift = 1,
  kCountMismatch = 2,
  kNegativeCount = 4,
  kInvalidType = 8,
};

// === Warp reduction helpers ===

__device__ __forceinline__ uint64_t warp_reduce_max_u64(uint64_t val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    uint64_t other = __shfl_xor_sync(FULL_MASK, val, offset);
    if (other > val) {
      val = other;
    }
  }
  return val;
}

__device__ __forceinline__ uint64_t warp_reduce_or_u64(uint64_t val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val |= __shfl_xor_sync(FULL_MASK, val, offset);
  }
  return val;
}

template <bool PERIODIC>
__device__ __forceinline__ bool can_run_native_meta(
    const unsigned long long* meta, int n_atoms) {
  if (meta[kPhantom] != 0ULL || meta[kErrors] != 0ULL) {
    return false;
  }
  // A matrix search pads every row and schedules every frame for the
  // widest one. On a batch with multiple populated frames the native
  // traversal instead pays for each frame's own width, up to the point
  // where the quadratic search loses to spatial subdivision.
  const auto widest = meta[kWidest];
  const bool batched = widest < static_cast<unsigned>(n_atoms) &&
                       widest <= NATIVE_MAX_BATCHED_ATOMS;
  if constexpr (PERIODIC) {
    // Allow the nearest 3 x 3 x 3 image stencil even for a wide frame.
    // Bound the work of thin or skewed cells independently of batch size.
    return (batched || widest <= NATIVE_MAX_ATOMS_PBC) &&
           meta[kMaxWork] <=
               max(27ULL * widest,
                   static_cast<unsigned long long>(NATIVE_MAX_WORK_PBC));
  } else {
    return batched || widest <= NATIVE_MAX_ATOMS_NOPBC;
  }
}

// Store one reciprocal column and bound its integer image range.
__device__ __forceinline__ double reciprocal_column(
    double* out, double x, double y, double z, double inv_vol, double rcut) {
  const double bx = x * inv_vol;
  const double by = y * inv_vol;
  const double bz = z * inv_vol;
  out[0] = bx;
  out[1] = by;
  out[2] = bz;
  const double norm = sqrt(bx * bx + by * by + bz * bz);
  return rcut > 0.0 ? ceil(norm * rcut + 1e-9) : 0.0;
}

template <typename scalar_t, typename NNodeT, bool PERIODIC>
__global__ void __launch_bounds__(256, 2)
    frame_meta_kernel(const NNodeT* __restrict__ n_node,
                      const int32_t* __restrict__ batch_ptr,
                      const scalar_t* __restrict__ cell,
                      int nf,
                      int n_atoms,
                      double rcut,
                      double* __restrict__ inv_cell,
                      int32_t* __restrict__ shift_range,
                      int32_t* __restrict__ num_half_shifts,
                      scalar_t* __restrict__ cell_bound,
                      unsigned long long* __restrict__ meta) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp_id = tid >> 5;
  const int f = blockIdx.x * blockDim.x + tid;

  uint64_t l_widest = 0;
  uint64_t l_max_work = 0;
  uint64_t l_max_half_sh = 0;
  uint64_t l_bad = 0;

  if (f < nf) {
    const int64_t n_f = static_cast<int64_t>(n_node[f]);
    // Validate each compact interval against its original count. A wrapped
    // prefix can have the expected terminal value but an invalid interior.
    const int64_t begin = batch_ptr[f];
    const int64_t end = batch_ptr[f + 1];
    if (n_f < 0) {
      l_bad |= kNegativeCount;
    } else if (begin < 0 || end > n_atoms || end - begin != n_f ||
               (f == nf - 1 && end != n_atoms)) {
      l_bad |= kCountMismatch;
    } else {
      l_widest = static_cast<uint64_t>(n_f);
    }

    if constexpr (PERIODIC) {
      const scalar_t* c = cell + static_cast<int64_t>(f) * 9;
      const double a0x = static_cast<double>(c[0]);
      const double a0y = static_cast<double>(c[1]);
      const double a0z = static_cast<double>(c[2]);
      const double a1x = static_cast<double>(c[3]);
      const double a1y = static_cast<double>(c[4]);
      const double a1z = static_cast<double>(c[5]);
      const double a2x = static_cast<double>(c[6]);
      const double a2y = static_cast<double>(c[7]);
      const double a2z = static_cast<double>(c[8]);

      const double c0x = a1y * a2z - a1z * a2y;
      const double c0y = a1z * a2x - a1x * a2z;
      const double c0z = a1x * a2y - a1y * a2x;
      const double vol = a0x * c0x + a0y * c0y + a0z * c0z;
      const double inv_vol = (vol != 0.0) ? (1.0 / vol) : 0.0;
      if (!isfinite(vol) || vol == 0.0 || !isfinite(inv_vol)) {
        l_bad |= kInvalidCellOrShift;
        double* inv_out = inv_cell + static_cast<int64_t>(f) * 9;
#pragma unroll
        for (int k = 0; k < 9; ++k) {
          inv_out[k] = 0.0;
        }
        const int64_t f3 = static_cast<int64_t>(f) * 3;
        const int64_t f4 = static_cast<int64_t>(f) * 4;
        shift_range[f3 + 0] = 0;
        shift_range[f3 + 1] = 0;
        shift_range[f3 + 2] = 0;
        num_half_shifts[f] = 1;
        cell_bound[f4 + 0] = scalar_t(0);
        cell_bound[f4 + 1] = scalar_t(0);
        cell_bound[f4 + 2] = scalar_t(0);
        cell_bound[f4 + 3] = scalar_t(0);
      } else {
        double* inv_out = inv_cell + static_cast<int64_t>(f) * 9;
        // Compute reciprocal columns b_k = c_k / vol sequentially to minimize
        // live FP64 register pressure.
        const double sr0_d =
            reciprocal_column(inv_out, c0x, c0y, c0z, inv_vol, rcut);
        const double sr1_d = reciprocal_column(
            inv_out + 3, a2y * a0z - a2z * a0y, a2z * a0x - a2x * a0z,
            a2x * a0y - a2y * a0x, inv_vol, rcut);
        const double sr2_d = reciprocal_column(
            inv_out + 6, a0y * a1z - a0z * a1y, a0z * a1x - a0x * a1z,
            a0x * a1y - a0y * a1x, inv_vol, rcut);

        const int64_t f3 = static_cast<int64_t>(f) * 3;
        if (!isfinite(sr0_d) || !isfinite(sr1_d) || !isfinite(sr2_d) ||
            sr0_d > 1e5 || sr1_d > 1e5 || sr2_d > 1e5) {
          l_bad |= kInvalidCellOrShift;
          shift_range[f3 + 0] = 0;
          shift_range[f3 + 1] = 0;
          shift_range[f3 + 2] = 0;
          num_half_shifts[f] = 1;
        } else {
          const int64_t s0 = static_cast<int64_t>(sr0_d);
          const int64_t s1 = static_cast<int64_t>(sr1_d);
          const int64_t s2 = static_cast<int64_t>(sr2_d);
          shift_range[f3 + 0] = static_cast<int32_t>(s0);
          shift_range[f3 + 1] = static_cast<int32_t>(s1);
          shift_range[f3 + 2] = static_cast<int32_t>(s2);

          const int64_t k1 = 2 * s1 + 1;
          const int64_t k2 = 2 * s2 + 1;
          const int64_t total_sh = (2 * s0 + 1) * k1 * k2;
          const int64_t half_sh = s0 * k1 * k2 + s1 * k2 + s2 + 1;
          if (half_sh > static_cast<int64_t>(INT32_MAX)) {
            l_bad |= kInvalidCellOrShift;
            num_half_shifts[f] = 1;
          } else {
            num_half_shifts[f] = static_cast<int32_t>(half_sh);
          }
          l_max_half_sh = static_cast<uint64_t>(half_sh);
          if (n_f > 0) {
            l_max_work =
                static_cast<uint64_t>(n_f) * static_cast<uint64_t>(total_sh);
          }
        }

        // Exact circumsphere of the unit parallelepiped [0, 1]^3:
        // center = 0.5*(a0 + a1 + a2), radius = 0.5 * max(|a0 +/- a1 +/- a2|).
        const double chx = 0.5 * (a0x + a1x + a2x);
        const double chy = 0.5 * (a0y + a1y + a2y);
        const double chz = 0.5 * (a0z + a1z + a2z);
        double max_diag_sq = 0.0;
        {
          const double dx = a0x + a1x + a2x, dy = a0y + a1y + a2y,
                       dz = a0z + a1z + a2z;
          max_diag_sq = max(max_diag_sq, dx * dx + dy * dy + dz * dz);
        }
        {
          const double dx = a0x + a1x - a2x, dy = a0y + a1y - a2y,
                       dz = a0z + a1z - a2z;
          max_diag_sq = max(max_diag_sq, dx * dx + dy * dy + dz * dz);
        }
        {
          const double dx = a0x - a1x + a2x, dy = a0y - a1y + a2y,
                       dz = a0z - a1z + a2z;
          max_diag_sq = max(max_diag_sq, dx * dx + dy * dy + dz * dz);
        }
        {
          const double dx = a0x - a1x - a2x, dy = a0y - a1y - a2y,
                       dz = a0z - a1z - a2z;
          max_diag_sq = max(max_diag_sq, dx * dx + dy * dy + dz * dz);
        }
        const double r_cell = 0.5 * sqrt(max_diag_sq) * (1.0 + 1e-4) + 1e-3;
        const int64_t f4 = static_cast<int64_t>(f) * 4;
        cell_bound[f4 + 0] = static_cast<scalar_t>(chx);
        cell_bound[f4 + 1] = static_cast<scalar_t>(chy);
        cell_bound[f4 + 2] = static_cast<scalar_t>(chz);
        cell_bound[f4 + 3] = static_cast<scalar_t>(r_cell);
      }
    }
  }

  l_widest = warp_reduce_max_u64(l_widest);
  l_bad = warp_reduce_or_u64(l_bad);
  if constexpr (PERIODIC) {
    l_max_work = warp_reduce_max_u64(l_max_work);
    l_max_half_sh = warp_reduce_max_u64(l_max_half_sh);
  }

  __shared__ uint64_t s_widest[8];
  __shared__ uint64_t s_bad[8];
  __shared__ uint64_t s_work[8];
  __shared__ uint64_t s_hsh[8];

  if (lane == 0) {
    s_widest[warp_id] = l_widest;
    s_bad[warp_id] = l_bad;
    if constexpr (PERIODIC) {
      s_work[warp_id] = l_max_work;
      s_hsh[warp_id] = l_max_half_sh;
    }
  }
  __syncthreads();

  if (warp_id == 0) {
    uint64_t w0 = (lane < 8) ? s_widest[lane] : 0ULL;
    uint64_t b0 = (lane < 8) ? s_bad[lane] : 0ULL;
    w0 = warp_reduce_max_u64(w0);
    b0 = warp_reduce_or_u64(b0);
    if (lane == 0) {
      if (w0 > 0ULL) {
        atomicMax(&meta[kWidest], static_cast<unsigned long long>(w0));
      }
      if (b0 != 0ULL) {
        atomicOr(&meta[kErrors], static_cast<unsigned long long>(b0));
      }
    }
    if constexpr (PERIODIC) {
      uint64_t wk = (lane < 8) ? s_work[lane] : 0ULL;
      uint64_t hsh = (lane < 8) ? s_hsh[lane] : 0ULL;
      wk = warp_reduce_max_u64(wk);
      hsh = warp_reduce_max_u64(hsh);
      if (lane == 0) {
        if (wk > 0ULL) {
          atomicMax(&meta[kMaxWork], static_cast<unsigned long long>(wk));
        }
        if (hsh > 0ULL) {
          atomicMax(&meta[kMaxHalfShifts],
                    static_cast<unsigned long long>(hsh));
        }
      }
    }
  }
}

// === Per-atom batch_idx, phantom check, and periodic coordinate wrap ===

template <typename scalar_t, typename AtypeT, bool PERIODIC, bool WRITE_WRAP>
__global__ void __launch_bounds__(256)
    prep_atoms_and_wrap_kernel(const scalar_t* __restrict__ coord,
                               const AtypeT* __restrict__ atype,
                               const int32_t* __restrict__ batch_ptr,
                               const scalar_t* __restrict__ cell,
                               const double* __restrict__ inv_cell,
                               int n_atoms,
                               int nf,
                               int32_t* __restrict__ batch_idx,
                               scalar_t* __restrict__ coord_norm,
                               double* __restrict__ wrap_shift,
                               int64_t type_count,
                               unsigned long long* __restrict__ meta) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int lane = threadIdx.x & 31;

  bool is_phantom = false;
  if (i < n_atoms) {
    const int f = resolve_node_frame(i, nf, batch_ptr);
    batch_idx[i] = f;

    is_phantom = (atype[i] < static_cast<AtypeT>(0));
    if (type_count && (atype[i] < -1 || atype[i] >= type_count)) {
      atomicOr(&meta[kErrors], static_cast<unsigned long long>(kInvalidType));
    }

    if constexpr (PERIODIC) {
      const int64_t i3 = static_cast<int64_t>(i) * 3;
      const scalar_t rx = coord[i3 + 0];
      const scalar_t ry = coord[i3 + 1];
      const scalar_t rz = coord[i3 + 2];
      const double* inv_c = inv_cell + static_cast<int64_t>(f) * 9;
      const double rxd = static_cast<double>(rx);
      const double ryd = static_cast<double>(ry);
      const double rzd = static_cast<double>(rz);

      const double w0 = floor(rxd * inv_c[0] + ryd * inv_c[1] + rzd * inv_c[2]);
      const double w1 = floor(rxd * inv_c[3] + ryd * inv_c[4] + rzd * inv_c[5]);
      const double w2 = floor(rxd * inv_c[6] + ryd * inv_c[7] + rzd * inv_c[8]);

      const scalar_t* c = cell + static_cast<int64_t>(f) * 9;
      const double nx = rxd - (w0 * static_cast<double>(c[0]) +
                               w1 * static_cast<double>(c[3]) +
                               w2 * static_cast<double>(c[6]));
      const double ny = ryd - (w0 * static_cast<double>(c[1]) +
                               w1 * static_cast<double>(c[4]) +
                               w2 * static_cast<double>(c[7]));
      const double nz = rzd - (w0 * static_cast<double>(c[2]) +
                               w1 * static_cast<double>(c[5]) +
                               w2 * static_cast<double>(c[8]));
      coord_norm[i3 + 0] = static_cast<scalar_t>(nx);
      coord_norm[i3 + 1] = static_cast<scalar_t>(ny);
      coord_norm[i3 + 2] = static_cast<scalar_t>(nz);
      if constexpr (WRITE_WRAP) {
        wrap_shift[i3 + 0] = w0;
        wrap_shift[i3 + 1] = w1;
        wrap_shift[i3 + 2] = w2;
      }
    }
  }

  if (__any_sync(FULL_MASK, is_phantom) && lane == 0) {
    atomicOr(&meta[kPhantom], 1ULL);
  }
}

// === Shared pair-displacement helpers (identical across count and fill) ===

template <typename scalar_t>
__device__ __forceinline__ bool eval_pair_pbc(
    const scalar_t* __restrict__ coord_norm,
    int j,
    scalar_t rx,
    scalar_t ry,
    scalar_t rz,
    scalar_t svx,
    scalar_t svy,
    scalar_t svz,
    scalar_t rcut_sq,
    scalar_t& dx,
    scalar_t& dy,
    scalar_t& dz) {
  const int64_t j3 = static_cast<int64_t>(j) * 3;
  dx = (coord_norm[j3 + 0] - rx) + svx;
  dy = (coord_norm[j3 + 1] - ry) + svy;
  dz = (coord_norm[j3 + 2] - rz) + svz;
  return (dx * dx + dy * dy + dz * dz) < rcut_sq;
}

template <typename scalar_t>
__device__ __forceinline__ bool eval_pair_nopbc(
    const scalar_t* __restrict__ coord_norm,
    int j,
    scalar_t rx,
    scalar_t ry,
    scalar_t rz,
    scalar_t rcut_sq,
    scalar_t& dx,
    scalar_t& dy,
    scalar_t& dz) {
  const int64_t j3 = static_cast<int64_t>(j) * 3;
  dx = coord_norm[j3 + 0] - rx;
  dy = coord_norm[j3 + 1] - ry;
  dz = coord_norm[j3 + 2] - rz;
  return (dx * dx + dy * dy + dz * dz) < rcut_sq;
}

// The naive search squares the FP64 radius before rounding. The cell list
// rounds the radius to the coordinate dtype before squaring it.
template <class T>
struct Cutoff {
  T radius, square_fp64;

  explicit Cutoff(double value)
      : radius(static_cast<T>(value)),
        square_fp64(static_cast<T>(value * value)) {}

  __host__ __device__ T squared(bool in_double) const {
    return in_double ? square_fp64 : radius * radius;
  }
};

// The count and fill passes visit the same warp-wide batches of candidates.
// A lane without a candidate still participates in every ballot of the batch.
template <bool PERIODIC, typename scalar_t, class Visit>
__device__ __forceinline__ void visit_neighbors(
    int i,
    const scalar_t* __restrict__ coord_norm,
    const int32_t* __restrict__ batch_idx,
    const int32_t* __restrict__ batch_ptr,
    const scalar_t* __restrict__ cell,
    const int32_t* __restrict__ shift_range,
    const scalar_t* __restrict__ cell_bound,
    scalar_t rcut,
    scalar_t rcut_sq,
    const int64_t* types,
    CellView cells,
    const Visit& visit) {
  // A padded batch keeps its original row numbers in both CSR views.
  if (types && types[i] < 0) {
    return;
  }
  const int lane = threadIdx.x % WARP_SIZE;
  const int f = batch_idx[i];
  const int start = batch_ptr[f];
  const int n_f = batch_ptr[f + 1] - start;
  const int64_t i3 = static_cast<int64_t>(i) * 3;
  const scalar_t rx = coord_norm[i3 + 0];
  const scalar_t ry = coord_norm[i3 + 1];
  const scalar_t rz = coord_norm[i3 + 2];

  // A contiguous span denotes either a bucket of source indices or a
  // complete frame in input order. Only the candidate enumeration differs.
  const auto span = [&](int begin, int end, int ix, int iy, int iz, scalar_t sx,
                        scalar_t sy, scalar_t sz) {
    const bool primary = ix == 0 && iy == 0 && iz == 0;
    for (int64_t base = begin; base < end; base += WARP_SIZE) {
      const auto slot = base + lane;
      scalar_t dx = 0, dy = 0, dz = 0;
      int j = 0;
      bool hit = false;
      if (slot < end) {
        j = cells.atoms ? cells.atoms[slot] : slot;
        if (!(primary && i == j)) {
          if constexpr (PERIODIC) {
            hit = eval_pair_pbc(coord_norm, j, rx, ry, rz, sx, sy, sz, rcut_sq,
                                dx, dy, dz);
          } else {
            hit =
                eval_pair_nopbc(coord_norm, j, rx, ry, rz, rcut_sq, dx, dy, dz);
          }
        }
      }
      visit(hit && (!types || types[j] >= 0), j, f, dx, dy, dz, ix, iy, iz);
    }
  };

  if (cells.grids) {
    const auto visit_bin = [&](int index, int ix, int iy, int iz) {
      scalar_t shift[3] = {};
      if constexpr (PERIODIC) {
        const auto* c = cell + int64_t(f) * 9;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
          shift[k] = ix * c[k] + iy * c[3 + k] + iz * c[6 + k];
        }
      }
      const int bin = start + index;
      span(cells.offsets[bin], cells.offsets[bin + 1], ix, iy, iz, shift[0],
           shift[1], shift[2]);
    };
    cells.grids[f].visit(cells.bins + i3, PERIODIC, visit_bin);
    return;
  }

  if constexpr (!PERIODIC) {
    span(start, start + n_f, 0, 0, 0, 0, 0, 0);
  } else {
    const scalar_t* c = cell + static_cast<int64_t>(f) * 9;
    const scalar_t a0x = c[0], a0y = c[1], a0z = c[2];
    const scalar_t a1x = c[3], a1y = c[4], a1z = c[5];
    const scalar_t a2x = c[6], a2y = c[7], a2z = c[8];
    const int64_t f3 = static_cast<int64_t>(f) * 3;
    const int64_t f4 = static_cast<int64_t>(f) * 4;
    const int sx = shift_range[f3 + 0];
    const int sy = shift_range[f3 + 1];
    const int sz = shift_range[f3 + 2];
    const scalar_t chx = cell_bound[f4 + 0];
    const scalar_t chy = cell_bound[f4 + 1];
    const scalar_t chz = cell_bound[f4 + 2];
    const scalar_t bound = rcut + cell_bound[f4 + 3];
    const scalar_t bound_sq = bound * bound;

    // Narrow frames distribute shifts across lanes. Wider frames distribute
    // atoms across lanes for each shift, preserving the order of both layouts.
    if (n_f < WARP_SIZE) {
      const int dy_size = 2 * sy + 1;
      const int dz_size = 2 * sz + 1;
      const int total_sh = (2 * sx + 1) * dy_size * dz_size;
      for (int s_base = 0; s_base < total_sh; s_base += WARP_SIZE) {
        const int s = s_base + lane;
        bool active = false;
        bool zero_sh = false;
        int ix = 0, iy = 0, iz = 0;
        scalar_t svx = 0, svy = 0, svz = 0;
        if (s < total_sh) {
          int rem = s;
          iz = (rem % dz_size) - sz;
          rem /= dz_size;
          iy = (rem % dy_size) - sy;
          ix = (rem / dy_size) - sx;
          const scalar_t fx = static_cast<scalar_t>(ix);
          const scalar_t fy = static_cast<scalar_t>(iy);
          const scalar_t fz = static_cast<scalar_t>(iz);
          svx = fx * a0x + fy * a1x + fz * a2x;
          svy = fx * a0y + fy * a1y + fz * a2y;
          svz = fx * a0z + fy * a1z + fz * a2z;
          const scalar_t cdx = (chx - rx) + svx;
          const scalar_t cdy = (chy - ry) + svy;
          const scalar_t cdz = (chz - rz) + svz;
          active = (cdx * cdx + cdy * cdy + cdz * cdz) <= bound_sq;
          zero_sh = (ix == 0 && iy == 0 && iz == 0);
        }
        if (__ballot_sync(FULL_MASK, active) == 0u) {
          continue;
        }
        for (int j_loc = 0; j_loc < n_f; ++j_loc) {
          const int j = start + j_loc;
          scalar_t dx = 0, dy = 0, dz = 0;
          bool hit = false;
          if (active && !(zero_sh && j == i)) {
            hit = eval_pair_pbc(coord_norm, j, rx, ry, rz, svx, svy, svz,
                                rcut_sq, dx, dy, dz);
          }
          visit(hit && (!types || types[j] >= 0), j, f, dx, dy, dz, ix, iy, iz);
        }
      }
    } else {
      for (int ix = -sx; ix <= sx; ++ix) {
        const scalar_t fx = static_cast<scalar_t>(ix);
        const scalar_t x0 = fx * a0x;
        const scalar_t y0 = fx * a0y;
        const scalar_t z0 = fx * a0z;
        for (int iy = -sy; iy <= sy; ++iy) {
          const scalar_t fy = static_cast<scalar_t>(iy);
          const scalar_t x1 = x0 + fy * a1x;
          const scalar_t y1 = y0 + fy * a1y;
          const scalar_t z1 = z0 + fy * a1z;
          for (int iz = -sz; iz <= sz; ++iz) {
            const scalar_t fz = static_cast<scalar_t>(iz);
            const scalar_t svx = x1 + fz * a2x;
            const scalar_t svy = y1 + fz * a2y;
            const scalar_t svz = z1 + fz * a2z;
            const scalar_t cdx = (chx - rx) + svx;
            const scalar_t cdy = (chy - ry) + svy;
            const scalar_t cdz = (chz - rz) + svz;
            if ((cdx * cdx + cdy * cdy + cdz * cdz) > bound_sq) {
              continue;
            }
            span(start, start + n_f, ix, iy, iz, svx, svy, svz);
          }
        }
      }
    }
  }
}

// === Native ragged Pass 1: warp-per-atom neighbor count ===

template <typename scalar_t, bool PERIODIC>
__global__ void __launch_bounds__(SEARCH_BLOCK_THREADS, 4)
    ragged_count_neighbors_kernel(const scalar_t* __restrict__ coord_norm,
                                  const int32_t* __restrict__ batch_idx,
                                  const int32_t* __restrict__ batch_ptr,
                                  const scalar_t* __restrict__ cell,
                                  const int32_t* __restrict__ shift_range,
                                  const scalar_t* __restrict__ cell_bound,
                                  unsigned long long* __restrict__ meta,
                                  int n_atoms,
                                  Cutoff<scalar_t> cutoff,
                                  int64_t cell_list_threshold,
                                  const int64_t* types,
                                  CellView cells,
                                  int32_t* __restrict__ deg) {
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int i = blockIdx.x * WARPS_PER_BLOCK + warp_in_blk;
  if (i >= n_atoms) {
    return;
  }

  // An installed frame operator owns the complete search. Its destination
  // degree, warp iterator and image stencil must all fit in signed int32.
  const auto limit = static_cast<unsigned long long>(INT32_MAX - WARP_SIZE);
  const bool overflow = meta[kMaxWork] > limit || meta[kWidest] > limit;
  if (types ? (meta[kErrors] || overflow)
            : !can_run_native_meta<PERIODIC>(meta, n_atoms)) {
    if (i == 0 && lane == 0) {
      meta[kSearch] = kMatrix;
    }
    if (lane == 0) {
      deg[i] = 0;
    }
    return;
  }

  const bool naive = static_cast<int64_t>(meta[kWidest]) < cell_list_threshold;
  if (i == 0 && lane == 0) {
    meta[kSearch] = naive ? kNativeDoubleSquare : kNative;
  }
  int count = 0;
  visit_neighbors<PERIODIC>(i, coord_norm, batch_idx, batch_ptr, cell,
                            shift_range, cell_bound, cutoff.radius,
                            cutoff.squared(naive), types, cells,
                            [&](bool hit, int, int, scalar_t, scalar_t,
                                scalar_t, int, int, int) { count += hit; });
  count = deepmd::warp_reduce(count);
  if (lane == 0) {
    deg[i] = count;
  }
}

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

// === Native ragged Pass 2: lock-free warp-ballot CSR fill ===

template <typename scalar_t, bool PERIODIC, bool WRITE_GRAD_META>
__global__ void __launch_bounds__(SEARCH_BLOCK_THREADS, 4)
    ragged_fill_neighbors_kernel(
        const scalar_t* __restrict__ coord_norm,
        const int32_t* __restrict__ batch_idx,
        const int32_t* __restrict__ batch_ptr,
        const scalar_t* __restrict__ cell,
        const int32_t* __restrict__ shift_range,
        const scalar_t* __restrict__ cell_bound,
        const int64_t* __restrict__ row_ptr,
        int n_atoms,
        int64_t frames,
        Cutoff<scalar_t> cutoff,
        bool square_in_double,
        const int64_t* types,
        CellView cells,
        DynamicEdges<scalar_t, PERIODIC, WRITE_GRAD_META> out) {
  out.guards();
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int i = blockIdx.x * WARPS_PER_BLOCK + warp_in_blk;
  if (i >= n_atoms) {
    return;
  }

  int64_t out_pos = out.row_start(row_ptr, i, n_atoms);
  const int64_t out_end = row_ptr[i + 1];
  if (out_pos == out_end) {
    return;
  }
  const int frame = batch_idx[i];
  CUDA_KERNEL_ASSERT(frame >= 0 && frame < frames);
  CUDA_KERNEL_ASSERT(batch_ptr[frame] >= 0 && batch_ptr[frame] <= i &&
                     batch_ptr[frame + 1] > i &&
                     batch_ptr[frame + 1] <= n_atoms);

  visit_neighbors<PERIODIC>(
      i, coord_norm, batch_idx, batch_ptr, cell, shift_range, cell_bound,
      cutoff.radius, cutoff.squared(square_in_double), types, cells,
      [&](bool hit, int j, int frame, scalar_t dx, scalar_t dy, scalar_t dz,
          int ix, int iy, int iz) {
        const unsigned mask = __ballot_sync(FULL_MASK, hit);
        if (hit) {
          const int64_t e = out_pos + __popc(mask & ((1u << lane) - 1u));
          CUDA_KERNEL_ASSERT(e < out_end);
          out.write(e, i, j, frame, dx, dy, dz, ix, iy, iz);
        }
        out_pos += __popc(mask);
      });
  CUDA_KERNEL_ASSERT(out_pos == out_end);
}

// === Path 2: Fused warp-per-atom decode of nvalchemiops dense matrix ===

template <typename scalar_t, bool PERIODIC, bool WRITE_GRAD_META>
__global__ void __launch_bounds__(SEARCH_BLOCK_THREADS) decode_nv_matrix_kernel(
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

template <typename Launch>
void dispatch_bool(bool value, const Launch& launch) {
  if (value) {
    launch(std::true_type{});
  } else {
    launch(std::false_type{});
  }
}

// === Host dispatch wrappers ===

template <typename scalar_t, bool PERIODIC>
void launch_prep_and_count_typed(const torch::Tensor& coord,
                                 const torch::Tensor& atype,
                                 const torch::Tensor& n_node,
                                 const torch::Tensor& cell,
                                 double rcut,
                                 bool write_wrap,
                                 torch::Tensor& batch_idx,
                                 torch::Tensor& batch_ptr,
                                 torch::Tensor& coord_norm,
                                 torch::Tensor& wrap_shift,
                                 torch::Tensor& shift_range,
                                 torch::Tensor& num_half_shifts,
                                 torch::Tensor& cell_bound,
                                 torch::Tensor& row_ptr,
                                 torch::Tensor& meta_dev,
                                 int64_t cell_list_threshold,
                                 int64_t type_count,
                                 CellList* cells,
                                 cudaStream_t stream) {
  const int n_atoms = static_cast<int>(coord.size(0));
  const int nf = static_cast<int>(n_node.size(0));
  const auto i32_opts = coord.options().dtype(torch::kInt32);
  const auto f64_opts = coord.options().dtype(torch::kFloat64);

  // Step 1. Exclusive scan of n_node -> batch_ptr (nf + 1,) int32.
  if (nf == 0) {
    batch_ptr.zero_();
    row_ptr.zero_();
    if (n_atoms > 0) {
      meta_dev.select(0, kErrors).fill_(static_cast<int64_t>(kCountMismatch));
      batch_idx.zero_();
      if constexpr (PERIODIC) {
        coord_norm.zero_();
        if (write_wrap) {
          wrap_shift.zero_();
        }
      }
    }
    return;
  }
  graph::exclusive_scan(n_node, batch_ptr);

  // Step 2. Frame metadata, FP64 cell inverse, shift ranges, circumspheres.
  torch::Tensor inv_cell;
  double* inv_cell_ptr = nullptr;
  const scalar_t* cell_ptr = nullptr;
  int32_t* shift_range_ptr = nullptr;
  int32_t* num_half_ptr = nullptr;
  scalar_t* cell_bound_ptr = nullptr;
  if constexpr (PERIODIC) {
    inv_cell = at::empty({nf, 9}, f64_opts);
    inv_cell_ptr = inv_cell.data_ptr<double>();
    cell_ptr = cell.data_ptr<scalar_t>();
    shift_range_ptr = shift_range.data_ptr<int32_t>();
    num_half_ptr = num_half_shifts.data_ptr<int32_t>();
    cell_bound_ptr = cell_bound.data_ptr<scalar_t>();
  }

  auto* meta_u64 =
      reinterpret_cast<unsigned long long*>(meta_dev.data_ptr<int64_t>());
  const int frame_blocks = 1 + (nf - 1) / 256;
  const auto frame_meta = [&](auto index) {
    using Count = decltype(index);
    frame_meta_kernel<scalar_t, Count, PERIODIC>
        <<<frame_blocks, 256, 0, stream>>>(
            n_node.data_ptr<Count>(), batch_ptr.data_ptr<int32_t>(), cell_ptr,
            nf, n_atoms, rcut, inv_cell_ptr, shift_range_ptr, num_half_ptr,
            cell_bound_ptr, meta_u64);
  };
  if (n_node.scalar_type() == torch::kInt64) {
    frame_meta(int64_t{});
  } else {
    frame_meta(int32_t{});
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  if (n_atoms == 0) {
    row_ptr.zero_();
    return;
  }

  // Step 3. Per-atom batch_idx, phantom check, and periodic wrap.
  const int atom_blocks = 1 + (n_atoms - 1) / 256;
  scalar_t* coord_norm_ptr = coord_norm.data_ptr<scalar_t>();
  double* wrap_ptr =
      (PERIODIC && write_wrap) ? wrap_shift.data_ptr<double>() : nullptr;

  auto launch_prep = [&](auto dummy_atype) {
    using AtypeT = decltype(dummy_atype);
    const auto launch = [&](auto wrap) {
      prep_atoms_and_wrap_kernel<scalar_t, AtypeT, PERIODIC,
                                 decltype(wrap)::value>
          <<<atom_blocks, 256, 0, stream>>>(
              coord.data_ptr<scalar_t>(), atype.data_ptr<AtypeT>(),
              batch_ptr.data_ptr<int32_t>(), cell_ptr, inv_cell_ptr, n_atoms,
              nf, batch_idx.data_ptr<int32_t>(),
              PERIODIC ? coord_norm_ptr : nullptr, wrap_ptr, type_count,
              meta_u64);
    };
    if constexpr (PERIODIC) {
      dispatch_bool(write_wrap, launch);
    } else {
      launch(std::false_type{});
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  };

  if (atype.scalar_type() == torch::kInt64) {
    launch_prep(int64_t{0});
  } else {
    launch_prep(int32_t{0});
  }

  if (cells) {
    *cells = build_cell_list<scalar_t, PERIODIC>(coord_norm, atype, nf,
                                                 inv_cell_ptr, shift_range_ptr,
                                                 cell_bound_ptr, rcut, stream);
  }

  // Step 4. Self-gated native neighbor count + exclusive scan -> row_ptr & E.
  auto deg = at::empty({n_atoms}, i32_opts);
  const int search_blocks = 1 + (n_atoms - 1) / WARPS_PER_BLOCK;
  ragged_count_neighbors_kernel<scalar_t, PERIODIC>
      <<<search_blocks, SEARCH_BLOCK_THREADS, 0, stream>>>(
          coord_norm_ptr, batch_idx.data_ptr<int32_t>(),
          batch_ptr.data_ptr<int32_t>(), cell_ptr, shift_range_ptr,
          cell_bound_ptr, meta_u64, n_atoms, Cutoff<scalar_t>(rcut),
          cell_list_threshold, type_count ? atype.data_ptr<int64_t>() : nullptr,
          cells ? cells->view() : CellView{}, deg.data_ptr<int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  graph::exclusive_scan(deg, row_ptr, meta_dev.select(0, kEdgeCount));
}

}  // namespace

// === CUDA operator entry points ===

std::tuple<at::Tensor,
           at::Tensor,
           at::Tensor,
           at::Tensor,
           at::Tensor,
           at::Tensor,
           at::Tensor,
           at::Tensor,
           at::Tensor>
prepare(const at::Tensor& coord,
        const at::Tensor& atype,
        const at::Tensor& n_node,
        const c10::optional<at::Tensor>& cell_opt,
        double rcut,
        bool write_wrap,
        int64_t cell_list_threshold,
        int64_t type_count,
        CellList* cells) {
  TORCH_CHECK(coord.is_cuda(), "coord must be a CUDA tensor");
  TORCH_CHECK(coord.dim() == 2 && coord.size(1) == 3,
              "coord must have shape (N, 3)");
  TORCH_CHECK(atype.is_cuda() && atype.device() == coord.device() &&
                  atype.dim() == 1 && atype.size(0) == coord.size(0),
              "atype must have shape (N,) on the same CUDA device as coord");
  TORCH_CHECK(n_node.is_cuda() && n_node.device() == coord.device() &&
                  n_node.dim() == 1,
              "n_node must have shape (nf,) on the same CUDA device as coord");
  TORCH_CHECK(coord.size(0) <= std::numeric_limits<int32_t>::max() &&
                  n_node.size(0) <= std::numeric_limits<int32_t>::max(),
              "n_atoms and nf must fit in int32");
  TORCH_CHECK(coord.scalar_type() == torch::kFloat32 ||
                  coord.scalar_type() == torch::kFloat64,
              "coord must be float32 or float64");
  TORCH_CHECK(atype.scalar_type() == torch::kInt64 ||
                  atype.scalar_type() == torch::kInt32,
              "atype must be int32 or int64");
  TORCH_CHECK(n_node.scalar_type() == torch::kInt64 ||
                  n_node.scalar_type() == torch::kInt32,
              "n_node must be int32 or int64");

  const int64_t n_atoms = coord.size(0);
  const int64_t nf = n_node.size(0);
  const bool periodic = cell_opt.has_value();

  if (periodic) {
    const at::Tensor& cell_ref = cell_opt.value();
    TORCH_CHECK(cell_ref.is_cuda() && cell_ref.device() == coord.device() &&
                    cell_ref.dim() == 3 && cell_ref.size(0) == nf &&
                    cell_ref.size(1) == 3 && cell_ref.size(2) == 3,
                "cell must have shape (nf, 3, 3) on the same CUDA device");
    TORCH_CHECK(cell_ref.scalar_type() == coord.scalar_type(),
                "cell dtype must match coord dtype");
  }

  c10::cuda::CUDAGuard device_guard(coord.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  auto coord_c = coord.contiguous();
  auto atype_c = atype.contiguous();
  auto n_node_c = n_node.contiguous();
  torch::Tensor cell_c =
      periodic ? cell_opt.value().contiguous() : torch::Tensor();

  const auto i32_opts = coord_c.options().dtype(torch::kInt32);
  const auto i64_opts = coord_c.options().dtype(torch::kInt64);
  const auto f64_opts = coord_c.options().dtype(torch::kFloat64);

  auto batch_idx = at::empty({n_atoms}, i32_opts);
  auto batch_ptr = at::empty({nf + 1}, i32_opts);
  auto coord_norm =
      periodic ? at::empty({n_atoms, 3}, coord_c.options()) : coord_c.alias();
  auto row_ptr = at::empty({n_atoms + 1}, i64_opts);
  auto meta_dev = at::zeros({kMetaSize}, i64_opts);

  at::Tensor wrap_shift = (periodic && write_wrap)
                              ? at::empty({n_atoms, 3}, f64_opts)
                              : at::empty({0}, f64_opts);
  at::Tensor shift_range =
      periodic ? at::empty({nf, 3}, i32_opts) : at::empty({0}, i32_opts);
  at::Tensor num_half_shifts =
      periodic ? at::empty({nf}, i32_opts) : at::empty({0}, i32_opts);
  at::Tensor cell_bound = periodic ? at::empty({nf, 4}, coord_c.options())
                                   : at::empty({0}, coord_c.options());

  AT_DISPATCH_FLOATING_TYPES(
      coord_c.scalar_type(), "ragged_nv_prep_and_count", [&] {
        dispatch_bool(periodic, [&](auto pbc) {
          launch_prep_and_count_typed<scalar_t, decltype(pbc)::value>(
              coord_c, atype_c, n_node_c, cell_c, rcut, periodic && write_wrap,
              batch_idx, batch_ptr, coord_norm, wrap_shift, shift_range,
              num_half_shifts, cell_bound, row_ptr, meta_dev,
              cell_list_threshold, type_count, cells, stream);
        });
      });

  // Single 56-byte D2H synchronization for all batch metadata + native edge
  // count.
  auto meta_host = at::empty(
      {kMetaSize}, at::TensorOptions().dtype(at::kLong).device(at::kCPU));
  C10_CUDA_CHECK(cudaMemcpyAsync(
      meta_host.data_ptr<int64_t>(), meta_dev.data_ptr<int64_t>(),
      kMetaSize * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
  C10_CUDA_CHECK(cudaStreamSynchronize(stream));

  return std::make_tuple(meta_host, batch_idx, batch_ptr, coord_norm,
                         wrap_shift, shift_range, num_half_shifts, cell_bound,
                         row_ptr);
}

namespace {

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
  AT_DISPATCH_FLOATING_TYPES(coord.scalar_type(), "ragged_nv_fill", [&] {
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

EdgeTensors fill_native(const at::Tensor& coord_norm,
                        const at::Tensor& batch_idx,
                        const at::Tensor& batch_ptr,
                        const c10::optional<at::Tensor>& cell_opt,
                        const c10::optional<at::Tensor>& shift_range_opt,
                        const c10::optional<at::Tensor>& cell_bound_opt,
                        const at::Tensor& row_ptr,
                        double rcut,
                        int64_t e_valid,
                        bool write_grad_meta,
                        bool square_in_double,
                        const int64_t* types,
                        CellView cells) {
  TORCH_CHECK(batch_ptr.is_cuda() &&
                  batch_ptr.device() == coord_norm.device() &&
                  batch_ptr.dim() == 1 && batch_ptr.size(0) >= 1 &&
                  batch_ptr.scalar_type() == torch::kInt32,
              "batch_ptr must be int32 (nf + 1,) on the same CUDA device");
  const bool periodic = cell_opt.has_value();
  TORCH_CHECK(periodic == shift_range_opt.has_value() &&
                  periodic == cell_bound_opt.has_value(),
              "cell, shift_range, and cell_bound must either all be provided "
              "or all omitted");
  const int64_t nf = batch_ptr.size(0) - 1;
  if (periodic) {
    TORCH_CHECK(cell_opt->dim() == 3 && cell_opt->size(0) == nf,
                "cell must have one matrix per frame");
    TORCH_CHECK(shift_range_opt->is_cuda() &&
                    shift_range_opt->device() == coord_norm.device() &&
                    shift_range_opt->dim() == 2 &&
                    shift_range_opt->size(0) == nf &&
                    shift_range_opt->size(1) == 3 &&
                    shift_range_opt->scalar_type() == torch::kInt32,
                "shift_range must be int32 (nf, 3) on the same CUDA device");
    TORCH_CHECK(
        cell_bound_opt->is_cuda() &&
            cell_bound_opt->device() == coord_norm.device() &&
            cell_bound_opt->dim() == 2 && cell_bound_opt->size(0) == nf &&
            cell_bound_opt->size(1) == 4 &&
            cell_bound_opt->scalar_type() == coord_norm.scalar_type(),
        "cell_bound must match coord_norm device/dtype with shape (nf, 4)");
  }

  const auto ptr = batch_ptr.contiguous();
  const auto ranges = periodic ? shift_range_opt->contiguous() : Tensor{};
  const auto bounds = periodic ? cell_bound_opt->contiguous() : Tensor{};
  const auto launch = [&](int blocks, cudaStream_t stream, int atoms,
                          const auto* coord, const auto* cell,
                          const int32_t* batch, const int64_t* rows, auto out) {
    using T = typename decltype(out)::Scalar;
    ragged_fill_neighbors_kernel<<<blocks, SEARCH_BLOCK_THREADS, 0, stream>>>(
        coord, batch, ptr.data_ptr<int32_t>(), cell,
        periodic ? ranges.data_ptr<int32_t>() : nullptr,
        periodic ? bounds.data_ptr<T>() : nullptr, rows, atoms, nf,
        Cutoff<T>(rcut), square_in_double, types, cells, out);
  };
  return fill_edges(coord_norm, batch_idx, row_ptr, cell_opt, e_valid,
                    write_grad_meta, launch);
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

EdgeTensors decode_nv_matrix_cuda(const at::Tensor& neighbor_matrix,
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
    decode_nv_matrix_kernel<<<blocks, SEARCH_BLOCK_THREADS, 0, stream>>>(
        neighbors.data_ptr<int32_t>(), counts.data_ptr<int32_t>(),
        periodic ? shifts.data_ptr<int32_t>() : nullptr, rows, coord, cell,
        batch, atoms, static_cast<int>(neighbors.size(1)),
        periodic ? cell_opt->size(0) : 0, out);
  };
  return fill_edges(coord_norm, batch_idx, row_ptr, cell_opt, e_valid,
                    write_grad_meta, launch);
}

auto prep_and_count_cuda(const Tensor& coord,
                         const Tensor& atype,
                         const Tensor& n_node,
                         const std::optional<Tensor>& cell,
                         double rcut,
                         bool write_wrap,
                         int64_t cell_list_threshold) {
  return prepare(coord, atype, n_node, cell, rcut, write_wrap,
                 cell_list_threshold, 0, nullptr);
}

EdgeTensors fill_native_cuda(const Tensor& coord,
                             const Tensor& batch,
                             const Tensor& ptr,
                             const std::optional<Tensor>& cell,
                             const std::optional<Tensor>& ranges,
                             const std::optional<Tensor>& bounds,
                             const Tensor& rows,
                             double rcut,
                             int64_t count,
                             bool write_grad_meta,
                             bool square_in_double) {
  return fill_native(coord, batch, ptr, cell, ranges, bounds, rows, rcut, count,
                     write_grad_meta, square_in_double, nullptr, {});
}

}  // namespace ragged_nv_graph

graph::FrameGraph graph::neighbors(const std::vector<at::Tensor>& inputs,
                                   double cutoff,
                                   int64_t type_count,
                                   bool atomic_virial) {
  using namespace ragged_nv_graph;
  const auto positions = inputs[0].reshape({-1, 3});
  const auto types = inputs[1].reshape({-1}).contiguous();
  const auto counts =
      at::full({inputs[1].size(0)}, inputs[1].size(1), types.options());
  std::optional<Tensor> cell;
  if (inputs.size() == 3) {
    cell = inputs[2];
  }
  CellList cells;
  // A periodic scan tests several images. With enough simultaneous rows
  // this work outweighs the cost of grouping atoms even for shorter frames.
  const auto width = inputs[1].size(1);
  const bool subdivide =
      cell ? width >= 1024 || (width >= 512 && types.numel() >= 4096)
           : width >= 4096 && types.numel() >= 5120;
  auto [meta, batch, ptr, coordinates, winding, ranges, shifts, bounds, rows] =
      prepare(positions, types, counts, cell, cutoff, false, 0, type_count,
              subdivide ? &cells : nullptr);
  const auto* facts = meta.const_data_ptr<int64_t>();
  TORCH_CHECK(!(facts[kErrors] & kInvalidType),
              "Atom type outside the model table");
  TORCH_CHECK(!facts[kErrors],
              "Invalid cell or frame size for neighbor search");
  TORCH_CHECK(facts[kSearch] == kNative,
              "Neighbor search exceeds the signed 32-bit row limit");
  const auto count = facts[kEdgeCount];
  auto [index, vectors, mask, images, frames] = fill_native(
      coordinates, batch, ptr, cell,
      cell ? std::optional<Tensor>(ranges) : std::nullopt,
      cell ? std::optional<Tensor>(bounds) : std::nullopt, rows, cutoff, count,
      false, false, types.const_data_ptr<int64_t>(), cells.view());
  Tensor source_rows, source_order;
  if (atomic_virial) {
    std::tie(std::ignore, std::ignore, source_order, source_rows) =
        build_graph_csr(index, types.numel(), count);
  } else {
    source_rows = source_order = at::zeros({2}, types.options());
  }
  return {vectors, index.select(0, 0), rows, source_rows, source_order, counts};
}
}  // namespace deepmd

void deepmd::register_cuda_ragged_graph(torch::Library& cuda) {
  cuda.impl("ragged_nv_prep_and_count",
            &deepmd::ragged_nv_graph::prep_and_count_cuda);
  cuda.impl("ragged_nv_fill_native",
            &deepmd::ragged_nv_graph::fill_native_cuda);
  cuda.impl("ragged_nv_scan_num_neighbors",
            &deepmd::ragged_nv_graph::scan_num_neighbors_cuda);
  cuda.impl("ragged_nv_decode_matrix",
            &deepmd::ragged_nv_graph::decode_nv_matrix_cuda);
}
