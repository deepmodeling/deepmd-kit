// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Shared declarations of the compressed DPA4C CPU kernels.
//
// Each thread owns complete destination rows. The CPU scans read an
// instruction-set-specific coefficient-major copy of the radial table.
// This keeps vector loads contiguous while sharing one artifact with CUDA.

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <vector>

#if defined(_MSC_VER)
#include <malloc.h>
#endif

#include "dpa4c/infer/geometry.h"
#include "graph/pair_potential.h"

namespace deepmd_dpa4c_cpu {

using deepmd::kPairRow;

/// Allocator placing a buffer on a cache-line boundary.
///
/// The prepared tables are read exclusively through vector loads whose base
/// is a whole number of blocks from the buffer start, so aligning the start
/// keeps every one of them within a single cache line.
template <typename T, std::size_t Alignment = 64>
struct AlignedAllocator {
  using value_type = T;

  template <typename U>
  struct rebind {
    using other = AlignedAllocator<U, Alignment>;
  };

  AlignedAllocator() = default;

  template <typename U>
  AlignedAllocator(const AlignedAllocator<U, Alignment>&) {}

  T* allocate(std::size_t count) {
    const std::size_t bytes =
        ((count * sizeof(T) + Alignment - 1) / Alignment) * Alignment;
#if defined(_MSC_VER)
    void* memory = _aligned_malloc(bytes, Alignment);
#else
    void* memory = std::aligned_alloc(Alignment, bytes);
#endif
    if (memory == nullptr) {
      throw std::bad_alloc();
    }
    return static_cast<T*>(memory);
  }

  void deallocate(T* pointer, std::size_t) {
#if defined(_MSC_VER)
    _aligned_free(pointer);
#else
    std::free(pointer);
#endif
  }

  template <typename U>
  bool operator==(const AlignedAllocator<U, Alignment>&) const {
    return true;
  }

  template <typename U>
  bool operator!=(const AlignedAllocator<U, Alignment>&) const {
    return false;
  }
};

using AlignedFloats = std::vector<float, AlignedAllocator<float>>;

using deepmd_dpa4c::GeometryLayout;
using deepmd_dpa4c::kMaxDegree;

/// CPU scans specialize on angular degree, radial modes and bridging.
/// Channel widths and table blocking are resolved at runtime.
struct Layout : GeometryLayout {
  int modes;         ///< Shared radial mode count.
  int type_count;    ///< Type-table height \f$T+1\f$.
  int table_width;   ///< Tabulated width \f$C_0+R\f$.
  int spline_count;  ///< Number of spline intervals.

  int state_stride;  ///< Floats per saved row, aligned to 32 bytes.

  int block;            ///< Vector width in float lanes.
  int channel_blocks;   ///< Blocks covering the scalar channels.
  int padded_channels;  ///< `channel_blocks * block`.
  int spline_stride;    ///< Floats per prepared spline interval.
  int mode_offset;      ///< First mode coefficient of each interval.
};

/// Radial table, ordered FiLM and mode caches in the layout the kernels read.
///
/// The spline interval is stored as `channel_blocks` groups of six
/// coefficient vectors followed by the mode coefficients, so one interval is
/// a single contiguous stream and one channel block is six aligned vector
/// loads. The FiLM scale and shift planes are separated and padded to the
/// block width for the same reason.
struct PreparedTables {
  AlignedFloats spline;  ///< `(spline_count, spline_stride)`.
  AlignedFloats film;    ///< `(type_count^2, 2, padded_channels)`.
  AlignedFloats mixing;  ///< `(type_count^2, modes, padded_channels)`.
};

/// Inputs and output buffers for one CPU descriptor scan.
///
/// Destination-sorted rows address edges directly. Both direct and
/// permuted rows honor the mask of each edge.
struct Arguments {
  const float* edge_vec;             ///< `(E, 3)` in float32.
  const int64_t* source;             ///< `(E,)` source node of each edge.
  const int64_t* destination_order;  ///< `(E,)` or null for canonical.
  const bool* edge_mask;             ///< `(E,)` or null if all edges are valid.
  const int64_t* row_ptr;            ///< `(N + 1,)` destination CSR.
  const int64_t* atype;              ///< `(N,)` node types.

  const PreparedTables* tables;   ///< Prepared radial and ordered caches.
  const float* type_embedding;    ///< `(T + 1, C_0)` centre type table.
  const float* readout;           ///< `(8, C_1, C_1)` packed projections.
  const int32_t* coupling_meta;   ///< `(M, 8)` sparse coupling records.
  const int32_t* coupling_entry;  ///< Packed components and coordinates.
  const float* coupling_value;    ///< Gaunt values and probe scales.
  const float* output_mean;       ///< `(D,)` calibration shift.
  const float* output_inv_std;    ///< `(D,)` calibration scale.
  /// Data edge in Å of every ordered type pair, row `center * type_count +
  /// neighbor` of the type table including the padding row, or null without a
  /// contact clamp.
  const float* contact_edges;

  float* descriptor;         ///< `(N, D)` output.
  float* state_out;          ///< Forward output, (N, state_stride).
  const float* saved_state;  ///< Backward input, (N, state_stride).

  const float* descriptor_gradient;  ///< `(N, D)` cotangent, backward only.
  float* edge_gradient;              ///< `(E, 3)` output, backward only.

  int64_t node_count;

  float table_stride;
  float table_max;
  float rcut;
  float eps;
  float degree_floor;

  /// Inner fraction \f$a\f$ of the contact clamp, in (0, 1): the separation a
  /// pair is read at is frozen at and below \f$a\f$ times its data edge.
  float contact_inner;

  /// Analytical pair potential, present together or not at all and read by
  /// the backward only. Each table row defines a truncated screened potential.
  /// `pair_seed` is the energy cotangent of each node and
  /// `pair_energy` the fp64 node energies onto which the scan adds
  /// \f$\phi/2\f$ per edge.
  const float* pair_table;  ///< `((T + 1)^2, kPairRow)` or null.
  const double* pair_seed;  ///< `(N,)`.
  double* pair_energy;      ///< One float64 per node in (N, 1), or null.
};

/// Evaluate the descriptor over one contiguous node range.
using ScanFunction = void (*)(const Arguments&,
                              const Layout&,
                              int64_t,
                              int64_t);

/// Entry points of one compiled instruction-set level.
struct Kernels {
  int block;
  ScanFunction forward;
  ScanFunction backward;
};

namespace scalar {
Kernels kernels(int lmax, bool has_modes, bool bridged);
}  // namespace scalar

namespace avx2 {
Kernels kernels(int lmax, bool has_modes, bool bridged);
}  // namespace avx2

namespace avx512 {
Kernels kernels(int lmax, bool has_modes, bool bridged);
}  // namespace avx512

}  // namespace deepmd_dpa4c_cpu
