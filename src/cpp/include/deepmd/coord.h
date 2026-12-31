// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cstddef>

#include "region.h"

namespace deepmd {

/// Wrap Cartesian coordinates into the primary cell.
template <typename FPTYPE>
void normalize_coord_cpu(FPTYPE* coord,
                         const int natom,
                         const deepmd::Region<FPTYPE>& region);

/// Copy local atoms followed by their periodic images. Each output atom
/// occupies three entries in out_c and one in out_t and mapping. Mapping
/// gives the local owner, which can differ from j % nloc. Keep image indices
/// for the forward pass. For local force gradients replace nonnegative indices
/// j with mapping[j] in a separate neighbor list.
/// The required atom count is written to nall even
/// if it exceeds mem_nall, in which case the function returns 1 instead of 0.
template <typename FPTYPE>
int copy_coord_cpu(FPTYPE* out_c,
                   int* out_t,
                   int* mapping,
                   int* nall,
                   const FPTYPE* in_c,
                   const int* in_t,
                   const int& nloc,
                   const int& mem_nall,
                   const float& rcut,
                   const deepmd::Region<FPTYPE>& region);

/// Offsets in the buffer written by compute_cell_info.
struct CellInfo {
  static constexpr int local_begin = 0;
  static constexpr int local_end = 3;
  static constexpr int extended_begin = 6;
  static constexpr int extended_end = 9;
  static constexpr int halo = 12;
  static constexpr int origin_shift = 15;
  static constexpr int search_radius = 18;
  static constexpr int local_count = 21;
  static constexpr int total_count = 22;
  static constexpr int size = 23;
};

/// Write 23 integers for the cutoff rcut and lattice in region. Entries 0
/// through 20 are seven triples indexed by lattice direction (see CellInfo).
/// Entries 21 and 22 hold the local and total cell counts, respectively.
template <typename FPTYPE>
void compute_cell_info(int* cell_info,
                       const float& rcut,
                       const deepmd::Region<FPTYPE>& region);

#if DEEPMD_USE_CUDA || DEEPMD_USE_ROCM
/// Wrap Cartesian coordinates into the primary cell on the device.
template <typename FPTYPE>
void normalize_coord_gpu(FPTYPE* coord,
                         const int natom,
                         const deepmd::Region<FPTYPE>& region);

/// Device workspace offsets and total length in integers for copy_coord_gpu.
struct CoordWorkspace {
  std::size_t atom_cell = 0;
  std::size_t atom_rank;
  std::size_t local_sizes;
  std::size_t image_sizes;
  std::size_t source_cells;
  std::size_t shifts;
  std::size_t local_offsets;
  std::size_t image_offsets;
  std::size_t local_atoms;
  std::size_t int_count;

  CoordWorkspace(std::size_t nloc, std::size_t local, std::size_t total)
      : atom_rank(nloc),
        local_sizes(atom_rank + nloc),
        image_sizes(local_sizes + local),
        source_cells(image_sizes + total),
        shifts(source_cells + total),
        local_offsets(shifts + 3 * total),
        image_offsets(local_offsets + local + 1),
        local_atoms(image_offsets + total + 1),
        int_count(local_atoms + nloc) {}
};

/// Copy local atoms and images as in copy_coord_cpu. Allocate int_data with
/// CoordWorkspace(nloc, loc_cellnum, total_cellnum).int_count device integers.
/// Pass the device copy of cell_info from compute_cell_info and the device
/// lattice in region. The host output nall reports the required atom capacity
/// even when the function returns 1.
template <typename FPTYPE>
int copy_coord_gpu(FPTYPE* out_c,
                   int* out_t,
                   int* mapping,
                   int* nall,
                   int* int_data,
                   const FPTYPE* in_c,
                   const int* in_t,
                   const int& nloc,
                   const int& mem_nall,
                   const int& loc_cellnum,
                   const int& total_cellnum,
                   const int* cell_info,
                   const deepmd::Region<FPTYPE>& region);
#endif  // DEEPMD_USE_CUDA || DEEPMD_USE_ROCM

}  // namespace deepmd
