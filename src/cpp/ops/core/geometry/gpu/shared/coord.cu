// SPDX-License-Identifier: LGPL-3.0-or-later
#include <limits>
#include <vector>

#include "coord.h"
#include "device.h"
#include "errors.h"
#include "geometry/cell_grid.h"
#include "utilities.h"

namespace {

using deepmd::geometry::collapse_index;
using deepmd::geometry::compute_pbc_shift;
using deepmd::geometry::expand_index;

__device__ inline double _fmod(double x, double y) { return fmod(x, y); }
__device__ inline float _fmod(float x, float y) { return fmodf(x, y); }

template <typename FPTYPE>
__global__ void normalize_one(FPTYPE* out_c,
                              const FPTYPE* boxt,
                              const FPTYPE* rec_boxt,
                              const int nall) {
  const int_64 idy = blockIdx.x * blockDim.x + threadIdx.x;
  if (idy >= nall) {
    return;
  }
  FPTYPE inter[3];
  deepmd::dotmv3(inter, rec_boxt, out_c + idy * 3);
  for (int dd = 0; dd < 3; ++dd) {
    inter[dd] = _fmod(inter[dd], (FPTYPE)1.);
    if (inter[dd] < (FPTYPE)0.) {
      inter[dd] += (FPTYPE)1.;
    }
  }
  deepmd::dotmtv3(out_c + idy * 3, boxt, inter);
}

template <typename FPTYPE>
__global__ void assign_cells(int* atom_cell,
                             const FPTYPE* coord,
                             const FPTYPE* reciprocal,
                             const int* cells,
                             int nloc) {
  const int atom = blockIdx.x * blockDim.x + threadIdx.x;
  if (atom >= nloc) {
    return;
  }
  FPTYPE fractional[3];
  deepmd::dotmv3(fractional, reciprocal, coord + int_64(atom) * 3);
  int index[3];
  for (int d = 0; d < 3; ++d) {
    const FPTYPE size = FPTYPE(1) / cells[d];
    const int cell = static_cast<int>(fractional[d] / size);
    index[d] = cell < 0 ? 0 : (cell >= cells[d] ? cells[d] - 1 : cell);
  }
  atom_cell[atom] = collapse_index(index, cells);
}

__global__ void count_local_atoms(int* atom_rank,
                                  int* local_sizes,
                                  const int* atom_cell,
                                  int nloc,
                                  int local_cells) {
  const int cell = blockIdx.x * blockDim.x + threadIdx.x;
  if (cell >= local_cells) {
    return;
  }
  int count = 0;
  for (int atom = 0; atom < nloc; ++atom) {
    if (atom_cell[atom] == cell) {
      atom_rank[atom] = count++;
    }
  }
  local_sizes[cell] = count;
}

__global__ void count_images(int* image_sizes,
                             int* source_cells,
                             int* shifts,
                             const int* cells,
                             const int* begin,
                             const int* end,
                             const int* local_sizes,
                             int total) {
  const int cell = blockIdx.x * blockDim.x + threadIdx.x;
  if (cell >= total) {
    return;
  }
  int extent[3];
  for (int d = 0; d < 3; ++d) {
    extent[d] = end[d] - begin[d];
  }
  int index[3];
  expand_index(index, cell, extent);
  bool local = true;
  for (int d = 0; d < 3; ++d) {
    index[d] += begin[d];
    const int shift = compute_pbc_shift(index[d], cells[d]);
    shifts[int_64(cell) * 3 + d] = shift;
    index[d] += shift * cells[d];
    local = local && shift == 0;
  }
  const int source = collapse_index(index, cells);
  source_cells[cell] = source;
  image_sizes[cell] = local ? 0 : local_sizes[source];
}

__global__ void group_local_atoms(int* local_atoms,
                                  const int* atom_cell,
                                  const int* atom_rank,
                                  const int* local_offsets,
                                  int nloc) {
  const int atom = blockIdx.x * blockDim.x + threadIdx.x;
  if (atom < nloc) {
    local_atoms[local_offsets[atom_cell[atom]] + atom_rank[atom]] = atom;
  }
}

template <typename FPTYPE>
__global__ void copy_atoms(FPTYPE* out_c,
                           int* out_t,
                           int* mapping,
                           const FPTYPE* in_c,
                           const int* in_t,
                           const int* source_cells,
                           const int* shifts,
                           const int* local_offsets,
                           const int* image_offsets,
                           const int* local_atoms,
                           int nloc,
                           int nall,
                           int total,
                           const FPTYPE* box) {
  const int atom = blockIdx.x * blockDim.x + threadIdx.x;
  if (atom >= nall) {
    return;
  }
  if (atom < nloc) {
    mapping[atom] = atom;
    out_t[atom] = in_t[atom];
    for (int d = 0; d < 3; ++d) {
      out_c[int_64(atom) * 3 + d] = in_c[int_64(atom) * 3 + d];
    }
    return;
  }

  // Prefix sums can repeat for empty image cells.
  int cell = 0, end = total;
  while (cell + 1 < end) {
    const int mid = cell + (end - cell) / 2;
    if (image_offsets[mid] <= atom) {
      cell = mid;
    } else {
      end = mid;
    }
  }
  const int rank = atom - image_offsets[cell];
  const int source = local_atoms[local_offsets[source_cells[cell]] + rank];
  mapping[atom] = source;
  out_t[atom] = in_t[source];
  FPTYPE image[3], shift[3];
  for (int d = 0; d < 3; ++d) {
    image[d] = shifts[int_64(cell) * 3 + d];
  }
  deepmd::dotmtv3(shift, box, image);
  for (int d = 0; d < 3; ++d) {
    out_c[int_64(atom) * 3 + d] = in_c[int_64(source) * 3 + d] - shift[d];
  }
}

}  // namespace

namespace deepmd {
template <typename FPTYPE>
void normalize_coord_gpu(FPTYPE* coord,
                         const int natom,
                         const Region<FPTYPE>& region) {
  DPErrcheck(gpuGetLastError());
  DPErrcheck(gpuDeviceSynchronize());
  if (natom == 0) {
    return;
  }
  const FPTYPE* boxt = region.boxt;
  const FPTYPE* rec_boxt = region.rec_boxt;
  const int nblock = (natom - 1) / TPB + 1;
  normalize_one<<<nblock, TPB>>>(coord, boxt, rec_boxt, natom);
  DPErrcheck(gpuGetLastError());
  DPErrcheck(gpuDeviceSynchronize());
}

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
                   const Region<FPTYPE>& region) {
  DPErrcheck(gpuGetLastError());
  DPErrcheck(gpuDeviceSynchronize());
  if (nloc == 0) {
    *nall = 0;
    return 0;
  }
  const CoordWorkspace w(nloc, loc_cellnum, total_cellnum);
  const int* cells = cell_info + CellInfo::local_end;
  const int atom_blocks = (nloc - 1) / TPB + 1;
  assign_cells<<<atom_blocks, TPB>>>(int_data + w.atom_cell, in_c,
                                     region.rec_boxt, cells, nloc);
  DPErrcheck(gpuGetLastError());
  count_local_atoms<<<(loc_cellnum - 1) / TPB + 1, TPB>>>(
      int_data + w.atom_rank, int_data + w.local_sizes, int_data + w.atom_cell,
      nloc, loc_cellnum);
  DPErrcheck(gpuGetLastError());
  count_images<<<(total_cellnum - 1) / TPB + 1, TPB>>>(
      int_data + w.image_sizes, int_data + w.source_cells, int_data + w.shifts,
      cells, cell_info + CellInfo::extended_begin,
      cell_info + CellInfo::extended_end, int_data + w.local_sizes,
      total_cellnum);
  DPErrcheck(gpuGetLastError());

  // Copy both count arrays together. Local cells start at zero, and their
  // images follow the complete block of local atoms.
  std::vector<int> sizes(w.source_cells - w.local_sizes);
  memcpy_device_to_host(int_data + w.local_sizes, sizes);
  std::vector<int> offsets(w.local_atoms - w.local_offsets);
  int* local = offsets.data();
  int* images = local + loc_cellnum + 1;
  for (int i = 0; i < loc_cellnum; ++i) {
    local[i + 1] = local[i] + sizes[i];
  }
  images[0] = nloc;
  for (int i = 0; i < total_cellnum; ++i) {
    const int count = sizes[std::size_t(loc_cellnum) + i];
    if (count > std::numeric_limits<int>::max() - images[i]) {
      throw deepmd_exception_nlist_capacity(
          "The number of periodic images exceeds the integer index range.");
    }
    images[i + 1] = images[i] + count;
  }
  *nall = images[total_cellnum];
  if (*nall > mem_nall) {
    return 1;
  }
  memcpy_host_to_device(int_data + w.local_offsets, offsets);
  group_local_atoms<<<atom_blocks, TPB>>>(
      int_data + w.local_atoms, int_data + w.atom_cell, int_data + w.atom_rank,
      int_data + w.local_offsets, nloc);
  DPErrcheck(gpuGetLastError());
  copy_atoms<<<(*nall - 1) / TPB + 1, TPB>>>(
      out_c, out_t, mapping, in_c, in_t, int_data + w.source_cells,
      int_data + w.shifts, int_data + w.local_offsets,
      int_data + w.image_offsets, int_data + w.local_atoms, nloc, *nall,
      total_cellnum, region.boxt);
  DPErrcheck(gpuGetLastError());
  DPErrcheck(gpuDeviceSynchronize());
  return 0;
}

template void normalize_coord_gpu<float>(float* coord,
                                         const int natom,
                                         const Region<float>& region);
template void normalize_coord_gpu<double>(double* coord,
                                          const int natom,
                                          const Region<double>& region);
template int copy_coord_gpu<float>(float* out_c,
                                   int* out_t,
                                   int* mapping,
                                   int* nall,
                                   int* int_data,
                                   const float* in_c,
                                   const int* in_t,
                                   const int& nloc,
                                   const int& mem_nall,
                                   const int& loc_cellnum,
                                   const int& total_cellnum,
                                   const int* cell_info,
                                   const Region<float>& region);
template int copy_coord_gpu<double>(double* out_c,
                                    int* out_t,
                                    int* mapping,
                                    int* nall,
                                    int* int_data,
                                    const double* in_c,
                                    const int* in_t,
                                    const int& nloc,
                                    const int& mem_nall,
                                    const int& loc_cellnum,
                                    const int& total_cellnum,
                                    const int* cell_info,
                                    const Region<double>& region);
}  // namespace deepmd
