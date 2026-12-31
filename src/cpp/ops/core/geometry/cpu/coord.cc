// SPDX-License-Identifier: LGPL-3.0-or-later
#include "coord.h"

#include <algorithm>

#include "SimulationRegion.h"
#include "geometry/cell_grid.h"

using namespace deepmd;

// Out-of-class definitions preserve ODR-use compatibility for C++11/14 SDK
// consumers while retaining the in-class constexpr declarations.
constexpr int deepmd::CellInfo::local_begin;
constexpr int deepmd::CellInfo::local_end;
constexpr int deepmd::CellInfo::extended_begin;
constexpr int deepmd::CellInfo::extended_end;
constexpr int deepmd::CellInfo::halo;
constexpr int deepmd::CellInfo::origin_shift;
constexpr int deepmd::CellInfo::search_radius;
constexpr int deepmd::CellInfo::local_count;
constexpr int deepmd::CellInfo::total_count;
constexpr int deepmd::CellInfo::size;

template <typename FPTYPE>
void deepmd::normalize_coord_cpu(FPTYPE* coord,
                                 const int natom,
                                 const Region<FPTYPE>& region) {
  for (int ii = 0; ii < natom; ++ii) {
    auto* position = coord + std::size_t(ii) * 3;
    FPTYPE ri[3];
    convert_to_inter_cpu(ri, region, position);
    for (int dd = 0; dd < 3; ++dd) {
      ri[dd] = fmod(ri[dd], (FPTYPE)1.);
      if (ri[dd] < (FPTYPE)0.) {
        ri[dd] += (FPTYPE)1.;
      }
    }
    convert_to_phys_cpu(position, region, ri);
  }
}

template <typename FPTYPE>
void deepmd::compute_cell_info(int* cell_info,
                               const float& rcut,
                               const Region<FPTYPE>& region) {
  SimulationRegion<double> lattice;
  double box[9];
  std::copy_n(region.boxt, 9, box);
  lattice.reinitBox(box);
  const geometry::CellGrid grid(lattice, rcut);
  for (int d = 0; d < 3; ++d) {
    cell_info[CellInfo::local_begin + d] = 0;
    cell_info[CellInfo::local_end + d] = grid.cells[d];
    cell_info[CellInfo::extended_begin + d] = -grid.halo[d];
    cell_info[CellInfo::extended_end + d] = grid.cells[d] + grid.halo[d];
    cell_info[CellInfo::halo + d] = grid.halo[d];
    cell_info[CellInfo::origin_shift + d] = grid.halo[d];
    cell_info[CellInfo::search_radius + d] = grid.halo[d];
  }
  cell_info[CellInfo::local_count] = grid.local_count;
  cell_info[CellInfo::total_count] = grid.total_count;
}

template void deepmd::normalize_coord_cpu<double>(
    double* coord, const int natom, const deepmd::Region<double>& region);

template void deepmd::normalize_coord_cpu<float>(
    float* coord, const int natom, const deepmd::Region<float>& region);

template void deepmd::compute_cell_info<double>(
    int*
        cell_info,  // nat_stt,ncell,ext_stt,ext_end,ngcell,cell_shift,cell_iter,loc_cellnum,total_cellnum
    const float& rcut,
    const Region<double>& region);

template void deepmd::compute_cell_info<float>(
    int*
        cell_info,  // nat_stt,ncell,ext_stt,ext_end,ngcell,cell_shift,cell_iter,loc_cellnum,total_cellnum
    const float& rcut,
    const Region<float>& region);
