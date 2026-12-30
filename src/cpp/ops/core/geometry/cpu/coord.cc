// SPDX-License-Identifier: LGPL-3.0-or-later
#include "coord.h"

#include <algorithm>
#include <vector>

#include "SimulationRegion.h"
#include "geometry/cell_grid.h"
#include "neighbor_list.h"

using namespace deepmd;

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
int deepmd::copy_coord_cpu(FPTYPE* out_c,
                           int* out_t,
                           int* mapping,
                           int* nall,
                           const FPTYPE* in_c,
                           const int* in_t,
                           const int& nloc,
                           const int& mem_nall_,
                           const float& rcut,
                           const Region<FPTYPE>& region) {
  const int mem_nall = mem_nall_;
  std::vector<double> coord(std::size_t(nloc) * 3);
  std::vector<int> atype(nloc);
  std::copy_n(in_c, coord.size(), coord.begin());
  std::copy_n(in_t, atype.size(), atype.begin());
  SimulationRegion<double> tmpr;
  double tmp_boxt[9];
  std::copy(region.boxt, region.boxt + 9, tmp_boxt);
  tmpr.reinitBox(tmp_boxt);

  std::vector<double> out_coord;
  std::vector<int> out_atype, out_mapping, ncell, ngcell;
  copy_coord(out_coord, out_atype, out_mapping, ncell, ngcell, coord, atype,
             rcut, tmpr);

  *nall = out_atype.size();
  if (*nall > mem_nall) {
    // size of the output arrays is not large enough
    return 1;
  } else {
    std::copy(out_coord.begin(), out_coord.end(), out_c);
    std::copy(out_atype.begin(), out_atype.end(), out_t);
    std::copy(out_mapping.begin(), out_mapping.end(), mapping);
  }
  return 0;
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
    cell_info[CellInfo::search_radius + d] = grid.radius[d];
  }
  cell_info[CellInfo::local_count] = grid.local_count;
  cell_info[CellInfo::total_count] = grid.total_count;
}

template void deepmd::normalize_coord_cpu<double>(
    double* coord, const int natom, const deepmd::Region<double>& region);

template void deepmd::normalize_coord_cpu<float>(
    float* coord, const int natom, const deepmd::Region<float>& region);

template int deepmd::copy_coord_cpu<double>(
    double* out_c,
    int* out_t,
    int* mapping,
    int* nall,
    const double* in_c,
    const int* in_t,
    const int& nloc,
    const int& mem_nall,
    const float& rcut,
    const deepmd::Region<double>& region);

template int deepmd::copy_coord_cpu<float>(float* out_c,
                                           int* out_t,
                                           int* mapping,
                                           int* nall,
                                           const float* in_c,
                                           const int* in_t,
                                           const int& nloc,
                                           const int& mem_nall,
                                           const float& rcut,
                                           const deepmd::Region<float>& region);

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
