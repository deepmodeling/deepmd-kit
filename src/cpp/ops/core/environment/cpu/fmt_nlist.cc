// SPDX-License-Identifier: LGPL-3.0-or-later
#include "fmt_nlist.h"

#include <algorithm>
#include <cassert>
#include <vector>

#include "environment_cpu.h"
#include "errors.h"

using deepmd::environment::NeighborInfo;

int format_nlist_i_fill_a(std::vector<int>& fmt_nei_idx_a,
                          std::vector<int>& fmt_nei_idx_r,
                          const std::vector<double>& posi,
                          const int& ntypes,
                          const std::vector<int>& type,
                          const SimulationRegion<double>& region,
                          const bool& b_pbc,
                          const int& i_idx,
                          const std::vector<int>& nei_idx_a,
                          const std::vector<int>& nei_idx_r,
                          const double& rcut,
                          const std::vector<int>& sec_a,
                          const std::vector<int>& sec_r) {
#ifdef DEBUG
  assert(sec_a.size() == ntypes + 1);
  assert(sec_r.size() == ntypes + 1);
#endif

  fmt_nei_idx_a.resize(sec_a.back());
  fmt_nei_idx_r.resize(sec_r.back());
  fill(fmt_nei_idx_a.begin(), fmt_nei_idx_a.end(), -1);
  fill(fmt_nei_idx_r.begin(), fmt_nei_idx_r.end(), -1);

  if (type[i_idx] < 0) {
    return -1;
  }

  // Rank both sets together before assigning angular and radial slots.
  std::vector<int> nei_idx(nei_idx_a);
  nei_idx.insert(nei_idx.end(), nei_idx_r.begin(), nei_idx_r.end());
  std::vector<NeighborInfo<double> > sel_nei;
  sel_nei.reserve(nei_idx.size());
  const auto offset = std::size_t(i_idx) * 3;
  for (std::size_t kk = 0; kk < nei_idx.size(); ++kk) {
    double diff[3];
    const int j_idx = nei_idx[kk];
    if (j_idx < 0 || type[j_idx] < 0) {
      continue;
    }
    if (type[j_idx] >= ntypes) {
      throw deepmd::deepmd_exception(
          "Neighbor type is outside the slot table.");
    }
    const auto neighbor = std::size_t(j_idx) * 3;
    if (b_pbc) {
      region.diffNearestNeighbor(
          posi[neighbor], posi[neighbor + 1], posi[neighbor + 2], posi[offset],
          posi[offset + 1], posi[offset + 2], diff[0], diff[1], diff[2]);
    } else {
      for (int dd = 0; dd < 3; ++dd) {
        diff[dd] = posi[neighbor + dd] - posi[offset + dd];
      }
    }
    double rr = sqrt(deepmd::dot3(diff, diff));
    if (rr <= rcut) {
      sel_nei.push_back({type[j_idx], rr, j_idx});
    }
  }
  sort(sel_nei.begin(), sel_nei.end());

  std::vector<int> nei_iter = sec_a;
  int overflowed = -1;
  for (unsigned kk = 0; kk < sel_nei.size(); ++kk) {
    const int& nei_type = sel_nei[kk].type;
    if (nei_iter[nei_type] >= sec_a[nei_type + 1]) {
      int r_idx_iter =
          (nei_iter[nei_type]++) - sec_a[nei_type + 1] + sec_r[nei_type];
      if (r_idx_iter >= sec_r[nei_type + 1]) {
        overflowed = nei_type;
      } else {
        fmt_nei_idx_r[r_idx_iter] = sel_nei[kk].index;
      }
    } else {
      fmt_nei_idx_a[nei_iter[nei_type]++] = sel_nei[kk].index;
    }
  }
  return overflowed;
}

template <typename FPTYPE>
int format_nlist_i_cpu(std::vector<int>& fmt_nei_idx_a,
                       const std::vector<FPTYPE>& posi,
                       const std::vector<int>& type,
                       const int& i_idx,
                       const std::vector<int>& nei_idx_a,
                       const float& rcut,
                       const std::vector<int>& sec_a) {
  fmt_nei_idx_a.resize(sec_a.back());
  return deepmd::environment::format_row(fmt_nei_idx_a.data(), posi.data(),
                                         type.data(), i_idx, nei_idx_a.data(),
                                         nei_idx_a.size(), rcut, sec_a);
}

template <typename FPTYPE>
void deepmd::format_nlist_cpu(int* nlist,
                              const InputNlist& in_nlist,
                              const FPTYPE* coord,
                              const int* type,
                              const int,
                              const int,
                              const float rcut,
                              const std::vector<int> sec) {
  for (int row = 0; row < in_nlist.inum; ++row) {
    const int center = in_nlist.ilist[row];
    environment::format_row(nlist + static_cast<size_t>(center) * sec.back(),
                            coord, type, center, in_nlist.firstneigh[row],
                            in_nlist.numneigh[row], rcut, sec, in_nlist.mask);
  }
}

template int format_nlist_i_cpu<double>(std::vector<int>& fmt_nei_idx_a,
                                        const std::vector<double>& posi,
                                        const std::vector<int>& type,
                                        const int& i_idx,
                                        const std::vector<int>& nei_idx_a,
                                        const float& rcut,
                                        const std::vector<int>& sec_a);

template int format_nlist_i_cpu<float>(std::vector<int>& fmt_nei_idx_a,
                                       const std::vector<float>& posi,
                                       const std::vector<int>& type,
                                       const int& i_idx,
                                       const std::vector<int>& nei_idx_a,
                                       const float& rcut,
                                       const std::vector<int>& sec_a);

template void deepmd::format_nlist_cpu<double>(
    int* nlist,
    const deepmd::InputNlist& in_nlist,
    const double* coord,
    const int* type,
    const int nloc,
    const int nall,
    const float rcut,
    const std::vector<int> sec);

template void deepmd::format_nlist_cpu<float>(
    int* nlist,
    const deepmd::InputNlist& in_nlist,
    const float* coord,
    const int* type,
    const int nloc,
    const int nall,
    const float rcut,
    const std::vector<int> sec);
