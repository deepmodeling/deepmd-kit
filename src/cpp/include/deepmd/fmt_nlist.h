// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cstddef>
#include <vector>

#include "SimulationRegion.h"
#include "device.h"
#include "neighbor_list.h"

namespace deepmd {

/// Format one frame in center order. CPU selection ranks squared distances
/// from single-precision positions. The nloc and nall arguments are unused.
template <typename FPTYPE>
void format_nlist_cpu(int* nlist,
                      const InputNlist& in_nlist,
                      const FPTYPE* coord,
                      const int* type,
                      const int nloc,
                      const int nall,
                      const float rcut,
                      const std::vector<int> sec);

#if DEEPMD_USE_CUDA || DEEPMD_USE_ROCM
/// Offsets and element counts for caller-owned neighbor sorting buffers.
struct NeighborSortWorkspace {
  static constexpr int capacities[] = {256, 512, 1024, 2048, 4096};

  std::size_t starts;
  std::size_t counts;
  std::size_t int_count;
  std::size_t key_count;

  NeighborSortWorkspace(std::size_t nframes,
                        std::size_t nloc,
                        std::size_t sec_size,
                        std::size_t capacity)
      : starts(sec_size),
        counts(starts + nframes * nloc * sec_size),
        int_count(counts + nframes * nloc),
        key_count(nframes * nloc * capacity) {}
};

/// Choose max_nbor_size from NeighborSortWorkspace::capacities. For
/// NeighborSortWorkspace(nframes, nloc, sec.size(), max_nbor_size), allocate
/// int_count device integers in array_int and key_count device uint_64
/// entries in array_longlong. GPU selection ranks distances computed in the
/// input precision and truncated to 26 fractional bits. Ties use atom indices.
template <typename FPTYPE>
void format_nbor_list_gpu(int* nlist,
                          const FPTYPE* coord,
                          const int* type,
                          const deepmd::InputNlist& gpu_inlist,
                          int* array_int,
                          uint_64* array_longlong,
                          const int max_nbor_size,
                          const int nloc,
                          const int nall,
                          const int nframes,
                          const float rcut,
                          const std::vector<int> sec);

template <typename FPTYPE>
inline void format_nbor_list_gpu(int* nlist,
                                 const FPTYPE* coord,
                                 const int* type,
                                 const deepmd::InputNlist& gpu_inlist,
                                 int* array_int,
                                 uint_64* array_longlong,
                                 const int max_nbor_size,
                                 const int nloc,
                                 const int nall,
                                 const float rcut,
                                 const std::vector<int> sec) {
  format_nbor_list_gpu(nlist, coord, type, gpu_inlist, array_int,
                       array_longlong, max_nbor_size, nloc, nall, 1, rcut, sec);
}

template <typename FPTYPE>
void test_encoding_decoding_nbor_info_gpu(uint_64* key,
                                          int* out_type,
                                          int* out_index,
                                          const int* in_type,
                                          const FPTYPE* in_dist,
                                          const int* in_index,
                                          const int size_of_array);
#endif  // DEEPMD_USE_CUDA || DEEPMD_USE_ROCM

}  // namespace deepmd

/// Rank both candidate sets together and fill angular slots before radial
/// slots. Return -1 if all selected neighbors fit, or the last zero-based
/// type index whose slots overflowed.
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
                          const std::vector<int>& sec_r);

/// Fill angular slots. Return -1 if all selected neighbors fit, or the last
/// zero-based type index whose slots overflowed.
template <typename FPTYPE>
int format_nlist_i_cpu(std::vector<int>& fmt_nei_idx_a,
                       const std::vector<FPTYPE>& posi,
                       const std::vector<int>& type,
                       const int& i_idx,
                       const std::vector<int>& nei_idx_a,
                       const float& rcut,
                       const std::vector<int>& sec_a);
