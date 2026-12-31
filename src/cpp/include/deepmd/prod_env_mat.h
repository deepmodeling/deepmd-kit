// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
#include <vector>

#include "device.h"
#include "neighbor_list.h"

namespace deepmd {

// Each frame has nall input coordinates and types, including ghosts. Input
// rows follow a permutation of local centers in ilist within each frame.
// Output rows follow local atom order. Negative physical center types yield
// only padding, with zero values, derivatives and displacements.
// With R = nframes * nloc, K = sec.back() and C = 4 (angular) or 1 (radial),
// allocate em[R,K,C], em_deriv[R,K,C,3], rij[R,K,3] and nlist[R,K]. The A
// variant uses f_type for neighbor selection when supplied. Both variants
// normalize by the physical center type. Overloads without nframes process one
// frame.
//
// CPU calls ignore max_nbor_size. For GPU calls, use NeighborSortWorkspace
// from fmt_nlist.h with (nframes, nloc, sec.size(), max_nbor_size). Provide
// int_count device integers in array_int and key_count device uint_64
// elements in array_longlong.

template <typename FPTYPE>
void prod_env_mat_a_cpu(FPTYPE* em,
                        FPTYPE* em_deriv,
                        FPTYPE* rij,
                        int* nlist,
                        const FPTYPE* coord,
                        const int* type,
                        const InputNlist& inlist,
                        const int max_nbor_size,
                        const FPTYPE* avg,
                        const FPTYPE* std,
                        const int nloc,
                        const int nall,
                        const int nframes,
                        const float rcut,
                        const float rcut_smth,
                        const std::vector<int> sec,
                        const int* f_type = nullptr);

template <typename FPTYPE>
inline void prod_env_mat_a_cpu(FPTYPE* em,
                               FPTYPE* em_deriv,
                               FPTYPE* rij,
                               int* nlist,
                               const FPTYPE* coord,
                               const int* type,
                               const InputNlist& inlist,
                               const int max_nbor_size,
                               const FPTYPE* avg,
                               const FPTYPE* std,
                               const int nloc,
                               const int nall,
                               const float rcut,
                               const float rcut_smth,
                               const std::vector<int> sec,
                               const int* f_type = nullptr) {
  prod_env_mat_a_cpu(em, em_deriv, rij, nlist, coord, type, inlist,
                     max_nbor_size, avg, std, nloc, nall, 1, rcut, rcut_smth,
                     sec, f_type);
}

template <typename FPTYPE>
void prod_env_mat_r_cpu(FPTYPE* em,
                        FPTYPE* em_deriv,
                        FPTYPE* rij,
                        int* nlist,
                        const FPTYPE* coord,
                        const int* type,
                        const InputNlist& inlist,
                        const int max_nbor_size,
                        const FPTYPE* avg,
                        const FPTYPE* std,
                        const int nloc,
                        const int nall,
                        const int nframes,
                        const float rcut,
                        const float rcut_smth,
                        const std::vector<int> sec);

template <typename FPTYPE>
inline void prod_env_mat_r_cpu(FPTYPE* em,
                               FPTYPE* em_deriv,
                               FPTYPE* rij,
                               int* nlist,
                               const FPTYPE* coord,
                               const int* type,
                               const InputNlist& inlist,
                               const int max_nbor_size,
                               const FPTYPE* avg,
                               const FPTYPE* std,
                               const int nloc,
                               const int nall,
                               const float rcut,
                               const float rcut_smth,
                               const std::vector<int> sec) {
  prod_env_mat_r_cpu(em, em_deriv, rij, nlist, coord, type, inlist,
                     max_nbor_size, avg, std, nloc, nall, 1, rcut, rcut_smth,
                     sec);
}

#if DEEPMD_USE_CUDA || DEEPMD_USE_ROCM
template <typename FPTYPE>
void prod_env_mat_a_gpu(FPTYPE* em,
                        FPTYPE* em_deriv,
                        FPTYPE* rij,
                        int* nlist,
                        const FPTYPE* coord,
                        const int* type,
                        const InputNlist& gpu_inlist,
                        int* array_int,
                        unsigned long long* array_longlong,
                        const int max_nbor_size,
                        const FPTYPE* avg,
                        const FPTYPE* std,
                        const int nloc,
                        const int nall,
                        const int nframes,
                        const float rcut,
                        const float rcut_smth,
                        const std::vector<int> sec,
                        const int* f_type = nullptr);

template <typename FPTYPE>
inline void prod_env_mat_a_gpu(FPTYPE* em,
                               FPTYPE* em_deriv,
                               FPTYPE* rij,
                               int* nlist,
                               const FPTYPE* coord,
                               const int* type,
                               const InputNlist& gpu_inlist,
                               int* array_int,
                               unsigned long long* array_longlong,
                               const int max_nbor_size,
                               const FPTYPE* avg,
                               const FPTYPE* std,
                               const int nloc,
                               const int nall,
                               const float rcut,
                               const float rcut_smth,
                               const std::vector<int> sec,
                               const int* f_type = nullptr) {
  prod_env_mat_a_gpu(em, em_deriv, rij, nlist, coord, type, gpu_inlist,
                     array_int, array_longlong, max_nbor_size, avg, std, nloc,
                     nall, 1, rcut, rcut_smth, sec, f_type);
}

template <typename FPTYPE>
void prod_env_mat_r_gpu(FPTYPE* em,
                        FPTYPE* em_deriv,
                        FPTYPE* rij,
                        int* nlist,
                        const FPTYPE* coord,
                        const int* type,
                        const InputNlist& gpu_inlist,
                        int* array_int,
                        unsigned long long* array_longlong,
                        const int max_nbor_size,
                        const FPTYPE* avg,
                        const FPTYPE* std,
                        const int nloc,
                        const int nall,
                        const int nframes,
                        const float rcut,
                        const float rcut_smth,
                        const std::vector<int> sec);

template <typename FPTYPE>
inline void prod_env_mat_r_gpu(FPTYPE* em,
                               FPTYPE* em_deriv,
                               FPTYPE* rij,
                               int* nlist,
                               const FPTYPE* coord,
                               const int* type,
                               const InputNlist& gpu_inlist,
                               int* array_int,
                               unsigned long long* array_longlong,
                               const int max_nbor_size,
                               const FPTYPE* avg,
                               const FPTYPE* std,
                               const int nloc,
                               const int nall,
                               const float rcut,
                               const float rcut_smth,
                               const std::vector<int> sec) {
  prod_env_mat_r_gpu(em, em_deriv, rij, nlist, coord, type, gpu_inlist,
                     array_int, array_longlong, max_nbor_size, avg, std, nloc,
                     nall, 1, rcut, rcut_smth, sec);
}
#endif  // DEEPMD_USE_CUDA || DEEPMD_USE_ROCM

}  // namespace deepmd
