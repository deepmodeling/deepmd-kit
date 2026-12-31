// SPDX-License-Identifier: LGPL-3.0-or-later
#include "prod_env_mat.h"

#include "environment_cpu.h"

namespace {

template <int Components, typename T>
void produce_environment(T* em,
                         T* em_deriv,
                         T* rij,
                         int* nlist,
                         const T* coord,
                         const int* type,
                         const int* selection_type,
                         const deepmd::InputNlist& inlist,
                         const T* avg,
                         const T* stddev,
                         int nloc,
                         int nall,
                         int nframes,
                         float rcut,
                         float rcut_smth,
                         const std::vector<int>& sec) {
  const int nrows =
      deepmd::environment::check_batch(inlist, nframes, nloc, nall, sec);
  const int nnei = sec.back();
  const int_64 width = int_64(nnei) * Components;
  if (nrows == 0 || nnei == 0) {
    return;
  }

  // Input rows follow ilist within each frame. Outputs follow local atom
  // order, while coordinates and types also contain the frame's ghost atoms.
  std::vector<int> seen(nloc, -1);
  for (int row = 0; row < nrows; ++row) {
    const int center = inlist.ilist[row];
    const int count = inlist.numneigh[row];
    const int frame = row / nloc;
    if (center < 0 || center >= nloc || seen[center] == frame || count < 0 ||
        (count && !inlist.firstneigh[row])) {
      throw deepmd::deepmd_exception("Invalid neighbor row " +
                                     std::to_string(row) + ".");
    }
    seen[center] = frame;
  }
  int status = deepmd::environment::Complete;
#pragma omp parallel for
  for (int_64 row = 0; row < nrows; ++row) {
    const int_64 frame = row / nloc;
    const int center = inlist.ilist[row];
    const int_64 output = frame * nloc + center;
    const T* positions = coord + frame * nall * 3;
    int* neighbors = nlist + output * nnei;
    T* values = em + output * width;
    T* deriv = em_deriv + output * width * 3;
    const int result = deepmd::environment::format_row(
        neighbors, positions, type + frame * nall, center,
        inlist.firstneigh[row], inlist.numneigh[row], rcut, sec, nall,
        inlist.mask, selection_type + frame * nall);
    if (result < deepmd::environment::Complete) {
#pragma omp critical
      {
        status = std::min(status, result);
      }
      continue;
    }
    const int t = type[frame * nall + center];
    if (t < 0) {
      std::fill_n(values, width, T(0));
      std::fill_n(deriv, width * 3, T(0));
      std::fill_n(rij + output * nnei * 3, 3 * int_64(nnei), T(0));
      continue;
    }
    deepmd::environment::evaluate_row<Components>(
        values, deriv, rij + output * nnei * 3, positions, center, neighbors,
        sec, rcut_smth, rcut);

    // Normalization uses the physical center type, including when all
    // neighbors share one selection quota. Empty slots contribute -avg/std.
    const int_64 offset = int_64(t) * width;
    for (int_64 k = 0; k < width; ++k) {
      values[k] = (values[k] - avg[offset + k]) / stddev[offset + k];
      for (int d = 0; d < 3; ++d) {
        deriv[3 * k + d] /= stddev[offset + k];
      }
    }
  }
  deepmd::environment::check_row(status);
}

}  // namespace

template <typename FPTYPE>
void deepmd::prod_env_mat_a_cpu(FPTYPE* em,
                                FPTYPE* em_deriv,
                                FPTYPE* rij,
                                int* nlist,
                                const FPTYPE* coord,
                                const int* type,
                                const InputNlist& inlist,
                                const int,
                                const FPTYPE* avg,
                                const FPTYPE* std,
                                const int nloc,
                                const int nall,
                                const int nframes,
                                const float rcut,
                                const float rcut_smth,
                                const std::vector<int> sec,
                                const int* f_type) {
  produce_environment<4>(em, em_deriv, rij, nlist, coord, type,
                         f_type ? f_type : type, inlist, avg, std, nloc, nall,
                         nframes, rcut, rcut_smth, sec);
}

template <typename FPTYPE>
void deepmd::prod_env_mat_r_cpu(FPTYPE* em,
                                FPTYPE* em_deriv,
                                FPTYPE* rij,
                                int* nlist,
                                const FPTYPE* coord,
                                const int* type,
                                const InputNlist& inlist,
                                const int,
                                const FPTYPE* avg,
                                const FPTYPE* std,
                                const int nloc,
                                const int nall,
                                const int nframes,
                                const float rcut,
                                const float rcut_smth,
                                const std::vector<int> sec) {
  produce_environment<1>(em, em_deriv, rij, nlist, coord, type, type, inlist,
                         avg, std, nloc, nall, nframes, rcut, rcut_smth, sec);
}

template void deepmd::prod_env_mat_a_cpu<double>(double* em,
                                                 double* em_deriv,
                                                 double* rij,
                                                 int* nlist,
                                                 const double* coord,
                                                 const int* type,
                                                 const InputNlist& inlist,
                                                 const int max_nbor_size,
                                                 const double* avg,
                                                 const double* std,
                                                 const int nloc,
                                                 const int nall,
                                                 const int nframes,
                                                 const float rcut,
                                                 const float rcut_smth,
                                                 const std::vector<int> sec,
                                                 const int* f_type);

template void deepmd::prod_env_mat_a_cpu<float>(float* em,
                                                float* em_deriv,
                                                float* rij,
                                                int* nlist,
                                                const float* coord,
                                                const int* type,
                                                const InputNlist& inlist,
                                                const int max_nbor_size,
                                                const float* avg,
                                                const float* std,
                                                const int nloc,
                                                const int nall,
                                                const int nframes,
                                                const float rcut,
                                                const float rcut_smth,
                                                const std::vector<int> sec,
                                                const int* f_type);

template void deepmd::prod_env_mat_r_cpu<double>(double* em,
                                                 double* em_deriv,
                                                 double* rij,
                                                 int* nlist,
                                                 const double* coord,
                                                 const int* type,
                                                 const InputNlist& inlist,
                                                 const int max_nbor_size,
                                                 const double* avg,
                                                 const double* std,
                                                 const int nloc,
                                                 const int nall,
                                                 const int nframes,
                                                 const float rcut,
                                                 const float rcut_smth,
                                                 const std::vector<int> sec);

template void deepmd::prod_env_mat_r_cpu<float>(float* em,
                                                float* em_deriv,
                                                float* rij,
                                                int* nlist,
                                                const float* coord,
                                                const int* type,
                                                const InputNlist& inlist,
                                                const int max_nbor_size,
                                                const float* avg,
                                                const float* std,
                                                const int nloc,
                                                const int nall,
                                                const int nframes,
                                                const float rcut,
                                                const float rcut_smth,
                                                const std::vector<int> sec);
