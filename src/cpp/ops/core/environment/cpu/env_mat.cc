// SPDX-License-Identifier: LGPL-3.0-or-later
#include "env_mat.h"

#include "environment_cpu.h"

namespace {

template <int Components, typename T>
void evaluate_center(std::vector<T>& values,
                     std::vector<T>& deriv,
                     std::vector<T>& rij,
                     const std::vector<T>& coord,
                     int center,
                     const std::vector<int>& neighbors,
                     const std::vector<int>& sec,
                     deepmd::detail::type_identity_t<T> rmin,
                     deepmd::detail::type_identity_t<T> rmax,
                     const SimulationRegion<T>* region = nullptr) {
  const std::size_t nnei = sec.back();
  values.resize(nnei * Components);
  deriv.resize(nnei * Components * 3);
  rij.resize(nnei * 3);
  deepmd::environment::evaluate_row<Components>(
      values.data(), deriv.data(), rij.data(), coord.data(), center,
      neighbors.data(), sec, rmin, rmax, region);
}

}  // namespace

void env_mat_a(std::vector<double>& values,
               std::vector<double>& deriv,
               std::vector<double>& rij,
               const std::vector<double>& posi,
               const int& ntypes,
               const std::vector<int>& type,
               const SimulationRegion<double>& region,
               const bool& b_pbc,
               const int& i_idx,
               const std::vector<int>& fmt_nlist,
               const std::vector<int>& sec,
               const double& rmin,
               const double& rmax) {
  evaluate_center<4>(values, deriv, rij, posi, i_idx, fmt_nlist, sec, rmin,
                     rmax, b_pbc ? &region : nullptr);
}

template <typename FPTYPE>
void deepmd::env_mat_a_cpu(std::vector<FPTYPE>& values,
                           std::vector<FPTYPE>& deriv,
                           std::vector<FPTYPE>& rij,
                           const std::vector<FPTYPE>& posi,
                           const std::vector<int>& type,
                           const int& i_idx,
                           const std::vector<int>& fmt_nlist,
                           const std::vector<int>& sec,
                           const float& rmin,
                           const float& rmax) {
  evaluate_center<4>(values, deriv, rij, posi, i_idx, fmt_nlist, sec, rmin,
                     rmax);
}

void env_mat_r(std::vector<double>& values,
               std::vector<double>& deriv,
               std::vector<double>& rij,
               const std::vector<double>& posi,
               const int& ntypes,
               const std::vector<int>& type,
               const SimulationRegion<double>& region,
               const bool& b_pbc,
               const int& i_idx,
               const std::vector<int>& fmt_nlist,
               const std::vector<int>& sec,
               const double& rmin,
               const double& rmax) {
  evaluate_center<1>(values, deriv, rij, posi, i_idx, fmt_nlist, sec, rmin,
                     rmax, b_pbc ? &region : nullptr);
}

template <typename FPTYPE>
void deepmd::env_mat_r_cpu(std::vector<FPTYPE>& values,
                           std::vector<FPTYPE>& deriv,
                           std::vector<FPTYPE>& rij,
                           const std::vector<FPTYPE>& posi,
                           const std::vector<int>& type,
                           const int& i_idx,
                           const std::vector<int>& fmt_nlist,
                           const std::vector<int>& sec,
                           const float& rmin,
                           const float& rmax) {
  evaluate_center<1>(values, deriv, rij, posi, i_idx, fmt_nlist, sec, rmin,
                     rmax);
}

template void deepmd::env_mat_a_cpu<double>(
    std::vector<double>& descrpt_a,
    std::vector<double>& descrpt_a_deriv,
    std::vector<double>& rij_a,
    const std::vector<double>& posi,
    const std::vector<int>& type,
    const int& i_idx,
    const std::vector<int>& fmt_nlist,
    const std::vector<int>& sec,
    const float& rmin,
    const float& rmax);

template void deepmd::env_mat_a_cpu<float>(std::vector<float>& descrpt_a,
                                           std::vector<float>& descrpt_a_deriv,
                                           std::vector<float>& rij_a,
                                           const std::vector<float>& posi,
                                           const std::vector<int>& type,
                                           const int& i_idx,
                                           const std::vector<int>& fmt_nlist,
                                           const std::vector<int>& sec,
                                           const float& rmin,
                                           const float& rmax);

template void deepmd::env_mat_r_cpu<double>(
    std::vector<double>& descrpt_r,
    std::vector<double>& descrpt_r_deriv,
    std::vector<double>& rij_r,
    const std::vector<double>& posi,
    const std::vector<int>& type,
    const int& i_idx,
    const std::vector<int>& fmt_nlist,
    const std::vector<int>& sec,
    const float& rmin,
    const float& rmax);

template void deepmd::env_mat_r_cpu<float>(std::vector<float>& descrpt_r,
                                           std::vector<float>& descrpt_r_deriv,
                                           std::vector<float>& rij_r,
                                           const std::vector<float>& posi,
                                           const std::vector<int>& type,
                                           const int& i_idx,
                                           const std::vector<int>& fmt_nlist,
                                           const std::vector<int>& sec,
                                           const float& rmin,
                                           const float& rmax);
