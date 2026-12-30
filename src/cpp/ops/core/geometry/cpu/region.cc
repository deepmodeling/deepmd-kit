// SPDX-License-Identifier: LGPL-3.0-or-later
#include "region.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "errors.h"
#define BOXT_DIM 9

using namespace deepmd;

template <typename FPTYPE>
Region<FPTYPE>::Region() {
  boxt = new FPTYPE[BOXT_DIM];
  rec_boxt = new FPTYPE[BOXT_DIM];
  self_allocated = true;
}

template <typename FPTYPE>
Region<FPTYPE>::Region(FPTYPE* extern_boxt, FPTYPE* extern_rec_boxt) {
  boxt = extern_boxt;
  rec_boxt = extern_rec_boxt;
  self_allocated = false;
}

template <typename FPTYPE>
Region<FPTYPE>::~Region() {
  if (self_allocated) {
    delete[] boxt;
    delete[] rec_boxt;
  }
}

template struct deepmd::Region<double>;
template struct deepmd::Region<float>;

template <typename FPTYPE>
inline void tensor_dot_vec(FPTYPE* o_v, const FPTYPE* i_t, const FPTYPE* i_v) {
  o_v[0] = i_v[0] * i_t[0 * 3 + 0] + i_v[1] * i_t[0 * 3 + 1] +
           i_v[2] * i_t[0 * 3 + 2];
  o_v[1] = i_v[0] * i_t[1 * 3 + 0] + i_v[1] * i_t[1 * 3 + 1] +
           i_v[2] * i_t[1 * 3 + 2];
  o_v[2] = i_v[0] * i_t[2 * 3 + 0] + i_v[1] * i_t[2 * 3 + 1] +
           i_v[2] * i_t[2 * 3 + 2];
}

template <typename FPTYPE>
inline void tensor_t_dot_vec(FPTYPE* o_v,
                             const FPTYPE* i_t,
                             const FPTYPE* i_v) {
  o_v[0] = i_v[0] * i_t[0 * 3 + 0] + i_v[1] * i_t[1 * 3 + 0] +
           i_v[2] * i_t[2 * 3 + 0];
  o_v[1] = i_v[0] * i_t[0 * 3 + 1] + i_v[1] * i_t[1 * 3 + 1] +
           i_v[2] * i_t[2 * 3 + 1];
  o_v[2] = i_v[0] * i_t[0 * 3 + 2] + i_v[1] * i_t[1 * 3 + 2] +
           i_v[2] * i_t[2 * 3 + 2];
}

template <typename FPTYPE>
void deepmd::init_region_cpu(Region<FPTYPE>& region, const FPTYPE* boxt) {
  std::copy(boxt, boxt + BOXT_DIM, region.boxt);
  const FPTYPE determinant = detail::cell_determinant(region.boxt);
  detail::reciprocal_cell(region.rec_boxt, region.boxt,
                          FPTYPE(1) / determinant);
}

template <typename FPTYPE>
void deepmd::convert_to_inter_cpu(FPTYPE* ri,
                                  const Region<FPTYPE>& region,
                                  const FPTYPE* rp) {
  tensor_dot_vec(ri, region.rec_boxt, rp);
}

template <typename FPTYPE>
void deepmd::convert_to_phys_cpu(FPTYPE* rp,
                                 const Region<FPTYPE>& region,
                                 const FPTYPE* ri) {
  tensor_t_dot_vec(rp, region.boxt, ri);
}

template <typename FPTYPE>
FPTYPE deepmd::volume_cpu(const Region<FPTYPE>& region) {
  return std::abs(detail::cell_determinant(region.boxt));
}

template void deepmd::init_region_cpu<double>(deepmd::Region<double>& region,
                                              const double* boxt);

template void deepmd::init_region_cpu<float>(deepmd::Region<float>& region,
                                             const float* boxt);

template void deepmd::convert_to_inter_cpu<double>(
    double* ri, const deepmd::Region<double>& region, const double* rp);

template void deepmd::convert_to_inter_cpu<float>(
    float* ri, const deepmd::Region<float>& region, const float* rp);

template void deepmd::convert_to_phys_cpu<double>(
    double* ri, const deepmd::Region<double>& region, const double* rp);

template void deepmd::convert_to_phys_cpu<float>(
    float* ri, const deepmd::Region<float>& region, const float* rp);

template double deepmd::volume_cpu<double>(
    const deepmd::Region<double>& region);

template float deepmd::volume_cpu<float>(const deepmd::Region<float>& region);
