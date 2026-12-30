// SPDX-License-Identifier: LGPL-3.0-or-later
#include "region.h"

#include <algorithm>
#include <cmath>
#include <utility>

#include "utilities.h"

using namespace deepmd;

namespace {
constexpr int kCellSize = 9;
}

template <typename FPTYPE>
Region<FPTYPE>::Region()
    : boxt(new FPTYPE[2 * kCellSize]{}),
      rec_boxt(boxt + kCellSize),
      self_allocated(true) {}

template <typename FPTYPE>
Region<FPTYPE>::Region(FPTYPE* extern_boxt, FPTYPE* extern_rec_boxt)
    : boxt(extern_boxt), rec_boxt(extern_rec_boxt), self_allocated(false) {}

template <typename FPTYPE>
Region<FPTYPE>::Region(const Region& other)
    : boxt(other.boxt),
      rec_boxt(other.rec_boxt),
      self_allocated(other.self_allocated) {
  if (self_allocated) {
    boxt = new FPTYPE[2 * kCellSize];
    rec_boxt = boxt + kCellSize;
    std::copy_n(other.boxt, 2 * kCellSize, boxt);
  }
}

template <typename FPTYPE>
Region<FPTYPE>& Region<FPTYPE>::operator=(Region other) {
  std::swap(boxt, other.boxt);
  std::swap(rec_boxt, other.rec_boxt);
  std::swap(self_allocated, other.self_allocated);
  return *this;
}

template <typename FPTYPE>
Region<FPTYPE>::~Region() {
  if (self_allocated) {
    delete[] boxt;
  }
}

template struct deepmd::Region<double>;
template struct deepmd::Region<float>;

template <typename FPTYPE>
void deepmd::init_region_cpu(Region<FPTYPE>& region, const FPTYPE* boxt) {
  std::copy_n(boxt, kCellSize, region.boxt);
  const FPTYPE determinant = detail::cell_determinant(region.boxt);
  detail::reciprocal_cell(region.rec_boxt, region.boxt,
                          FPTYPE(1) / determinant);
}

template <typename FPTYPE>
void deepmd::convert_to_inter_cpu(FPTYPE* ri,
                                  const Region<FPTYPE>& region,
                                  const FPTYPE* rp) {
  dotmv3(ri, region.rec_boxt, rp);
}

template <typename FPTYPE>
void deepmd::convert_to_phys_cpu(FPTYPE* rp,
                                 const Region<FPTYPE>& region,
                                 const FPTYPE* ri) {
  dotmtv3(rp, region.boxt, ri);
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
