// SPDX-License-Identifier: LGPL-3.0-or-later
#ifndef __SimulationRegion_Impl_h_wanghan__
#define __SimulationRegion_Impl_h_wanghan__

#include <algorithm>
#include <cmath>

#include "region.h"

template <typename VALUETYPE>
SimulationRegion<VALUETYPE>::~SimulationRegion() {}

template <typename VALUETYPE>
SimulationRegion<VALUETYPE>::SimulationRegion() {
  is_periodic[0] = is_periodic[1] = is_periodic[2] = true;
  std::fill(boxt, boxt + SPACENDIM * SPACENDIM, 0);
  std::fill(boxt_bk, boxt_bk + SPACENDIM * SPACENDIM, 0);
  std::fill(origin, origin + SPACENDIM, 0);
}

template <typename VALUETYPE>
void SimulationRegion<VALUETYPE>::backup() {
  for (int ii = 0; ii < SPACENDIM * SPACENDIM; ++ii) {
    boxt_bk[ii] = boxt[ii];
  }
}

template <typename VALUETYPE>
void SimulationRegion<VALUETYPE>::recover() {
  reinitBox(boxt_bk);
}

template <typename VALUETYPE>
inline void SimulationRegion<VALUETYPE>::reinitBox(const double* boxv_) {
  for (int ii = 0; ii < SPACENDIM * SPACENDIM; ++ii) {
    boxt[ii] = boxv_[ii];
  }
  computeVolume();
  computeRecBox();
  computeShiftVec();
}

template <typename VALUETYPE>
inline void SimulationRegion<VALUETYPE>::affineTransform(
    const double* affine_map) {
  double transformed[SPACENDIM * SPACENDIM];
  for (int d = 0; d < SPACENDIM; ++d) {
    deepmd::dotmv3(transformed + d * SPACENDIM, affine_map,
                   boxt + d * SPACENDIM);
  }
  reinitBox(transformed);
}

template <typename VALUETYPE>
inline void SimulationRegion<VALUETYPE>::reinitOrigin(const double* orig) {
  for (int ii = 0; ii < SPACENDIM; ++ii) {
    origin[ii] = orig[ii];
  }
}

template <typename VALUETYPE>
inline void SimulationRegion<VALUETYPE>::reinitOrigin(
    const std::vector<double>& orig) {
  for (int ii = 0; ii < SPACENDIM; ++ii) {
    origin[ii] = orig[ii];
  }
}

template <typename VALUETYPE>
void SimulationRegion<VALUETYPE>::computeShiftVec() {
  int tmp_idx[3];
  int& ii(tmp_idx[0]);
  int& jj(tmp_idx[1]);
  int& kk(tmp_idx[2]);
  for (ii = -DBOX_XX; ii <= DBOX_XX; ++ii) {
    for (jj = -DBOX_YY; jj <= DBOX_YY; ++jj) {
      for (kk = -DBOX_ZZ; kk <= DBOX_ZZ; ++kk) {
        double* posi = getShiftVec(getShiftIndex(tmp_idx));
        double* inter_posi = getInterShiftVec(getShiftIndex(tmp_idx));
        inter_posi[0] = ii;
        inter_posi[1] = jj;
        inter_posi[2] = kk;
        deepmd::dotmtv3(posi, boxt, inter_posi);
      }
    }
  }
}

template <typename VALUETYPE>
inline double* SimulationRegion<VALUETYPE>::getShiftVec(const int index) {
  return shift_vec + SPACENDIM * index;
}

template <typename VALUETYPE>
inline const double* SimulationRegion<VALUETYPE>::getShiftVec(
    const int index) const {
  return shift_vec + SPACENDIM * index;
}

template <typename VALUETYPE>
inline double* SimulationRegion<VALUETYPE>::getInterShiftVec(const int index) {
  return inter_shift_vec + SPACENDIM * index;
}

template <typename VALUETYPE>
inline const double* SimulationRegion<VALUETYPE>::getInterShiftVec(
    const int index) const {
  return inter_shift_vec + SPACENDIM * index;
}

template <typename VALUETYPE>
inline int SimulationRegion<VALUETYPE>::getShiftIndex(const int* idx) const {
  return index3to1(idx[0], idx[1], idx[2]);
}

template <typename VALUETYPE>
inline int SimulationRegion<VALUETYPE>::getNullShiftIndex() const {
  return index3to1(0, 0, 0);
}

template <typename VALUETYPE>
inline int SimulationRegion<VALUETYPE>::compactIndex(const int* idx) {
  return index3to1(idx[0], idx[1], idx[2]);
}

template <typename VALUETYPE>
inline void SimulationRegion<VALUETYPE>::shiftCoord(const int* idx,
                                                    VALUETYPE& x,
                                                    VALUETYPE& y,
                                                    VALUETYPE& z) const {
  const double* shift = getShiftVec(getShiftIndex(idx));
  x += shift[0];
  y += shift[1];
  z += shift[2];
}

template <typename VALUETYPE>
inline typename SimulationRegion<VALUETYPE>::Image
SimulationRegion<VALUETYPE>::nearestImage(const VALUETYPE* r0,
                                          const VALUETYPE* r1) const {
  Image image;
  for (int d = 0; d < SPACENDIM; ++d) {
    image.delta[d] = r0[d] - r1[d];
  }
  double fractional[SPACENDIM];
  phys2Inter(fractional, image.delta);
  for (int d = 0; d < SPACENDIM; ++d) {
    image.shift[d] = 0;
    if (!is_periodic[d]) {
      continue;
    }
    if (fractional[d] >= 0.5) {
      fractional[d] -= 1.0;
      image.shift[d] = -1;
    } else if (fractional[d] < -0.5) {
      fractional[d] += 1.0;
      image.shift[d] = 1;
    }
  }
  inter2Phys(image.delta, fractional);
  return image;
}

template <typename VALUETYPE>
inline void SimulationRegion<VALUETYPE>::diffNearestNeighbor(
    const VALUETYPE* r0, const VALUETYPE* r1, VALUETYPE* phys) const {
  const Image image = nearestImage(r0, r1);
  std::copy_n(image.delta, SPACENDIM, phys);
}

template <typename VALUETYPE>
inline void SimulationRegion<VALUETYPE>::diffNearestNeighbor(
    const VALUETYPE x0,
    const VALUETYPE y0,
    const VALUETYPE z0,
    const VALUETYPE x1,
    const VALUETYPE y1,
    const VALUETYPE z1,
    VALUETYPE& dx,
    VALUETYPE& dy,
    VALUETYPE& dz) const {
  const VALUETYPE r0[] = {x0, y0, z0};
  const VALUETYPE r1[] = {x1, y1, z1};
  const Image image = nearestImage(r0, r1);
  dx = image.delta[0];
  dy = image.delta[1];
  dz = image.delta[2];
}

template <typename VALUETYPE>
inline void SimulationRegion<VALUETYPE>::diffNearestNeighbor(
    const VALUETYPE x0,
    const VALUETYPE y0,
    const VALUETYPE z0,
    const VALUETYPE x1,
    const VALUETYPE y1,
    const VALUETYPE z1,
    VALUETYPE& dx,
    VALUETYPE& dy,
    VALUETYPE& dz,
    int& shift_x,
    int& shift_y,
    int& shift_z) const {
  const VALUETYPE r0[] = {x0, y0, z0};
  const VALUETYPE r1[] = {x1, y1, z1};
  const Image image = nearestImage(r0, r1);
  dx = image.delta[0];
  dy = image.delta[1];
  dz = image.delta[2];
  shift_x = image.shift[0];
  shift_y = image.shift[1];
  shift_z = image.shift[2];
}

template <typename VALUETYPE>
inline void SimulationRegion<VALUETYPE>::diffNearestNeighbor(
    const VALUETYPE x0,
    const VALUETYPE y0,
    const VALUETYPE z0,
    const VALUETYPE x1,
    const VALUETYPE y1,
    const VALUETYPE z1,
    VALUETYPE& dx,
    VALUETYPE& dy,
    VALUETYPE& dz,
    VALUETYPE& shift_x,
    VALUETYPE& shift_y,
    VALUETYPE& shift_z) const {
  const VALUETYPE r0[] = {x0, y0, z0};
  const VALUETYPE r1[] = {x1, y1, z1};
  const Image image = nearestImage(r0, r1);
  dx = image.delta[0];
  dy = image.delta[1];
  dz = image.delta[2];
  const double* shift = getShiftVec(getShiftIndex(image.shift));
  shift_x = shift[0];
  shift_y = shift[1];
  shift_z = shift[2];
}

template <typename VALUETYPE>
inline void SimulationRegion<VALUETYPE>::phys2Inter(
    double* i_v, const VALUETYPE* p_v_) const {
  double p_v[3];
  for (int dd = 0; dd < 3; ++dd) {
    p_v[dd] = p_v_[dd];
  }
  deepmd::dotmv3(i_v, rec_boxt, p_v);
}

template <typename VALUETYPE>
inline void SimulationRegion<VALUETYPE>::inter2Phys(VALUETYPE* p_v_,
                                                    const double* i_v) const {
  double p_v[3];
  deepmd::dotmtv3(p_v, boxt, i_v);
  for (int dd = 0; dd < 3; ++dd) {
    p_v_[dd] = p_v[dd];
  }
}

template <typename VALUETYPE>
inline void SimulationRegion<VALUETYPE>::toFaceDistance(double* dd) const {
  double tmp[3];
  deepmd::cprod(boxt + 3, boxt + 6, tmp);
  dd[0] = volume * deepmd::invsqrt(deepmd::dot3(tmp, tmp));
  deepmd::cprod(boxt + 6, boxt + 0, tmp);
  dd[1] = volume * deepmd::invsqrt(deepmd::dot3(tmp, tmp));
  deepmd::cprod(boxt + 0, boxt + 3, tmp);
  dd[2] = volume * deepmd::invsqrt(deepmd::dot3(tmp, tmp));
}

template <typename VALUETYPE>
inline void SimulationRegion<VALUETYPE>::computeVolume() {
  const double determinant = deepmd::detail::cell_determinant(boxt);
  volume = std::abs(determinant);
  inverse_determinant = 1.0 / determinant;
}

template <typename VALUETYPE>
inline void SimulationRegion<VALUETYPE>::computeRecBox() {
  deepmd::detail::reciprocal_cell(rec_boxt, boxt, inverse_determinant);
}

#endif
