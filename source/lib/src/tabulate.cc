// SPDX-License-Identifier: LGPL-3.0-or-later
#include "tabulate.h"

#include <string.h>

#include <cmath>
#include <iostream>
#include <string>
#include <vector>

/*
    This inline function was designed to get the table info and bias value for
   current input xx! lower:      indicate the lower boundary of the first table;
    upper:      indicate the upper boundary of the first table as well as the
   lower boundary of the second table; max:        indicate the upper boundary
   of the second table; stride0:    indicate the stride of the first table;
    stride1:    indicate the stride of the second table;
    xx:         indicate the inputs value;
    table_idx:  indicate the location of table info of input value xx;
*/
template <typename FPTYPE>
inline int locate_high_tail_xx(const FPTYPE& lower,
                               const FPTYPE& upper,
                               const FPTYPE& max,
                               const FPTYPE& stride0,
                               const FPTYPE& stride1) {
  const FPTYPE boundary_xx = std::nextafter(max, lower);
  const int first_stride = int((upper - lower) / stride0);
  return first_stride + int((boundary_xx - upper) / stride1);
}

template <typename FPTYPE>
inline int locate_high_tail_xx_se_t(const FPTYPE& lower,
                                    const FPTYPE& upper,
                                    const FPTYPE& min,
                                    const FPTYPE& max,
                                    const FPTYPE& stride0,
                                    const FPTYPE& stride1) {
  const FPTYPE boundary_xx = std::nextafter(max, min);
  const int first_stride =
      int((lower - min) / stride1) + int((upper - lower) / stride0);
  return first_stride + int((boundary_xx - upper) / stride1);
}

template <typename FPTYPE>
inline void locate_xx(const FPTYPE& lower,
                      const FPTYPE& upper,
                      const FPTYPE& max,
                      const FPTYPE& stride0,
                      const FPTYPE& stride1,
                      FPTYPE& xx,
                      int& table_idx,
                      FPTYPE& extrapolate_delta) {
  const FPTYPE orig_xx = xx;
  extrapolate_delta = (FPTYPE)0.;
  if (xx < lower) {
    table_idx = 0;
    xx = (FPTYPE)0.;
    extrapolate_delta = orig_xx - lower;
  } else if (xx < upper) {
    table_idx = (int)((xx - lower) / stride0);
    xx -= (table_idx * stride0 + lower);
  } else if (xx < max) {
    int first_stride = int((upper - lower) / stride0);
    table_idx = first_stride + (int)((xx - upper) / stride1);
    xx -= ((table_idx - first_stride) * stride1 + upper);
  } else {
    int first_stride = int((upper - lower) / stride0);
    table_idx = locate_high_tail_xx(lower, upper, max, stride0, stride1);
    xx = max - ((table_idx - first_stride) * stride1 + upper);
    extrapolate_delta = orig_xx - max;
  }
}

template <typename FPTYPE>
inline void locate_xx_se_t(const FPTYPE& lower,
                           const FPTYPE& upper,
                           const FPTYPE& min,
                           const FPTYPE& max,
                           const FPTYPE& stride0,
                           const FPTYPE& stride1,
                           FPTYPE& xx,
                           int& table_idx,
                           FPTYPE& extrapolate_delta) {
  const FPTYPE orig_xx = xx;
  extrapolate_delta = (FPTYPE)0.;
  if (xx < min) {
    table_idx = 0;
    xx = (FPTYPE)0.;
    extrapolate_delta = orig_xx - min;
  } else if (xx < lower) {
    table_idx = (int)((xx - min) / stride1);
    xx -= (table_idx * stride1 + min);
  } else if (xx < upper) {
    int first_stride = int((lower - min) / stride1);
    table_idx = first_stride + (int)((xx - lower) / stride0);
    xx -= ((table_idx - first_stride) * stride0 + lower);
  } else if (xx < max) {
    int first_stride =
        int((lower - min) / stride1) + int((upper - lower) / stride0);
    table_idx = first_stride + (int)((xx - upper) / stride1);
    xx -= ((table_idx - first_stride) * stride1 + upper);
  } else {
    int first_stride =
        int((lower - min) / stride1) + int((upper - lower) / stride0);
    table_idx =
        locate_high_tail_xx_se_t(lower, upper, min, max, stride0, stride1);
    xx = max - ((table_idx - first_stride) * stride1 + upper);
    extrapolate_delta = orig_xx - max;
  }
}

template <typename FPTYPE, int size>
inline FPTYPE dot(const FPTYPE (&a)[size], const FPTYPE (&b)[size]) {
  FPTYPE result = (FPTYPE)0.;
  for (int ii = 0; ii < size; ++ii) {
    result += a[ii] * b[ii];
  }
  return result;
}

template <typename FPTYPE>
inline FPTYPE polynomial5(const FPTYPE& a0,
                          const FPTYPE& a1,
                          const FPTYPE& a2,
                          const FPTYPE& a3,
                          const FPTYPE& a4,
                          const FPTYPE& a5,
                          const FPTYPE& xx) {
  return a0 + (a1 + (a2 + (a3 + (a4 + a5 * xx) * xx) * xx) * xx) * xx;
}

template <typename FPTYPE>
inline FPTYPE polynomial5_grad(const FPTYPE& a1,
                               const FPTYPE& a2,
                               const FPTYPE& a3,
                               const FPTYPE& a4,
                               const FPTYPE& a5,
                               const FPTYPE& xx) {
  return a1 +
         ((FPTYPE)2. * a2 +
          ((FPTYPE)3. * a3 + ((FPTYPE)4. * a4 + (FPTYPE)5. * a5 * xx) * xx) *
              xx) *
             xx;
}

template <typename FPTYPE>
inline FPTYPE extrapolated_polynomial5(const FPTYPE& a0,
                                       const FPTYPE& a1,
                                       const FPTYPE& a2,
                                       const FPTYPE& a3,
                                       const FPTYPE& a4,
                                       const FPTYPE& a5,
                                       const FPTYPE& xx,
                                       const FPTYPE& extrapolate_delta) {
  const FPTYPE val = polynomial5(a0, a1, a2, a3, a4, a5, xx);
  if (extrapolate_delta == (FPTYPE)0.) {
    return val;
  }
  return val + polynomial5_grad(a1, a2, a3, a4, a5, xx) * extrapolate_delta;
}

namespace {

template <typename FPTYPE, int NDESCRPT, bool ENABLE_SE_ATTEN>
void tabulate_fusion_se_a_cpu_kernel(FPTYPE* __restrict__ out,
                                     const FPTYPE* __restrict__ table,
                                     const FPTYPE* __restrict__ table_info,
                                     const FPTYPE* __restrict__ em_x,
                                     const FPTYPE* __restrict__ em,
                                     const FPTYPE* __restrict__ two_embed,
                                     const int nloc,
                                     const int nnei,
                                     const int last_layer_size,
                                     const bool is_sorted) {
  const size_t out_atom_stride =
      static_cast<size_t>(NDESCRPT) * last_layer_size;
  if (nnei <= 0) {
    memset(out, 0,
           sizeof(FPTYPE) * static_cast<size_t>(nloc) * out_atom_stride);
    return;
  }
  const FPTYPE lower = table_info[0];
  const FPTYPE upper = table_info[1];
  const FPTYPE _max = table_info[2];
  const FPTYPE stride0 = table_info[3];
  const FPTYPE stride1 = table_info[4];
  const size_t stride_tbl = static_cast<size_t>(last_layer_size) * 6;
  constexpr int V = (sizeof(FPTYPE) == 4) ? 8 : 4;

#pragma omp parallel for
  for (int ii = 0; ii < nloc; ii++) {
    FPTYPE* __restrict__ out_i =
        out + static_cast<size_t>(ii) * out_atom_stride;
    memset(out_i, 0, sizeof(FPTYPE) * out_atom_stride);
    const FPTYPE* __restrict__ em_x_i = em_x + static_cast<size_t>(ii) * nnei;
    const FPTYPE* __restrict__ em_i =
        em + static_cast<size_t>(ii) * nnei * NDESCRPT;
    const FPTYPE ago = em_x_i[nnei - 1];
    bool unloop = false;
    FPTYPE ll[NDESCRPT];
    alignas(64) FPTYPE a0[V], a1[V], a2[V], a3[V], a4[V], a5[V];

    for (int jj = 0; jj < nnei; jj++) {
      const FPTYPE* __restrict__ em_ij =
          em_i + static_cast<size_t>(jj) * NDESCRPT;
      FPTYPE xx = em_x_i[jj];
      if (is_sorted && ago == xx && em_ij[1] == (FPTYPE)0. &&
          em_ij[2] == (FPTYPE)0. && em_ij[3] == (FPTYPE)0.) {
        unloop = true;
      }
      const FPTYPE rep =
          unloop ? static_cast<FPTYPE>(nnei - jj) : static_cast<FPTYPE>(1.);
      for (int mm = 0; mm < NDESCRPT; ++mm) {
        ll[mm] = em_ij[mm] * rep;
      }
      int table_idx = 0;
      FPTYPE extrapolate_delta = (FPTYPE)0.;
      locate_xx(lower, upper, _max, stride0, stride1, xx, table_idx,
                extrapolate_delta);
      const FPTYPE* __restrict__ t_row =
          table + static_cast<size_t>(table_idx) * stride_tbl;
      const FPTYPE* __restrict__ two_ij =
          ENABLE_SE_ATTEN ? (two_embed + (static_cast<size_t>(ii) * nnei + jj) *
                                             last_layer_size)
                          : nullptr;

      if (extrapolate_delta != (FPTYPE)0.) {
        // Rare C1 linear extrapolation tail: evaluate p(x) + delta * p'(x)
        // directly to preserve ULP-level finite-difference accuracy.
        for (int kk = 0; kk < last_layer_size; ++kk) {
          const int base = 6 * kk;
          FPTYPE var = extrapolated_polynomial5(
              t_row[base + 0], t_row[base + 1], t_row[base + 2],
              t_row[base + 3], t_row[base + 4], t_row[base + 5], xx,
              extrapolate_delta);
          if (ENABLE_SE_ATTEN) {
            var = var * two_ij[kk] + var;
          }
          for (int mm = 0; mm < NDESCRPT; ++mm) {
            out_i[mm * last_layer_size + kk] += var * ll[mm];
          }
        }
        if (unloop) {
          break;
        }
        continue;
      }

      const FPTYPE x2 = xx * xx;
      const FPTYPE x3 = x2 * xx;
      const FPTYPE x4 = x2 * x2;
      const FPTYPE x5 = x4 * xx;
      const FPTYPE w1 = xx;
      const FPTYPE w2 = x2;
      const FPTYPE w3 = x3;
      const FPTYPE w4 = x4;
      const FPTYPE w5 = x5;

      if (NDESCRPT == 4) {
        const FPTYPE l0 = ll[0];
        const FPTYPE l1 = ll[1];
        const FPTYPE l2 = ll[2];
        const FPTYPE l3 = ll[3];
        FPTYPE* __restrict__ o0 = out_i;
        FPTYPE* __restrict__ o1 = out_i + last_layer_size;
        FPTYPE* __restrict__ o2 = out_i + 2 * last_layer_size;
        FPTYPE* __restrict__ o3 = out_i + 3 * last_layer_size;
        int kk = 0;
        for (; kk + V <= last_layer_size; kk += V) {
          const FPTYPE* __restrict__ tp = t_row + 6 * kk;
          for (int v = 0; v < V; ++v) {
            a0[v] = tp[6 * v + 0];
            a1[v] = tp[6 * v + 1];
            a2[v] = tp[6 * v + 2];
            a3[v] = tp[6 * v + 3];
            a4[v] = tp[6 * v + 4];
            a5[v] = tp[6 * v + 5];
          }
#pragma omp simd
          for (int v = 0; v < V; ++v) {
            FPTYPE var = ((a0[v] + a1[v] * w1) + (a2[v] * w2 + a3[v] * w3)) +
                         (a4[v] * w4 + a5[v] * w5);
            if (ENABLE_SE_ATTEN) {
              var = var * two_ij[kk + v] + var;
            }
            o0[kk + v] += var * l0;
            o1[kk + v] += var * l1;
            o2[kk + v] += var * l2;
            o3[kk + v] += var * l3;
          }
        }
        for (; kk < last_layer_size; ++kk) {
          const int base = 6 * kk;
          FPTYPE var = ((t_row[base + 0] + t_row[base + 1] * w1) +
                        (t_row[base + 2] * w2 + t_row[base + 3] * w3)) +
                       (t_row[base + 4] * w4 + t_row[base + 5] * w5);
          if (ENABLE_SE_ATTEN) {
            var = var * two_ij[kk] + var;
          }
          o0[kk] += var * l0;
          o1[kk] += var * l1;
          o2[kk] += var * l2;
          o3[kk] += var * l3;
        }
      } else {
        int kk = 0;
        for (; kk + V <= last_layer_size; kk += V) {
          const FPTYPE* __restrict__ tp = t_row + 6 * kk;
          for (int v = 0; v < V; ++v) {
            a0[v] = tp[6 * v + 0];
            a1[v] = tp[6 * v + 1];
            a2[v] = tp[6 * v + 2];
            a3[v] = tp[6 * v + 3];
            a4[v] = tp[6 * v + 4];
            a5[v] = tp[6 * v + 5];
          }
          alignas(64) FPTYPE var_v[V];
#pragma omp simd
          for (int v = 0; v < V; ++v) {
            FPTYPE var = ((a0[v] + a1[v] * w1) + (a2[v] * w2 + a3[v] * w3)) +
                         (a4[v] * w4 + a5[v] * w5);
            if (ENABLE_SE_ATTEN) {
              var = var * two_ij[kk + v] + var;
            }
            var_v[v] = var;
          }
          for (int mm = 0; mm < NDESCRPT; ++mm) {
            FPTYPE* __restrict__ om = out_i + mm * last_layer_size + kk;
            const FPTYPE lm = ll[mm];
#pragma omp simd
            for (int v = 0; v < V; ++v) {
              om[v] += var_v[v] * lm;
            }
          }
        }
        for (; kk < last_layer_size; ++kk) {
          const int base = 6 * kk;
          FPTYPE var = ((t_row[base + 0] + t_row[base + 1] * w1) +
                        (t_row[base + 2] * w2 + t_row[base + 3] * w3)) +
                       (t_row[base + 4] * w4 + t_row[base + 5] * w5);
          if (ENABLE_SE_ATTEN) {
            var = var * two_ij[kk] + var;
          }
          for (int mm = 0; mm < NDESCRPT; ++mm) {
            out_i[mm * last_layer_size + kk] += var * ll[mm];
          }
        }
      }
      if (unloop) {
        break;
      }
    }
  }
}

template <typename FPTYPE, int NDESCRPT>
void tabulate_fusion_se_a_cpu_impl(FPTYPE* out,
                                   const FPTYPE* table,
                                   const FPTYPE* table_info,
                                   const FPTYPE* em_x,
                                   const FPTYPE* em,
                                   const FPTYPE* two_embed,
                                   const int nloc,
                                   const int nnei,
                                   const int last_layer_size,
                                   const bool is_sorted) {
  if (two_embed != nullptr) {
    tabulate_fusion_se_a_cpu_kernel<FPTYPE, NDESCRPT, true>(
        out, table, table_info, em_x, em, two_embed, nloc, nnei,
        last_layer_size, is_sorted);
  } else {
    tabulate_fusion_se_a_cpu_kernel<FPTYPE, NDESCRPT, false>(
        out, table, table_info, em_x, em, two_embed, nloc, nnei,
        last_layer_size, is_sorted);
  }
}

template <typename FPTYPE, int NDESCRPT, bool ENABLE_SE_ATTEN>
void tabulate_fusion_se_a_grad_cpu_kernel(FPTYPE* __restrict__ dy_dem_x,
                                          FPTYPE* __restrict__ dy_dem,
                                          FPTYPE* __restrict__ dy_dtwo,
                                          const FPTYPE* __restrict__ table,
                                          const FPTYPE* __restrict__ table_info,
                                          const FPTYPE* __restrict__ em_x,
                                          const FPTYPE* __restrict__ em,
                                          const FPTYPE* __restrict__ two_embed,
                                          const FPTYPE* __restrict__ dy,
                                          const int nloc,
                                          const int nnei,
                                          const int last_layer_size,
                                          const bool is_sorted) {
  // Every gradient output has a zero-sized neighbor axis in this case.  Avoid
  // both zero-length memory operations on potentially null tensor pointers and
  // the last-neighbor lookup in the atom loop.
  if (nnei <= 0) {
    return;
  }
  const FPTYPE lower = table_info[0];
  const FPTYPE upper = table_info[1];
  const FPTYPE _max = table_info[2];
  const FPTYPE stride0 = table_info[3];
  const FPTYPE stride1 = table_info[4];
  const size_t stride_tbl = static_cast<size_t>(last_layer_size) * 6;
  const size_t dy_atom_stride = static_cast<size_t>(NDESCRPT) * last_layer_size;
  constexpr int V = (sizeof(FPTYPE) == 4) ? 8 : 4;

#pragma omp parallel for
  for (int ii = 0; ii < nloc; ii++) {
    FPTYPE* __restrict__ d_em_x_i = dy_dem_x + static_cast<size_t>(ii) * nnei;
    FPTYPE* __restrict__ d_em_i =
        dy_dem + static_cast<size_t>(ii) * nnei * NDESCRPT;
    memset(d_em_x_i, 0, sizeof(FPTYPE) * nnei);
    memset(d_em_i, 0, sizeof(FPTYPE) * nnei * NDESCRPT);
    if (ENABLE_SE_ATTEN) {
      memset(dy_dtwo + static_cast<size_t>(ii) * nnei * last_layer_size, 0,
             sizeof(FPTYPE) * nnei * last_layer_size);
    }

    const FPTYPE* __restrict__ em_x_i = em_x + static_cast<size_t>(ii) * nnei;
    const FPTYPE* __restrict__ em_i =
        em + static_cast<size_t>(ii) * nnei * NDESCRPT;
    const FPTYPE* __restrict__ dy_i =
        dy + static_cast<size_t>(ii) * dy_atom_stride;
    const FPTYPE ago = em_x_i[nnei - 1];
    bool unloop = false;
    alignas(64) FPTYPE a0[V], a1[V], a2[V], a3[V], a4[V], a5[V];

    for (int jj = 0; jj < nnei; jj++) {
      const FPTYPE* __restrict__ em_ij =
          em_i + static_cast<size_t>(jj) * NDESCRPT;
      FPTYPE xx = em_x_i[jj];
      if (is_sorted && ago == xx && em_ij[1] == (FPTYPE)0. &&
          em_ij[2] == (FPTYPE)0. && em_ij[3] == (FPTYPE)0.) {
        unloop = true;
      }
      const FPTYPE rep =
          unloop ? static_cast<FPTYPE>(nnei - jj) : static_cast<FPTYPE>(1.);
      int table_idx = 0;
      FPTYPE extrapolate_delta = (FPTYPE)0.;
      locate_xx(lower, upper, _max, stride0, stride1, xx, table_idx,
                extrapolate_delta);
      const FPTYPE* __restrict__ t_row =
          table + static_cast<size_t>(table_idx) * stride_tbl;
      const FPTYPE* __restrict__ two_ij =
          ENABLE_SE_ATTEN ? (two_embed + (static_cast<size_t>(ii) * nnei + jj) *
                                             last_layer_size)
                          : nullptr;
      FPTYPE* __restrict__ dtwo_ij =
          ENABLE_SE_ATTEN ? (dy_dtwo + (static_cast<size_t>(ii) * nnei + jj) *
                                           last_layer_size)
                          : nullptr;

      FPTYPE grad = (FPTYPE)0.0;
      FPTYPE* __restrict__ d_em_ij =
          d_em_i + static_cast<size_t>(jj) * NDESCRPT;

      if (extrapolate_delta != (FPTYPE)0.) {
        // Rare C1 linear extrapolation tail: evaluate directly with exact
        // Horner.
        for (int kk = 0; kk < last_layer_size; ++kk) {
          const int base = 6 * kk;
          const FPTYPE a0_s = t_row[base + 0];
          const FPTYPE a1_s = t_row[base + 1];
          const FPTYPE a2_s = t_row[base + 2];
          const FPTYPE a3_s = t_row[base + 3];
          const FPTYPE a4_s = t_row[base + 4];
          const FPTYPE a5_s = t_row[base + 5];
          const FPTYPE res_grad =
              polynomial5_grad(a1_s, a2_s, a3_s, a4_s, a5_s, xx);
          FPTYPE var = polynomial5(a0_s, a1_s, a2_s, a3_s, a4_s, a5_s, xx) +
                       res_grad * extrapolate_delta;
          const FPTYPE oldvar = var;
          FPTYPE t = (FPTYPE)0.;
          if (ENABLE_SE_ATTEN) {
            t = two_ij[kk];
            var = var * t + var;
          }
          FPTYPE dot_em_dy = (FPTYPE)0.;
          for (int mm = 0; mm < NDESCRPT; ++mm) {
            const FPTYPE dy_val = dy_i[mm * last_layer_size + kk];
            d_em_ij[mm] += dy_val * var;
            dot_em_dy += em_ij[mm] * dy_val;
          }
          grad += res_grad *
                  (ENABLE_SE_ATTEN ? dot_em_dy * t + dot_em_dy : dot_em_dy);
          if (ENABLE_SE_ATTEN) {
            dtwo_ij[kk] = rep * oldvar * dot_em_dy;
          }
        }
        for (int mm = 0; mm < NDESCRPT; ++mm) {
          d_em_ij[mm] *= rep;
        }
        d_em_x_i[jj] = grad * rep;
        if (unloop) {
          break;
        }
        continue;
      }

      const FPTYPE x2 = xx * xx;
      const FPTYPE x3 = x2 * xx;
      const FPTYPE x4 = x2 * x2;
      const FPTYPE x5 = x4 * xx;
      const FPTYPE dx2 = (FPTYPE)2. * xx;
      const FPTYPE dx3 = (FPTYPE)3. * x2;
      const FPTYPE dx4 = (FPTYPE)4. * x3;
      const FPTYPE dx5 = (FPTYPE)5. * x4;
      const FPTYPE w1 = xx;
      const FPTYPE w2 = x2;
      const FPTYPE w3 = x3;
      const FPTYPE w4 = x4;
      const FPTYPE w5 = x5;

      if (NDESCRPT == 4) {
        const FPTYPE l0 = em_ij[0];
        const FPTYPE l1 = em_ij[1];
        const FPTYPE l2 = em_ij[2];
        const FPTYPE l3 = em_ij[3];
        const FPTYPE* __restrict__ dy0 = dy_i;
        const FPTYPE* __restrict__ dy1 = dy_i + last_layer_size;
        const FPTYPE* __restrict__ dy2 = dy_i + 2 * last_layer_size;
        const FPTYPE* __restrict__ dy3 = dy_i + 3 * last_layer_size;
        FPTYPE dm0 = (FPTYPE)0.;
        FPTYPE dm1 = (FPTYPE)0.;
        FPTYPE dm2 = (FPTYPE)0.;
        FPTYPE dm3 = (FPTYPE)0.;
        int kk = 0;
        for (; kk + V <= last_layer_size; kk += V) {
          const FPTYPE* __restrict__ tp = t_row + 6 * kk;
          for (int v = 0; v < V; ++v) {
            a0[v] = tp[6 * v + 0];
            a1[v] = tp[6 * v + 1];
            a2[v] = tp[6 * v + 2];
            a3[v] = tp[6 * v + 3];
            a4[v] = tp[6 * v + 4];
            a5[v] = tp[6 * v + 5];
          }
#pragma omp simd reduction(+ : grad, dm0, dm1, dm2, dm3)
          for (int v = 0; v < V; ++v) {
            FPTYPE g = ((a1[v] + a2[v] * dx2) + (a3[v] * dx3 + a4[v] * dx4)) +
                       a5[v] * dx5;
            FPTYPE res = ((a0[v] + a1[v] * w1) + (a2[v] * w2 + a3[v] * w3)) +
                         (a4[v] * w4 + a5[v] * w5);
            const FPTYPE resold = res;
            if (ENABLE_SE_ATTEN) {
              const FPTYPE t = two_ij[kk + v];
              res = res * t + res;
              g += t * g;
            }
            const FPTYPE r0 = dy0[kk + v];
            const FPTYPE r1 = dy1[kk + v];
            const FPTYPE r2 = dy2[kk + v];
            const FPTYPE r3 = dy3[kk + v];
            const FPTYPE dotllrr = l0 * r0 + l1 * r1 + l2 * r2 + l3 * r3;
            grad += g * dotllrr;
            dm0 += res * r0;
            dm1 += res * r1;
            dm2 += res * r2;
            dm3 += res * r3;
            if (ENABLE_SE_ATTEN) {
              dtwo_ij[kk + v] = rep * resold * dotllrr;
            }
          }
        }
        for (; kk < last_layer_size; ++kk) {
          const int base = 6 * kk;
          const FPTYPE c0 = t_row[base + 0], c1 = t_row[base + 1],
                       c2 = t_row[base + 2], c3 = t_row[base + 3],
                       c4 = t_row[base + 4], c5 = t_row[base + 5];
          FPTYPE g = ((c1 + c2 * dx2) + (c3 * dx3 + c4 * dx4)) + c5 * dx5;
          FPTYPE res =
              ((c0 + c1 * w1) + (c2 * w2 + c3 * w3)) + (c4 * w4 + c5 * w5);
          const FPTYPE resold = res;
          if (ENABLE_SE_ATTEN) {
            const FPTYPE t = two_ij[kk];
            res = res * t + res;
            g += t * g;
          }
          const FPTYPE r0 = dy0[kk], r1 = dy1[kk], r2 = dy2[kk], r3 = dy3[kk];
          const FPTYPE dotllrr = l0 * r0 + l1 * r1 + l2 * r2 + l3 * r3;
          grad += g * dotllrr;
          dm0 += res * r0;
          dm1 += res * r1;
          dm2 += res * r2;
          dm3 += res * r3;
          if (ENABLE_SE_ATTEN) {
            dtwo_ij[kk] = rep * resold * dotllrr;
          }
        }
        d_em_x_i[jj] = grad * rep;
        d_em_ij[0] = dm0 * rep;
        d_em_ij[1] = dm1 * rep;
        d_em_ij[2] = dm2 * rep;
        d_em_ij[3] = dm3 * rep;
      } else {
        FPTYPE dm[NDESCRPT] = {0};
        for (int kk = 0; kk < last_layer_size; ++kk) {
          const int base = 6 * kk;
          const FPTYPE c0 = t_row[base + 0], c1 = t_row[base + 1],
                       c2 = t_row[base + 2], c3 = t_row[base + 3],
                       c4 = t_row[base + 4], c5 = t_row[base + 5];
          FPTYPE g = ((c1 + c2 * dx2) + (c3 * dx3 + c4 * dx4)) + c5 * dx5;
          FPTYPE res =
              ((c0 + c1 * w1) + (c2 * w2 + c3 * w3)) + (c4 * w4 + c5 * w5);
          const FPTYPE resold = res;
          if (ENABLE_SE_ATTEN) {
            const FPTYPE t = two_ij[kk];
            res = res * t + res;
            g += t * g;
          }
          FPTYPE dotllrr = (FPTYPE)0.;
          for (int mm = 0; mm < NDESCRPT; ++mm) {
            const FPTYPE rm = dy_i[mm * last_layer_size + kk];
            dotllrr += em_ij[mm] * rm;
            dm[mm] += res * rm;
          }
          grad += g * dotllrr;
          if (ENABLE_SE_ATTEN) {
            dtwo_ij[kk] = rep * resold * dotllrr;
          }
        }
        d_em_x_i[jj] = grad * rep;
        for (int mm = 0; mm < NDESCRPT; ++mm) {
          d_em_ij[mm] = dm[mm] * rep;
        }
      }
      if (unloop) {
        break;
      }
    }
  }
}

template <typename FPTYPE, int NDESCRPT>
void tabulate_fusion_se_a_grad_cpu_impl(FPTYPE* dy_dem_x,
                                        FPTYPE* dy_dem,
                                        FPTYPE* dy_dtwo,
                                        const FPTYPE* table,
                                        const FPTYPE* table_info,
                                        const FPTYPE* em_x,
                                        const FPTYPE* em,
                                        const FPTYPE* two_embed,
                                        const FPTYPE* dy,
                                        const int nloc,
                                        const int nnei,
                                        const int last_layer_size,
                                        const bool is_sorted) {
  if (two_embed != nullptr) {
    tabulate_fusion_se_a_grad_cpu_kernel<FPTYPE, NDESCRPT, true>(
        dy_dem_x, dy_dem, dy_dtwo, table, table_info, em_x, em, two_embed, dy,
        nloc, nnei, last_layer_size, is_sorted);
  } else {
    tabulate_fusion_se_a_grad_cpu_kernel<FPTYPE, NDESCRPT, false>(
        dy_dem_x, dy_dem, dy_dtwo, table, table_info, em_x, em, two_embed, dy,
        nloc, nnei, last_layer_size, is_sorted);
  }
}

template <typename FPTYPE, int NDESCRPT>
void tabulate_fusion_se_a_grad_grad_cpu_impl(FPTYPE* dz_dy,
                                             const FPTYPE* table,
                                             const FPTYPE* table_info,
                                             const FPTYPE* em_x,
                                             const FPTYPE* em,
                                             const FPTYPE* two_embed,
                                             const FPTYPE* dz_dy_dem_x,
                                             const FPTYPE* dz_dy_dem,
                                             const FPTYPE* dz_dy_dtwo,
                                             const int nloc,
                                             const int nnei,
                                             const int last_layer_size,
                                             const bool is_sorted) {
  bool enable_se_atten = two_embed != nullptr;
  memset(dz_dy, 0, sizeof(FPTYPE) * nloc * NDESCRPT * last_layer_size);
  // The second-order output retains the descriptor shape, so initialize the
  // empty reduction to zero before returning.
  if (nnei <= 0) {
    return;
  }
  const FPTYPE lower = table_info[0];
  const FPTYPE upper = table_info[1];
  const FPTYPE _max = table_info[2];
  const FPTYPE stride0 = table_info[3];
  const FPTYPE stride1 = table_info[4];
// for every atom, execute a small manual gemm ~
// FPTYPE * res = new FPTYPE[NDESCRPT * last_layer_size];
#pragma omp parallel for
  for (int ii = 0; ii < nloc; ii++) {
    FPTYPE ll[NDESCRPT] = {0};
    FPTYPE hh[NDESCRPT] = {0};
    FPTYPE ago = em_x[ii * nnei + nnei - 1];
    bool unloop = false;
    for (int jj = 0; jj < nnei; jj++) {
      const int em_base = ii * nnei * NDESCRPT + jj * NDESCRPT;
      for (int mm = 0; mm < NDESCRPT; ++mm) {
        ll[mm] = em[em_base + mm];
        hh[mm] = dz_dy_dem[em_base + mm];
      }
      FPTYPE xx = em_x[ii * nnei + jj];
      FPTYPE dz_xx = dz_dy_dem_x[ii * nnei + jj];
      if (ago == xx && ll[1] == 0. && ll[2] == 0. && ll[3] == 0. && is_sorted) {
        unloop = true;
      }
      int table_idx = 0;
      FPTYPE extrapolate_delta = (FPTYPE)0.;
      locate_xx(lower, upper, _max, stride0, stride1, xx, table_idx,
                extrapolate_delta);
      for (int kk = 0; kk < last_layer_size; kk++) {
        FPTYPE a0 = table[table_idx * last_layer_size * 6 + 6 * kk + 0];
        FPTYPE a1 = table[table_idx * last_layer_size * 6 + 6 * kk + 1];
        FPTYPE a2 = table[table_idx * last_layer_size * 6 + 6 * kk + 2];
        FPTYPE a3 = table[table_idx * last_layer_size * 6 + 6 * kk + 3];
        FPTYPE a4 = table[table_idx * last_layer_size * 6 + 6 * kk + 4];
        FPTYPE a5 = table[table_idx * last_layer_size * 6 + 6 * kk + 5];
        FPTYPE var_grad = polynomial5_grad(a1, a2, a3, a4, a5, xx);
        FPTYPE var = polynomial5(a0, a1, a2, a3, a4, a5, xx) +
                     var_grad * extrapolate_delta;
        FPTYPE two_grad = 0.;
        if (enable_se_atten) {
          FPTYPE t = two_embed[ii * nnei * last_layer_size +
                               jj * last_layer_size + kk];
          // For sorted padding, only the first sentinel has a nonzero
          // two-embedding gradient. The repeat factor below applies its full
          // tail multiplicity to this cotangent.
          two_grad = dz_dy_dtwo[ii * nnei * last_layer_size +
                                jj * last_layer_size + kk] *
                     var;
          var += var * t;
          var_grad += var_grad * t;
        }

        /*
         * `dz_dy` represents the derivative of the variable `out` in the
         * function `deepmd::tabulate_fusion_se_a_cpu`.
         *
         * The expression `var * hh[0] + dz_xx * var_grad * ll[0]` utilizes the
         * product rule of derivatives: `(f * g)' = f' * g + f * g'`.
         *
         * This expression can be alternatively expressed as:
         * `hh[0] * var + ll[0] * (dz_xx * var_grad)`.
         * Note that `hh[0]` is one element of `em`, and `ll[0]` is one element
         * of `dz_dy_dem` which is `em'`.
         *
         * Therefore, we can rewrite this expression as: `em' * var + em *
         * var'`, where `em'` is the derivative of `em` and `var'` is the
         * derivative of `var`. Additionally, `var'` can be further represented
         * as: `var_grad * dz_xx`.
         *
         * If `enable_se_atten` is true, `var` will be `var * t + var`, and
         * `var'` will be `(var_grad * t + var_grad) * dz_xx`.
         */
        const FPTYPE scale = unloop ? (FPTYPE)(nnei - jj) : (FPTYPE)1.;
        for (int mm = 0; mm < NDESCRPT; ++mm) {
          dz_dy[ii * last_layer_size * NDESCRPT + mm * last_layer_size + kk] +=
              scale * (var * hh[mm] + (dz_xx * var_grad + two_grad) * ll[mm]);
        }
      }
      if (unloop) {
        break;
      }
    }
  }
}

}  // namespace

template <typename FPTYPE>
void deepmd::tabulate_fusion_se_a_cpu(FPTYPE* out,
                                      const FPTYPE* table,
                                      const FPTYPE* table_info,
                                      const FPTYPE* em_x,
                                      const FPTYPE* em,
                                      const FPTYPE* two_embed,
                                      const int nloc,
                                      const int nnei,
                                      const int last_layer_size,
                                      const bool is_sorted,
                                      const int ndescrpt) {
  deepmd::detail::check_se_a_basis_dimension(ndescrpt);
  switch (ndescrpt) {
    case 4:
      tabulate_fusion_se_a_cpu_impl<FPTYPE, 4>(out, table, table_info, em_x, em,
                                               two_embed, nloc, nnei,
                                               last_layer_size, is_sorted);
      return;
    case 9:
      tabulate_fusion_se_a_cpu_impl<FPTYPE, 9>(out, table, table_info, em_x, em,
                                               two_embed, nloc, nnei,
                                               last_layer_size, is_sorted);
      return;
    case 16:
      tabulate_fusion_se_a_cpu_impl<FPTYPE, 16>(out, table, table_info, em_x,
                                                em, two_embed, nloc, nnei,
                                                last_layer_size, is_sorted);
      return;
    case 25:
      tabulate_fusion_se_a_cpu_impl<FPTYPE, 25>(out, table, table_info, em_x,
                                                em, two_embed, nloc, nnei,
                                                last_layer_size, is_sorted);
      return;
  }
}

template <typename FPTYPE>
void deepmd::tabulate_fusion_se_a_grad_cpu(FPTYPE* dy_dem_x,
                                           FPTYPE* dy_dem,
                                           FPTYPE* dy_dtwo,
                                           const FPTYPE* table,
                                           const FPTYPE* table_info,
                                           const FPTYPE* em_x,
                                           const FPTYPE* em,
                                           const FPTYPE* two_embed,
                                           const FPTYPE* dy,
                                           const int nloc,
                                           const int nnei,
                                           const int last_layer_size,
                                           const bool is_sorted,
                                           const int ndescrpt) {
  deepmd::detail::check_se_a_basis_dimension(ndescrpt);
  switch (ndescrpt) {
    case 4:
      tabulate_fusion_se_a_grad_cpu_impl<FPTYPE, 4>(
          dy_dem_x, dy_dem, dy_dtwo, table, table_info, em_x, em, two_embed, dy,
          nloc, nnei, last_layer_size, is_sorted);
      return;
    case 9:
      tabulate_fusion_se_a_grad_cpu_impl<FPTYPE, 9>(
          dy_dem_x, dy_dem, dy_dtwo, table, table_info, em_x, em, two_embed, dy,
          nloc, nnei, last_layer_size, is_sorted);
      return;
    case 16:
      tabulate_fusion_se_a_grad_cpu_impl<FPTYPE, 16>(
          dy_dem_x, dy_dem, dy_dtwo, table, table_info, em_x, em, two_embed, dy,
          nloc, nnei, last_layer_size, is_sorted);
      return;
    case 25:
      tabulate_fusion_se_a_grad_cpu_impl<FPTYPE, 25>(
          dy_dem_x, dy_dem, dy_dtwo, table, table_info, em_x, em, two_embed, dy,
          nloc, nnei, last_layer_size, is_sorted);
      return;
  }
}

template <typename FPTYPE>
void deepmd::tabulate_fusion_se_a_grad_grad_cpu(FPTYPE* dz_dy,
                                                const FPTYPE* table,
                                                const FPTYPE* table_info,
                                                const FPTYPE* em_x,
                                                const FPTYPE* em,
                                                const FPTYPE* two_embed,
                                                const FPTYPE* dz_dy_dem_x,
                                                const FPTYPE* dz_dy_dem,
                                                const FPTYPE* dz_dy_dtwo,
                                                const int nloc,
                                                const int nnei,
                                                const int last_layer_size,
                                                const bool is_sorted,
                                                const int ndescrpt) {
  deepmd::detail::check_se_a_basis_dimension(ndescrpt);
  switch (ndescrpt) {
    case 4:
      tabulate_fusion_se_a_grad_grad_cpu_impl<FPTYPE, 4>(
          dz_dy, table, table_info, em_x, em, two_embed, dz_dy_dem_x, dz_dy_dem,
          dz_dy_dtwo, nloc, nnei, last_layer_size, is_sorted);
      return;
    case 9:
      tabulate_fusion_se_a_grad_grad_cpu_impl<FPTYPE, 9>(
          dz_dy, table, table_info, em_x, em, two_embed, dz_dy_dem_x, dz_dy_dem,
          dz_dy_dtwo, nloc, nnei, last_layer_size, is_sorted);
      return;
    case 16:
      tabulate_fusion_se_a_grad_grad_cpu_impl<FPTYPE, 16>(
          dz_dy, table, table_info, em_x, em, two_embed, dz_dy_dem_x, dz_dy_dem,
          dz_dy_dtwo, nloc, nnei, last_layer_size, is_sorted);
      return;
    case 25:
      tabulate_fusion_se_a_grad_grad_cpu_impl<FPTYPE, 25>(
          dz_dy, table, table_info, em_x, em, two_embed, dz_dy_dem_x, dz_dy_dem,
          dz_dy_dtwo, nloc, nnei, last_layer_size, is_sorted);
      return;
  }
}

template <typename FPTYPE>
void deepmd::tabulate_fusion_se_t_cpu(FPTYPE* out,
                                      const FPTYPE* table,
                                      const FPTYPE* table_info,
                                      const FPTYPE* em_x,
                                      const FPTYPE* em,
                                      const int nloc,
                                      const int nnei_i,
                                      const int nnei_j,
                                      const int last_layer_size) {
  memset(out, 0, sizeof(FPTYPE) * nloc * last_layer_size);
  const FPTYPE lower = table_info[0];
  const FPTYPE upper = table_info[1];
  const FPTYPE _max = table_info[2];
  const FPTYPE stride0 = table_info[3];
  const FPTYPE stride1 = table_info[4];
// for every atom, execute a small manual gemm ~
// FPTYPE * res = new FPTYPE[4 * last_layer_size];
#pragma omp parallel for
  for (int ii = 0; ii < nloc; ii++) {
    for (int jj = 0; jj < nnei_i; jj++) {
      // unloop not work as em_x is not sorted
      for (int kk = 0; kk < nnei_j; kk++) {
        FPTYPE xx = em_x[ii * nnei_i * nnei_j + jj * nnei_j + kk];
        FPTYPE ll = xx;
        int table_idx = 0;
        FPTYPE extrapolate_delta = (FPTYPE)0.;
        locate_xx_se_t(lower, upper, -_max, _max, stride0, stride1, xx,
                       table_idx, extrapolate_delta);
        for (int mm = 0; mm < last_layer_size; mm++) {
          FPTYPE a0 = table[table_idx * last_layer_size * 6 + 6 * mm + 0];
          FPTYPE a1 = table[table_idx * last_layer_size * 6 + 6 * mm + 1];
          FPTYPE a2 = table[table_idx * last_layer_size * 6 + 6 * mm + 2];
          FPTYPE a3 = table[table_idx * last_layer_size * 6 + 6 * mm + 3];
          FPTYPE a4 = table[table_idx * last_layer_size * 6 + 6 * mm + 4];
          FPTYPE a5 = table[table_idx * last_layer_size * 6 + 6 * mm + 5];
          FPTYPE var = extrapolated_polynomial5(a0, a1, a2, a3, a4, a5, xx,
                                                extrapolate_delta);
          out[ii * last_layer_size + mm] += var * ll;
        }
      }
    }
  }
}

template <typename FPTYPE>
void deepmd::tabulate_fusion_se_t_grad_cpu(FPTYPE* dy_dem_x,
                                           FPTYPE* dy_dem,
                                           const FPTYPE* table,
                                           const FPTYPE* table_info,
                                           const FPTYPE* em_x,
                                           const FPTYPE* em,
                                           const FPTYPE* dy,
                                           const int nloc,
                                           const int nnei_i,
                                           const int nnei_j,
                                           const int last_layer_size) {
  memset(dy_dem_x, 0, sizeof(FPTYPE) * nloc * nnei_i * nnei_j);
  memset(dy_dem, 0, sizeof(FPTYPE) * nloc * nnei_i * nnei_j);
  FPTYPE const lower = table_info[0];
  FPTYPE const upper = table_info[1];
  FPTYPE const _max = table_info[2];
  FPTYPE const stride0 = table_info[3];
  FPTYPE const stride1 = table_info[4];
// for every atom, execute a small gemm~
// FPTYPE * res = new FPTYPE[4 * last_layer_size];
#pragma omp parallel for
  for (int ii = 0; ii < nloc; ii++) {
    FPTYPE ll = (FPTYPE)0.;
    FPTYPE rr = (FPTYPE)0.;
    for (int jj = 0; jj < nnei_i; jj++) {
      for (int kk = 0; kk < nnei_j; kk++) {
        // construct the dy/dx
        FPTYPE xx = em_x[ii * nnei_i * nnei_j + jj * nnei_j + kk];
        ll = xx;
        int table_idx = 0;
        FPTYPE extrapolate_delta = (FPTYPE)0.;
        locate_xx_se_t(lower, upper, -_max, _max, stride0, stride1, xx,
                       table_idx, extrapolate_delta);
        FPTYPE grad = (FPTYPE)0.0;
        for (int mm = 0; mm < last_layer_size; mm++) {
          rr = dy[ii * last_layer_size + mm];
          FPTYPE a0 = table[table_idx * last_layer_size * 6 + 6 * mm + 0];
          FPTYPE a1 = table[table_idx * last_layer_size * 6 + 6 * mm + 1];
          FPTYPE a2 = table[table_idx * last_layer_size * 6 + 6 * mm + 2];
          FPTYPE a3 = table[table_idx * last_layer_size * 6 + 6 * mm + 3];
          FPTYPE a4 = table[table_idx * last_layer_size * 6 + 6 * mm + 4];
          FPTYPE a5 = table[table_idx * last_layer_size * 6 + 6 * mm + 5];
          FPTYPE res_grad = polynomial5_grad(a1, a2, a3, a4, a5, xx);
          FPTYPE res = polynomial5(a0, a1, a2, a3, a4, a5, xx) +
                       res_grad * extrapolate_delta;

          grad += res_grad * ll * rr;
          dy_dem[ii * nnei_i * nnei_j + jj * nnei_j + kk] += res * rr;
        }
        dy_dem_x[ii * nnei_i * nnei_j + jj * nnei_j + kk] = grad;
      }
    }
  }
}

template <typename FPTYPE>
void deepmd::tabulate_fusion_se_t_grad_grad_cpu(FPTYPE* dz_dy,
                                                const FPTYPE* table,
                                                const FPTYPE* table_info,
                                                const FPTYPE* em_x,
                                                const FPTYPE* em,
                                                const FPTYPE* dz_dy_dem_x,
                                                const FPTYPE* dz_dy_dem,
                                                const int nloc,
                                                const int nnei_i,
                                                const int nnei_j,
                                                const int last_layer_size) {
  memset(dz_dy, 0, sizeof(FPTYPE) * nloc * last_layer_size);
  const FPTYPE lower = table_info[0];
  const FPTYPE upper = table_info[1];
  const FPTYPE _max = table_info[2];
  const FPTYPE stride0 = table_info[3];
  const FPTYPE stride1 = table_info[4];
// for every atom, execute a small manual gemm ~
// FPTYPE * res = new FPTYPE[4 * last_layer_size];
#pragma omp parallel for
  for (int ii = 0; ii < nloc; ii++) {
    for (int jj = 0; jj < nnei_i; jj++) {
      for (int kk = 0; kk < nnei_j; kk++) {
        FPTYPE xx = em_x[ii * nnei_i * nnei_j + jj * nnei_j + kk];
        FPTYPE tmp = xx;
        FPTYPE dz_em = dz_dy_dem[ii * nnei_i * nnei_j + jj * nnei_j + kk];
        FPTYPE dz_xx = dz_dy_dem_x[ii * nnei_i * nnei_j + jj * nnei_j + kk];

        int table_idx = 0;
        FPTYPE extrapolate_delta = (FPTYPE)0.;
        locate_xx_se_t(lower, upper, -_max, _max, stride0, stride1, xx,
                       table_idx, extrapolate_delta);
        for (int mm = 0; mm < last_layer_size; mm++) {
          FPTYPE a0 = table[table_idx * last_layer_size * 6 + 6 * mm + 0];
          FPTYPE a1 = table[table_idx * last_layer_size * 6 + 6 * mm + 1];
          FPTYPE a2 = table[table_idx * last_layer_size * 6 + 6 * mm + 2];
          FPTYPE a3 = table[table_idx * last_layer_size * 6 + 6 * mm + 3];
          FPTYPE a4 = table[table_idx * last_layer_size * 6 + 6 * mm + 4];
          FPTYPE a5 = table[table_idx * last_layer_size * 6 + 6 * mm + 5];
          FPTYPE var_grad = polynomial5_grad(a1, a2, a3, a4, a5, xx);
          FPTYPE var = polynomial5(a0, a1, a2, a3, a4, a5, xx) +
                       var_grad * extrapolate_delta;

          dz_dy[ii * last_layer_size + mm] +=
              var * dz_em + dz_xx * var_grad * tmp;
        }
      }
    }
  }
}

template <typename FPTYPE>
void deepmd::tabulate_fusion_se_t_tebd_cpu(FPTYPE* out,
                                           const FPTYPE* table,
                                           const FPTYPE* table_info,
                                           const FPTYPE* em_x,
                                           const FPTYPE* em,
                                           const int nloc,
                                           const int nnei_i,
                                           const int nnei_j,
                                           const int last_layer_size) {
  memset(out, 0, sizeof(FPTYPE) * nloc * nnei_i * nnei_j * last_layer_size);
  const FPTYPE lower = table_info[0];
  const FPTYPE upper = table_info[1];
  const FPTYPE _max = table_info[2];
  const FPTYPE stride0 = table_info[3];
  const FPTYPE stride1 = table_info[4];

#pragma omp parallel for
  for (int ii = 0; ii < nloc; ii++) {
    for (int jj = 0; jj < nnei_i; jj++) {
      for (int kk = 0; kk < nnei_j; kk++) {
        FPTYPE xx = em_x[ii * nnei_i * nnei_j + jj * nnei_j + kk];
        int table_idx = 0;
        FPTYPE extrapolate_delta = (FPTYPE)0.;
        locate_xx_se_t(lower, upper, -_max, _max, stride0, stride1, xx,
                       table_idx, extrapolate_delta);

        // For SE_TEBD, we preserve the full nt_i x nt_j x ng structure
        // instead of reducing it like SE_T does
        for (int mm = 0; mm < last_layer_size; mm++) {
          FPTYPE a0 = table[table_idx * last_layer_size * 6 + 6 * mm + 0];
          FPTYPE a1 = table[table_idx * last_layer_size * 6 + 6 * mm + 1];
          FPTYPE a2 = table[table_idx * last_layer_size * 6 + 6 * mm + 2];
          FPTYPE a3 = table[table_idx * last_layer_size * 6 + 6 * mm + 3];
          FPTYPE a4 = table[table_idx * last_layer_size * 6 + 6 * mm + 4];
          FPTYPE a5 = table[table_idx * last_layer_size * 6 + 6 * mm + 5];

          FPTYPE res = extrapolated_polynomial5(a0, a1, a2, a3, a4, a5, xx,
                                                extrapolate_delta);

          // Store result preserving the nt_i x nt_j structure
          out[ii * nnei_i * nnei_j * last_layer_size +
              jj * nnei_j * last_layer_size + kk * last_layer_size + mm] = res;
        }
      }
    }
  }
}

template <typename FPTYPE>
void deepmd::tabulate_fusion_se_t_tebd_grad_cpu(FPTYPE* dy_dem_x,
                                                const FPTYPE* table,
                                                const FPTYPE* table_info,
                                                const FPTYPE* em_x,
                                                const FPTYPE* em,
                                                const FPTYPE* dy,
                                                const int nloc,
                                                const int nnei_i,
                                                const int nnei_j,
                                                const int last_layer_size) {
  memset(dy_dem_x, 0, sizeof(FPTYPE) * nloc * nnei_i * nnei_j);
  const FPTYPE lower = table_info[0];
  const FPTYPE upper = table_info[1];
  const FPTYPE _max = table_info[2];
  const FPTYPE stride0 = table_info[3];
  const FPTYPE stride1 = table_info[4];

#pragma omp parallel for
  for (int ii = 0; ii < nloc; ii++) {
    for (int jj = 0; jj < nnei_i; jj++) {
      for (int kk = 0; kk < nnei_j; kk++) {
        FPTYPE xx = em_x[ii * nnei_i * nnei_j + jj * nnei_j + kk];
        int table_idx = 0;
        FPTYPE extrapolate_delta = (FPTYPE)0.;
        locate_xx_se_t(lower, upper, -_max, _max, stride0, stride1, xx,
                       table_idx, extrapolate_delta);

        FPTYPE grad_sum = 0.0;
        for (int mm = 0; mm < last_layer_size; mm++) {
          FPTYPE a1 = table[table_idx * last_layer_size * 6 + 6 * mm + 1];
          FPTYPE a2 = table[table_idx * last_layer_size * 6 + 6 * mm + 2];
          FPTYPE a3 = table[table_idx * last_layer_size * 6 + 6 * mm + 3];
          FPTYPE a4 = table[table_idx * last_layer_size * 6 + 6 * mm + 4];
          FPTYPE a5 = table[table_idx * last_layer_size * 6 + 6 * mm + 5];

          FPTYPE dres_dxx = polynomial5_grad(a1, a2, a3, a4, a5, xx);

          FPTYPE dy_val =
              dy[ii * nnei_i * nnei_j * last_layer_size +
                 jj * nnei_j * last_layer_size + kk * last_layer_size + mm];
          grad_sum += dy_val * dres_dxx;
        }

        dy_dem_x[ii * nnei_i * nnei_j + jj * nnei_j + kk] = grad_sum;
      }
    }
  }
}

template <typename FPTYPE>
void deepmd::tabulate_fusion_se_t_tebd_grad_grad_cpu(
    FPTYPE* dz_dy,
    const FPTYPE* table,
    const FPTYPE* table_info,
    const FPTYPE* em_x,
    const FPTYPE* em,
    const FPTYPE* dz_dy_dem_x,
    const int nloc,
    const int nnei_i,
    const int nnei_j,
    const int last_layer_size) {
  memset(dz_dy, 0, sizeof(FPTYPE) * nloc * nnei_i * nnei_j * last_layer_size);
  const FPTYPE lower = table_info[0];
  const FPTYPE upper = table_info[1];
  const FPTYPE _max = table_info[2];
  const FPTYPE stride0 = table_info[3];
  const FPTYPE stride1 = table_info[4];

#pragma omp parallel for
  for (int ii = 0; ii < nloc; ii++) {
    for (int jj = 0; jj < nnei_i; jj++) {
      for (int kk = 0; kk < nnei_j; kk++) {
        FPTYPE xx = em_x[ii * nnei_i * nnei_j + jj * nnei_j + kk];
        int table_idx = 0;
        FPTYPE extrapolate_delta = (FPTYPE)0.;
        locate_xx_se_t(lower, upper, -_max, _max, stride0, stride1, xx,
                       table_idx, extrapolate_delta);

        FPTYPE dz_dy_dem_x_val =
            dz_dy_dem_x[ii * nnei_i * nnei_j + jj * nnei_j + kk];

        for (int mm = 0; mm < last_layer_size; mm++) {
          FPTYPE a1 = table[table_idx * last_layer_size * 6 + 6 * mm + 1];
          FPTYPE a2 = table[table_idx * last_layer_size * 6 + 6 * mm + 2];
          FPTYPE a3 = table[table_idx * last_layer_size * 6 + 6 * mm + 3];
          FPTYPE a4 = table[table_idx * last_layer_size * 6 + 6 * mm + 4];
          FPTYPE a5 = table[table_idx * last_layer_size * 6 + 6 * mm + 5];

          FPTYPE dres_dxx = polynomial5_grad(a1, a2, a3, a4, a5, xx);

          dz_dy[ii * nnei_i * nnei_j * last_layer_size +
                jj * nnei_j * last_layer_size + kk * last_layer_size + mm] =
              dz_dy_dem_x_val * dres_dxx;
        }
      }
    }
  }
}

template <typename FPTYPE>
void deepmd::tabulate_fusion_se_r_cpu(FPTYPE* out,
                                      const FPTYPE* table,
                                      const FPTYPE* table_info,
                                      const FPTYPE* em,
                                      const int nloc,
                                      const int nnei,
                                      const int last_layer_size) {
  memset(out, 0, sizeof(FPTYPE) * nloc * nnei * last_layer_size);
  const FPTYPE lower = table_info[0];
  const FPTYPE upper = table_info[1];
  const FPTYPE _max = table_info[2];
  const FPTYPE stride0 = table_info[3];
  const FPTYPE stride1 = table_info[4];
// for every atom, execute a small manual gemm ~
// FPTYPE * res = new FPTYPE[4 * last_layer_size];
#pragma omp parallel for
  for (int ii = 0; ii < nloc; ii++) {
    for (int jj = 0; jj < nnei; jj++) {
      FPTYPE xx = em[ii * nnei + jj];
      int table_idx = 0;
      FPTYPE extrapolate_delta = (FPTYPE)0.;
      locate_xx(lower, upper, _max, stride0, stride1, xx, table_idx,
                extrapolate_delta);
      for (int kk = 0; kk < last_layer_size; kk++) {
        FPTYPE a0 = table[table_idx * last_layer_size * 6 + 6 * kk + 0];
        FPTYPE a1 = table[table_idx * last_layer_size * 6 + 6 * kk + 1];
        FPTYPE a2 = table[table_idx * last_layer_size * 6 + 6 * kk + 2];
        FPTYPE a3 = table[table_idx * last_layer_size * 6 + 6 * kk + 3];
        FPTYPE a4 = table[table_idx * last_layer_size * 6 + 6 * kk + 4];
        FPTYPE a5 = table[table_idx * last_layer_size * 6 + 6 * kk + 5];
        out[ii * last_layer_size * nnei + jj * last_layer_size + kk] =
            extrapolated_polynomial5(a0, a1, a2, a3, a4, a5, xx,
                                     extrapolate_delta);
      }
    }
  }
}

template <typename FPTYPE>
void deepmd::tabulate_fusion_se_r_grad_cpu(FPTYPE* dy_dem,
                                           const FPTYPE* table,
                                           const FPTYPE* table_info,
                                           const FPTYPE* em,
                                           const FPTYPE* dy,
                                           const int nloc,
                                           const int nnei,
                                           const int last_layer_size) {
  memset(dy_dem, 0, sizeof(FPTYPE) * nloc * nnei);
  FPTYPE const lower = table_info[0];
  FPTYPE const upper = table_info[1];
  FPTYPE const _max = table_info[2];
  FPTYPE const stride0 = table_info[3];
  FPTYPE const stride1 = table_info[4];
// for every atom, execute a small gemm~
// FPTYPE * res = new FPTYPE[4 * last_layer_size];
#pragma omp parallel for
  for (int ii = 0; ii < nloc; ii++) {
    for (int jj = 0; jj < nnei; jj++) {
      // construct the dy/dx
      FPTYPE xx = em[ii * nnei + jj];
      int table_idx = 0;
      FPTYPE extrapolate_delta = (FPTYPE)0.;
      locate_xx(lower, upper, _max, stride0, stride1, xx, table_idx,
                extrapolate_delta);
      FPTYPE grad = (FPTYPE)0.0;
      for (int kk = 0; kk < last_layer_size; kk++) {
        FPTYPE a0 = table[table_idx * last_layer_size * 6 + 6 * kk + 0];
        FPTYPE a1 = table[table_idx * last_layer_size * 6 + 6 * kk + 1];
        FPTYPE a2 = table[table_idx * last_layer_size * 6 + 6 * kk + 2];
        FPTYPE a3 = table[table_idx * last_layer_size * 6 + 6 * kk + 3];
        FPTYPE a4 = table[table_idx * last_layer_size * 6 + 6 * kk + 4];
        FPTYPE a5 = table[table_idx * last_layer_size * 6 + 6 * kk + 5];
        grad += polynomial5_grad(a1, a2, a3, a4, a5, xx) *
                dy[ii * last_layer_size * nnei + jj * last_layer_size + kk];
      }
      dy_dem[ii * nnei + jj] = grad;
    }
  }
}

template <typename FPTYPE>
void deepmd::tabulate_fusion_se_r_grad_grad_cpu(FPTYPE* dz_dy,
                                                const FPTYPE* table,
                                                const FPTYPE* table_info,
                                                const FPTYPE* em,
                                                const FPTYPE* dz_dy_dem,
                                                const int nloc,
                                                const int nnei,
                                                const int last_layer_size) {
  memset(dz_dy, 0, sizeof(FPTYPE) * nloc * nnei * last_layer_size);
  const FPTYPE lower = table_info[0];
  const FPTYPE upper = table_info[1];
  const FPTYPE _max = table_info[2];
  const FPTYPE stride0 = table_info[3];
  const FPTYPE stride1 = table_info[4];
// for every atom, execute a small manual gemm ~
// FPTYPE * res = new FPTYPE[4 * last_layer_size];
#pragma omp parallel for
  for (int ii = 0; ii < nloc; ii++) {
    for (int jj = 0; jj < nnei; jj++) {
      FPTYPE xx = em[ii * nnei + jj];
      int table_idx = 0;
      FPTYPE extrapolate_delta = (FPTYPE)0.;
      locate_xx(lower, upper, _max, stride0, stride1, xx, table_idx,
                extrapolate_delta);
      for (int kk = 0; kk < last_layer_size; kk++) {
        FPTYPE a0 = table[table_idx * last_layer_size * 6 + 6 * kk + 0];
        FPTYPE a1 = table[table_idx * last_layer_size * 6 + 6 * kk + 1];
        FPTYPE a2 = table[table_idx * last_layer_size * 6 + 6 * kk + 2];
        FPTYPE a3 = table[table_idx * last_layer_size * 6 + 6 * kk + 3];
        FPTYPE a4 = table[table_idx * last_layer_size * 6 + 6 * kk + 4];
        FPTYPE a5 = table[table_idx * last_layer_size * 6 + 6 * kk + 5];
        FPTYPE var_grad = polynomial5_grad(a1, a2, a3, a4, a5, xx);
        dz_dy[ii * last_layer_size * nnei + jj * last_layer_size + kk] =
            dz_dy_dem[ii * nnei + jj] * var_grad;
      }
    }
  }
}

template void deepmd::tabulate_fusion_se_a_cpu<float>(float* out,
                                                      const float* table,
                                                      const float* table_info,
                                                      const float* em_x,
                                                      const float* em,
                                                      const float* two_embed,
                                                      const int nloc,
                                                      const int nnei,
                                                      const int last_layer_size,
                                                      const bool is_sorted,
                                                      const int ndescrpt);
template void deepmd::tabulate_fusion_se_a_cpu<double>(
    double* out,
    const double* table,
    const double* table_info,
    const double* em_x,
    const double* em,
    const double* two_embed,
    const int nloc,
    const int nnei,
    const int last_layer_size,
    const bool is_sorted,
    const int ndescrpt);
template void deepmd::tabulate_fusion_se_a_grad_cpu<float>(
    float* dy_dem_x,
    float* dy_dem,
    float* dy_dtwo,
    const float* table,
    const float* table_info,
    const float* em_x,
    const float* em,
    const float* two_embed,
    const float* dy,
    const int nloc,
    const int nnei,
    const int last_layer_size,
    const bool is_sorted,
    const int ndescrpt);
template void deepmd::tabulate_fusion_se_a_grad_cpu<double>(
    double* dy_dem_x,
    double* dy_dem,
    double* dy_dtwo,
    const double* table,
    const double* table_info,
    const double* em_x,
    const double* em,
    const double* two_embed,
    const double* dy,
    const int nloc,
    const int nnei,
    const int last_layer_size,
    const bool is_sorted,
    const int ndescrpt);
template void deepmd::tabulate_fusion_se_a_grad_grad_cpu<float>(
    float* dz_dy,
    const float* table,
    const float* table_info,
    const float* em_x,
    const float* em,
    const float* two_embed,
    const float* dz_dy_dem_x,
    const float* dz_dy_dem,
    const float* dz_dy_dtwo,
    const int nloc,
    const int nnei,
    const int last_layer_size,
    const bool is_sorted,
    const int ndescrpt);
template void deepmd::tabulate_fusion_se_a_grad_grad_cpu<double>(
    double* dz_dy,
    const double* table,
    const double* table_info,
    const double* em_x,
    const double* em,
    const double* two_embed,
    const double* dz_dy_dem_x,
    const double* dz_dy_dem,
    const double* dz_dy_dtwo,
    const int nloc,
    const int nnei,
    const int last_layer_size,
    const bool is_sorted,
    const int ndescrpt);

template void deepmd::tabulate_fusion_se_t_cpu<float>(
    float* out,
    const float* table,
    const float* table_info,
    const float* em_x,
    const float* em,
    const int nloc,
    const int nnei_i,
    const int nnei_j,
    const int last_layer_size);
template void deepmd::tabulate_fusion_se_t_cpu<double>(
    double* out,
    const double* table,
    const double* table_info,
    const double* em_x,
    const double* em,
    const int nloc,
    const int nnei_i,
    const int nnei_j,
    const int last_layer_size);
template void deepmd::tabulate_fusion_se_t_grad_cpu<float>(
    float* dy_dem_x,
    float* dy_dem,
    const float* table,
    const float* table_info,
    const float* em_x,
    const float* em,
    const float* dy,
    const int nloc,
    const int nnei_i,
    const int nnei_j,
    const int last_layer_size);
template void deepmd::tabulate_fusion_se_t_grad_cpu<double>(
    double* dy_dem_x,
    double* dy_dem,
    const double* table,
    const double* table_info,
    const double* em_x,
    const double* em,
    const double* dy,
    const int nloc,
    const int nnei_i,
    const int nnei_j,
    const int last_layer_size);
template void deepmd::tabulate_fusion_se_t_grad_grad_cpu<float>(
    float* dz_dy,
    const float* table,
    const float* table_info,
    const float* em_x,
    const float* em,
    const float* dz_dy_dem_x,
    const float* dz_dy_dem,
    const int nloc,
    const int nnei_i,
    const int nnei_j,
    const int last_layer_size);
template void deepmd::tabulate_fusion_se_t_grad_grad_cpu<double>(
    double* dz_dy,
    const double* table,
    const double* table_info,
    const double* em_x,
    const double* em,
    const double* dz_dy_dem_x,
    const double* dz_dy_dem,
    const int nloc,
    const int nnei_i,
    const int nnei_j,
    const int last_layer_size);
template void deepmd::tabulate_fusion_se_t_tebd_cpu<float>(
    float* out,
    const float* table,
    const float* table_info,
    const float* em_x,
    const float* em,
    const int nloc,
    const int nnei_i,
    const int nnei_j,
    const int last_layer_size);
template void deepmd::tabulate_fusion_se_t_tebd_cpu<double>(
    double* out,
    const double* table,
    const double* table_info,
    const double* em_x,
    const double* em,
    const int nloc,
    const int nnei_i,
    const int nnei_j,
    const int last_layer_size);
template void deepmd::tabulate_fusion_se_t_tebd_grad_cpu<float>(
    float* dy_dem_x,
    const float* table,
    const float* table_info,
    const float* em_x,
    const float* em,
    const float* dy,
    const int nloc,
    const int nnei_i,
    const int nnei_j,
    const int last_layer_size);
template void deepmd::tabulate_fusion_se_t_tebd_grad_cpu<double>(
    double* dy_dem_x,
    const double* table,
    const double* table_info,
    const double* em_x,
    const double* em,
    const double* dy,
    const int nloc,
    const int nnei_i,
    const int nnei_j,
    const int last_layer_size);
template void deepmd::tabulate_fusion_se_t_tebd_grad_grad_cpu<float>(
    float* dz_dy,
    const float* table,
    const float* table_info,
    const float* em_x,
    const float* em,
    const float* dz_dy_dem_x,
    const int nloc,
    const int nnei_i,
    const int nnei_j,
    const int last_layer_size);
template void deepmd::tabulate_fusion_se_t_tebd_grad_grad_cpu<double>(
    double* dz_dy,
    const double* table,
    const double* table_info,
    const double* em_x,
    const double* em,
    const double* dz_dy_dem_x,
    const int nloc,
    const int nnei_i,
    const int nnei_j,
    const int last_layer_size);
template void deepmd::tabulate_fusion_se_r_cpu<float>(
    float* out,
    const float* table,
    const float* table_info,
    const float* em,
    const int nloc,
    const int nnei,
    const int last_layer_size);
template void deepmd::tabulate_fusion_se_r_cpu<double>(
    double* out,
    const double* table,
    const double* table_info,
    const double* em,
    const int nloc,
    const int nnei,
    const int last_layer_size);
template void deepmd::tabulate_fusion_se_r_grad_cpu<float>(
    float* dy_dem,
    const float* table,
    const float* table_info,
    const float* em,
    const float* dy,
    const int nloc,
    const int nnei,
    const int last_layer_size);
template void deepmd::tabulate_fusion_se_r_grad_cpu<double>(
    double* dy_dem,
    const double* table,
    const double* table_info,
    const double* em,
    const double* dy,
    const int nloc,
    const int nnei,
    const int last_layer_size);
template void deepmd::tabulate_fusion_se_r_grad_grad_cpu<float>(
    float* dz_dy,
    const float* table,
    const float* table_info,
    const float* em,
    const float* dz_dy_dem,
    const int nloc,
    const int nnei,
    const int last_layer_size);
template void deepmd::tabulate_fusion_se_r_grad_grad_cpu<double>(
    double* dz_dy,
    const double* table,
    const double* table_info,
    const double* em,
    const double* dz_dy_dem,
    const int nloc,
    const int nnei,
    const int last_layer_size);
