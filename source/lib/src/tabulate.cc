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
  const int first_stride = int((upper - lower) / stride0 + (FPTYPE)0.5);
  if (max <= upper) {
    return first_stride > 0 ? first_stride - 1 : 0;
  }
  const FPTYPE boundary_xx = std::nextafter(max, lower);
  return first_stride + int((boundary_xx - upper) / stride1);
}

template <typename FPTYPE>
inline int locate_high_tail_xx_se_t(const FPTYPE& lower,
                                    const FPTYPE& upper,
                                    const FPTYPE& min,
                                    const FPTYPE& max,
                                    const FPTYPE& stride0,
                                    const FPTYPE& stride1) {
  const int first_stride = int((lower - min) / stride1 + (FPTYPE)0.5) +
                           int((upper - lower) / stride0 + (FPTYPE)0.5);
  if (max <= upper) {
    return first_stride > 0 ? first_stride - 1 : 0;
  }
  const FPTYPE boundary_xx = std::nextafter(max, min);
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
    int first_stride = int((upper - lower) / stride0 + (FPTYPE)0.5);
    table_idx = first_stride + (int)((xx - upper) / stride1);
    xx -= ((table_idx - first_stride) * stride1 + upper);
  } else {
    int first_stride = int((upper - lower) / stride0 + (FPTYPE)0.5);
    table_idx = locate_high_tail_xx(lower, upper, max, stride0, stride1);
    xx = (table_idx < first_stride)
             ? (max - (table_idx * stride0 + lower))
             : (max - ((table_idx - first_stride) * stride1 + upper));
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
    int first_stride = int((lower - min) / stride1 + (FPTYPE)0.5);
    table_idx = first_stride + (int)((xx - lower) / stride0);
    xx -= ((table_idx - first_stride) * stride0 + lower);
  } else if (xx < max) {
    int first_stride = int((lower - min) / stride1 + (FPTYPE)0.5) +
                       int((upper - lower) / stride0 + (FPTYPE)0.5);
    table_idx = first_stride + (int)((xx - upper) / stride1);
    xx -= ((table_idx - first_stride) * stride1 + upper);
  } else {
    int n_low = int((lower - min) / stride1 + (FPTYPE)0.5);
    int first_stride = n_low + int((upper - lower) / stride0 + (FPTYPE)0.5);
    table_idx =
        locate_high_tail_xx_se_t(lower, upper, min, max, stride0, stride1);
    xx = (table_idx < first_stride)
             ? (max - ((table_idx - n_low) * stride0 + lower))
             : (max - ((table_idx - first_stride) * stride1 + upper));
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
  const FPTYPE grad = polynomial5_grad(a1, a2, a3, a4, a5, xx);
  return polynomial5(a0, a1, a2, a3, a4, a5, xx) + grad * extrapolate_delta;
}

namespace {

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
  bool enable_se_atten = two_embed != nullptr;
  memset(out, 0, sizeof(FPTYPE) * nloc * NDESCRPT * last_layer_size);
  // An empty neighbor axis is a valid empty reduction.  Return after
  // initializing the non-empty descriptor output instead of inspecting the
  // nonexistent last neighbor below.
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
    FPTYPE ago = em_x[ii * nnei + nnei - 1];
    bool unloop = false;
    for (int jj = 0; jj < nnei; jj++) {
      const int em_base = ii * nnei * NDESCRPT + jj * NDESCRPT;
      for (int mm = 0; mm < NDESCRPT; ++mm) {
        ll[mm] = em[em_base + mm];
      }
      FPTYPE xx = em_x[ii * nnei + jj];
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
        FPTYPE var = extrapolated_polynomial5(a0, a1, a2, a3, a4, a5, xx,
                                              extrapolate_delta);
        if (enable_se_atten) {
          FPTYPE t = two_embed[ii * nnei * last_layer_size +
                               jj * last_layer_size + kk];
          var = var * t + var;
        }

        const FPTYPE scale = unloop ? (nnei - jj) * var : var;
        for (int mm = 0; mm < NDESCRPT; ++mm) {
          out[ii * last_layer_size * NDESCRPT + mm * last_layer_size + kk] +=
              scale * ll[mm];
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
  // Every gradient output has a zero-sized neighbor axis in this case.  Avoid
  // both zero-length memory operations on potentially null tensor pointers and
  // the last-neighbor lookup in the atom loop.
  if (nnei <= 0) {
    return;
  }
  bool enable_se_atten = two_embed != nullptr;
  memset(dy_dem_x, 0, sizeof(FPTYPE) * nloc * nnei);
  memset(dy_dem, 0, sizeof(FPTYPE) * nloc * nnei * NDESCRPT);
  if (enable_se_atten) {
    memset(dy_dtwo, 0, sizeof(FPTYPE) * nloc * nnei * last_layer_size);
  }
  FPTYPE const lower = table_info[0];
  FPTYPE const upper = table_info[1];
  FPTYPE const _max = table_info[2];
  FPTYPE const stride0 = table_info[3];
  FPTYPE const stride1 = table_info[4];
// for every atom, execute a small gemm~
// FPTYPE * res = new FPTYPE[NDESCRPT * last_layer_size];
#pragma omp parallel for
  for (int ii = 0; ii < nloc; ii++) {
    FPTYPE ll[NDESCRPT] = {0};
    FPTYPE rr[NDESCRPT] = {0};
    FPTYPE ago = em_x[ii * nnei + nnei - 1];
    bool unloop = false;
    for (int jj = 0; jj < nnei; jj++) {
      // construct the dy/dx
      const int em_base = ii * nnei * NDESCRPT + jj * NDESCRPT;
      for (int mm = 0; mm < NDESCRPT; ++mm) {
        ll[mm] = em[em_base + mm];
      }
      FPTYPE xx = em_x[ii * nnei + jj];
      if (ago == xx && ll[1] == 0. && ll[2] == 0. && ll[3] == 0. && is_sorted) {
        unloop = true;
      }
      int table_idx = 0;
      FPTYPE extrapolate_delta = (FPTYPE)0.;
      locate_xx(lower, upper, _max, stride0, stride1, xx, table_idx,
                extrapolate_delta);
      FPTYPE grad = (FPTYPE)0.0;
      for (int kk = 0; kk < last_layer_size; kk++) {
        for (int mm = 0; mm < NDESCRPT; ++mm) {
          rr[mm] =
              dy[ii * last_layer_size * NDESCRPT + mm * last_layer_size + kk];
        }
        FPTYPE a0 = table[table_idx * last_layer_size * 6 + 6 * kk + 0];
        FPTYPE a1 = table[table_idx * last_layer_size * 6 + 6 * kk + 1];
        FPTYPE a2 = table[table_idx * last_layer_size * 6 + 6 * kk + 2];
        FPTYPE a3 = table[table_idx * last_layer_size * 6 + 6 * kk + 3];
        FPTYPE a4 = table[table_idx * last_layer_size * 6 + 6 * kk + 4];
        FPTYPE a5 = table[table_idx * last_layer_size * 6 + 6 * kk + 5];
        FPTYPE g = polynomial5_grad(a1, a2, a3, a4, a5, xx);
        FPTYPE res =
            polynomial5(a0, a1, a2, a3, a4, a5, xx) + g * extrapolate_delta;
        FPTYPE resold = res;
        if (enable_se_atten) {
          FPTYPE t = two_embed[ii * nnei * last_layer_size +
                               jj * last_layer_size + kk];
          res = res * t + res;
          g += t * g;
        }

        FPTYPE dotllrr = dot(ll, rr);
        if (unloop) {
          grad += g * dotllrr * (nnei - jj);
          for (int mm = 0; mm < NDESCRPT; ++mm) {
            dy_dem[em_base + mm] += res * rr[mm] * (nnei - jj);
          }
          if (enable_se_atten) {
            // Forward folds the complete padding tail using only this first
            // sentinel's two-embedding value. Its gradient therefore owns the
            // full repeat count; later padding entries remain independent of
            // the folded output and retain the zero initialized above.
            dy_dtwo[ii * nnei * last_layer_size + jj * last_layer_size + kk] +=
                (nnei - jj) * resold * dotllrr;
          }
        } else {
          grad += g * dotllrr;
          for (int mm = 0; mm < NDESCRPT; ++mm) {
            dy_dem[em_base + mm] += res * rr[mm];
          }
          if (enable_se_atten) {
            dy_dtwo[ii * nnei * last_layer_size + jj * last_layer_size + kk] +=
                resold * dotllrr;
          }
        }
      }
      dy_dem_x[ii * nnei + jj] = grad;
      if (unloop) {
        break;
      }
    }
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
