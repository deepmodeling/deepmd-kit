// SPDX-License-Identifier: LGPL-3.0-or-later
#include "tabulate.h"

#include <string.h>

#include "tabulation/spline.h"

namespace spline = deepmd::spline;

namespace {

template <typename FPTYPE, int size>
inline FPTYPE dot(const FPTYPE (&a)[size], const FPTYPE (&b)[size]) {
  FPTYPE result = (FPTYPE)0.;
  for (int ii = 0; ii < size; ++ii) {
    result += a[ii] * b[ii];
  }
  return result;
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
      const FPTYPE xx = em_x[ii * nnei + jj];
      if (ago == xx && ll[1] == 0. && ll[2] == 0. && ll[3] == 0. && is_sorted) {
        unloop = true;
      }
      const auto point = spline::locate<spline::Grid::Radial>(
          xx, lower, upper, _max, stride0, stride1);
      for (int kk = 0; kk < last_layer_size; kk++) {
        const FPTYPE* coeff = table + 6 * (point.index * last_layer_size + kk);
        FPTYPE var = point.value(coeff);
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
#pragma omp parallel for
  for (int ii = 0; ii < nloc; ii++) {
    FPTYPE ll[NDESCRPT] = {0};
    FPTYPE rr[NDESCRPT] = {0};
    FPTYPE ago = em_x[ii * nnei + nnei - 1];
    bool unloop = false;
    for (int jj = 0; jj < nnei; jj++) {
      const int em_base = ii * nnei * NDESCRPT + jj * NDESCRPT;
      for (int mm = 0; mm < NDESCRPT; ++mm) {
        ll[mm] = em[em_base + mm];
      }
      const FPTYPE xx = em_x[ii * nnei + jj];
      if (ago == xx && ll[1] == 0. && ll[2] == 0. && ll[3] == 0. && is_sorted) {
        unloop = true;
      }
      const auto point = spline::locate<spline::Grid::Radial>(
          xx, lower, upper, _max, stride0, stride1);
      FPTYPE grad = (FPTYPE)0.0;
      for (int kk = 0; kk < last_layer_size; kk++) {
        for (int mm = 0; mm < NDESCRPT; ++mm) {
          rr[mm] =
              dy[ii * last_layer_size * NDESCRPT + mm * last_layer_size + kk];
        }
        const FPTYPE* coeff = table + 6 * (point.index * last_layer_size + kk);
        FPTYPE g = point.slope(coeff);
        FPTYPE res = point.value(coeff);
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
      const FPTYPE xx = em_x[ii * nnei + jj];
      FPTYPE dz_xx = dz_dy_dem_x[ii * nnei + jj];
      if (ago == xx && ll[1] == 0. && ll[2] == 0. && ll[3] == 0. && is_sorted) {
        unloop = true;
      }
      const auto point = spline::locate<spline::Grid::Radial>(
          xx, lower, upper, _max, stride0, stride1);
      for (int kk = 0; kk < last_layer_size; kk++) {
        const FPTYPE* coeff = table + 6 * (point.index * last_layer_size + kk);
        FPTYPE var_grad = point.slope(coeff);
        FPTYPE var = point.value(coeff);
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

        // Each basis contribution is em * (1 + t) * P(x). Its variation
        // combines the basis direction hh, the radial direction dz_xx and
        // the gate direction dz_dy_dtwo. The gate is zero without attention.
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
#pragma omp parallel for
  for (int ii = 0; ii < nloc; ii++) {
    for (int jj = 0; jj < nnei_i; jj++) {
      for (int kk = 0; kk < nnei_j; kk++) {
        const FPTYPE xx = em_x[ii * nnei_i * nnei_j + jj * nnei_j + kk];
        const FPTYPE weight = em[ii * nnei_i * nnei_j + jj * nnei_j + kk];
        const auto point = spline::locate<spline::Grid::Angular>(
            xx, lower, upper, _max, stride0, stride1);
        for (int mm = 0; mm < last_layer_size; mm++) {
          const FPTYPE* coeff =
              table + 6 * (point.index * last_layer_size + mm);
          FPTYPE var = point.value(coeff);
          out[ii * last_layer_size + mm] += var * weight;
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
#pragma omp parallel for
  for (int ii = 0; ii < nloc; ii++) {
    for (int jj = 0; jj < nnei_i; jj++) {
      for (int kk = 0; kk < nnei_j; kk++) {
        const FPTYPE xx = em_x[ii * nnei_i * nnei_j + jj * nnei_j + kk];
        const FPTYPE weight = em[ii * nnei_i * nnei_j + jj * nnei_j + kk];
        const auto point = spline::locate<spline::Grid::Angular>(
            xx, lower, upper, _max, stride0, stride1);
        FPTYPE grad = (FPTYPE)0.0;
        for (int mm = 0; mm < last_layer_size; mm++) {
          const FPTYPE rr = dy[ii * last_layer_size + mm];
          const FPTYPE* coeff =
              table + 6 * (point.index * last_layer_size + mm);
          FPTYPE res_grad = point.slope(coeff);
          FPTYPE res = point.value(coeff);

          grad += res_grad * weight * rr;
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
#pragma omp parallel for
  for (int ii = 0; ii < nloc; ii++) {
    for (int jj = 0; jj < nnei_i; jj++) {
      for (int kk = 0; kk < nnei_j; kk++) {
        const FPTYPE xx = em_x[ii * nnei_i * nnei_j + jj * nnei_j + kk];
        const FPTYPE weight = em[ii * nnei_i * nnei_j + jj * nnei_j + kk];
        FPTYPE dz_em = dz_dy_dem[ii * nnei_i * nnei_j + jj * nnei_j + kk];
        FPTYPE dz_xx = dz_dy_dem_x[ii * nnei_i * nnei_j + jj * nnei_j + kk];

        const auto point = spline::locate<spline::Grid::Angular>(
            xx, lower, upper, _max, stride0, stride1);
        for (int mm = 0; mm < last_layer_size; mm++) {
          const FPTYPE* coeff =
              table + 6 * (point.index * last_layer_size + mm);
          FPTYPE var_grad = point.slope(coeff);
          FPTYPE var = point.value(coeff);

          dz_dy[ii * last_layer_size + mm] +=
              var * dz_em + dz_xx * var_grad * weight;
        }
      }
    }
  }
}

namespace {

// SE-R retains one row per neighbor and SE-T-TEBD one per neighbor pair.
// Both evaluate a single embedding per scalar without reducing over rows.
template <spline::Grid grid, typename T>
void tabulate_points(T* output,
                     const T* table,
                     const T* info,
                     const T* x,
                     std::int64_t rows,
                     int width) {
#pragma omp parallel for
  for (std::int64_t i = 0; i < rows; ++i) {
    const auto point =
        spline::locate<grid>(x[i], info[0], info[1], info[2], info[3], info[4]);
    const T* coeff = table + 6 * point.index * width;
    for (int k = 0; k < width; ++k) {
      output[i * width + k] = point.value(coeff + 6 * k);
    }
  }
}

template <spline::Grid grid, typename T>
void tabulate_points_grad(T* dx,
                          const T* table,
                          const T* info,
                          const T* x,
                          const T* dy,
                          std::int64_t rows,
                          int width) {
#pragma omp parallel for
  for (std::int64_t i = 0; i < rows; ++i) {
    const auto point =
        spline::locate<grid>(x[i], info[0], info[1], info[2], info[3], info[4]);
    const T* coeff = table + 6 * point.index * width;
    T sum = 0;
    for (int k = 0; k < width; ++k) {
      sum += dy[i * width + k] * point.slope(coeff + 6 * k);
    }
    dx[i] = sum;
  }
}

template <spline::Grid grid, typename T>
void tabulate_points_grad_grad(T* dz_dy,
                               const T* table,
                               const T* info,
                               const T* x,
                               const T* dz_dx,
                               std::int64_t rows,
                               int width) {
#pragma omp parallel for
  for (std::int64_t i = 0; i < rows; ++i) {
    const auto point =
        spline::locate<grid>(x[i], info[0], info[1], info[2], info[3], info[4]);
    const T* coeff = table + 6 * point.index * width;
    for (int k = 0; k < width; ++k) {
      dz_dy[i * width + k] = dz_dx[i] * point.slope(coeff + 6 * k);
    }
  }
}

}  // namespace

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
  tabulate_points<spline::Grid::Angular>(out, table, table_info, em_x,
                                         std::int64_t(nloc) * nnei_i * nnei_j,
                                         last_layer_size);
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
  tabulate_points_grad<spline::Grid::Angular>(
      dy_dem_x, table, table_info, em_x, dy,
      std::int64_t(nloc) * nnei_i * nnei_j, last_layer_size);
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
  tabulate_points_grad_grad<spline::Grid::Angular>(
      dz_dy, table, table_info, em_x, dz_dy_dem_x,
      std::int64_t(nloc) * nnei_i * nnei_j, last_layer_size);
}

template <typename FPTYPE>
void deepmd::tabulate_fusion_se_r_cpu(FPTYPE* out,
                                      const FPTYPE* table,
                                      const FPTYPE* table_info,
                                      const FPTYPE* em,
                                      const int nloc,
                                      const int nnei,
                                      const int last_layer_size) {
  tabulate_points<spline::Grid::Radial>(
      out, table, table_info, em, std::int64_t(nloc) * nnei, last_layer_size);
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
  tabulate_points_grad<spline::Grid::Radial>(dy_dem, table, table_info, em, dy,
                                             std::int64_t(nloc) * nnei,
                                             last_layer_size);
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
  tabulate_points_grad_grad<spline::Grid::Radial>(
      dz_dy, table, table_info, em, dz_dy_dem, std::int64_t(nloc) * nnei,
      last_layer_size);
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
