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
  const auto layout = spline::Layout<spline::Grid::Radial, FPTYPE>::from_info(
      table_info, last_layer_size);
  if (nloc <= 0 || last_layer_size <= 0) {
    return;
  }
  const bool enable_se_atten = two_embed != nullptr;
  memset(out, 0, sizeof(FPTYPE) * nloc * NDESCRPT * last_layer_size);
  // An empty neighbor axis is a valid empty reduction.  Return after
  // initializing the non-empty descriptor output instead of inspecting the
  // nonexistent last neighbor below.
  if (nnei <= 0) {
    return;
  }
#pragma omp parallel for
  for (std::int64_t ii = 0; ii < nloc; ++ii) {
    FPTYPE ll[NDESCRPT] = {0};
    const FPTYPE last = em_x[ii * nnei + nnei - 1];
    for (int jj = 0; jj < nnei; jj++) {
      const std::int64_t neighbor = ii * nnei + jj;
      const auto em_base = neighbor * NDESCRPT;
      for (int mm = 0; mm < NDESCRPT; ++mm) {
        ll[mm] = em[em_base + mm];
      }
      const FPTYPE xx = em_x[neighbor];
      const bool padding = spline::is_padding(is_sorted, xx, last, ll);
      const int repeats = spline::repeat_count(padding, jj, nnei);
      const auto point = layout.locate(xx);
      for (int kk = 0; kk < last_layer_size; kk++) {
        const FPTYPE* coeff = table + 6 * (point.index * last_layer_size + kk);
        FPTYPE var = point.value(coeff);
        if (enable_se_atten) {
          FPTYPE t = two_embed[neighbor * last_layer_size + kk];
          var = var * t + var;
        }

        const FPTYPE scale = repeats * var;
        for (int mm = 0; mm < NDESCRPT; ++mm) {
          out[(ii * NDESCRPT + mm) * last_layer_size + kk] += scale * ll[mm];
        }
      }
      if (padding) {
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
  const auto layout = spline::Layout<spline::Grid::Radial, FPTYPE>::from_info(
      table_info, last_layer_size);
  // Every gradient output has a zero-sized neighbor axis in this case.  Avoid
  // both zero-length memory operations on potentially null tensor pointers and
  // the last-neighbor lookup in the atom loop.
  if (nloc <= 0 || nnei <= 0) {
    return;
  }
  const bool enable_se_atten = two_embed != nullptr;
  memset(dy_dem_x, 0, sizeof(FPTYPE) * nloc * nnei);
  memset(dy_dem, 0, sizeof(FPTYPE) * nloc * nnei * NDESCRPT);
  if (last_layer_size <= 0) {
    return;
  }
  if (enable_se_atten) {
    memset(dy_dtwo, 0, sizeof(FPTYPE) * nloc * nnei * last_layer_size);
  }
#pragma omp parallel for
  for (std::int64_t ii = 0; ii < nloc; ++ii) {
    FPTYPE ll[NDESCRPT] = {0};
    FPTYPE rr[NDESCRPT] = {0};
    const FPTYPE last = em_x[ii * nnei + nnei - 1];
    for (int jj = 0; jj < nnei; jj++) {
      const std::int64_t neighbor = ii * nnei + jj;
      const auto em_base = neighbor * NDESCRPT;
      for (int mm = 0; mm < NDESCRPT; ++mm) {
        ll[mm] = em[em_base + mm];
      }
      const FPTYPE xx = em_x[neighbor];
      const bool padding = spline::is_padding(is_sorted, xx, last, ll);
      const int repeats = spline::repeat_count(padding, jj, nnei);
      const auto point = layout.locate(xx);
      FPTYPE grad = (FPTYPE)0.0;
      for (int kk = 0; kk < last_layer_size; kk++) {
        for (int mm = 0; mm < NDESCRPT; ++mm) {
          rr[mm] = dy[(ii * NDESCRPT + mm) * last_layer_size + kk];
        }
        const FPTYPE* coeff = table + 6 * (point.index * last_layer_size + kk);
        FPTYPE g = point.slope(coeff);
        FPTYPE res = point.value(coeff);
        const FPTYPE ungated = res;
        if (enable_se_atten) {
          FPTYPE t = two_embed[neighbor * last_layer_size + kk];
          res = res * t + res;
          g += t * g;
        }

        const FPTYPE dotllrr = dot(ll, rr);
        grad += g * dotllrr * repeats;
        for (int mm = 0; mm < NDESCRPT; ++mm) {
          dy_dem[em_base + mm] += res * rr[mm] * repeats;
        }
        if (enable_se_atten) {
          // The first padding slot owns the full ungated spline derivative
          // with respect to its attention weight.
          dy_dtwo[neighbor * last_layer_size + kk] +=
              repeats * ungated * dotllrr;
        }
      }
      dy_dem_x[neighbor] = grad;
      if (padding) {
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
  const auto layout = spline::Layout<spline::Grid::Radial, FPTYPE>::from_info(
      table_info, last_layer_size);
  if (nloc <= 0 || last_layer_size <= 0) {
    return;
  }
  const bool enable_se_atten = two_embed != nullptr;
  memset(dz_dy, 0, sizeof(FPTYPE) * nloc * NDESCRPT * last_layer_size);
  // The second-order output retains the descriptor shape, so initialize the
  // empty reduction to zero before returning.
  if (nnei <= 0) {
    return;
  }
#pragma omp parallel for
  for (std::int64_t ii = 0; ii < nloc; ++ii) {
    FPTYPE ll[NDESCRPT] = {0};
    FPTYPE hh[NDESCRPT] = {0};
    const FPTYPE last = em_x[ii * nnei + nnei - 1];
    for (int jj = 0; jj < nnei; jj++) {
      const std::int64_t neighbor = ii * nnei + jj;
      const auto em_base = neighbor * NDESCRPT;
      for (int mm = 0; mm < NDESCRPT; ++mm) {
        ll[mm] = em[em_base + mm];
        hh[mm] = dz_dy_dem[em_base + mm];
      }
      const FPTYPE xx = em_x[neighbor];
      FPTYPE dz_xx = dz_dy_dem_x[neighbor];
      const bool padding = spline::is_padding(is_sorted, xx, last, ll);
      const int repeats = spline::repeat_count(padding, jj, nnei);
      const auto point = layout.locate(xx);
      for (int kk = 0; kk < last_layer_size; kk++) {
        const FPTYPE* coeff = table + 6 * (point.index * last_layer_size + kk);
        FPTYPE var_grad = point.slope(coeff);
        FPTYPE var = point.value(coeff);
        FPTYPE two_grad = 0.;
        if (enable_se_atten) {
          FPTYPE t = two_embed[neighbor * last_layer_size + kk];
          // For sorted padding, only the first sentinel has a nonzero
          // two-embedding gradient. The repeat factor below applies its full
          // tail multiplicity to this cotangent.
          two_grad = dz_dy_dtwo[neighbor * last_layer_size + kk] * var;
          var += var * t;
          var_grad += var_grad * t;
        }

        // Each basis contribution is em * (1 + t) * P(x). Its variation
        // combines the basis direction hh, the radial direction dz_xx and
        // the gate direction dz_dy_dtwo. The gate is zero without attention.
        for (int mm = 0; mm < NDESCRPT; ++mm) {
          dz_dy[(ii * NDESCRPT + mm) * last_layer_size + kk] +=
              repeats * (var * hh[mm] + (dz_xx * var_grad + two_grad) * ll[mm]);
        }
      }
      if (padding) {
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
  detail::dispatch_se_a_basis_dimension(ndescrpt, [&](auto basis) {
    tabulate_fusion_se_a_cpu_impl<FPTYPE, decltype(basis)::value>(
        out, table, table_info, em_x, em, two_embed, nloc, nnei,
        last_layer_size, is_sorted);
  });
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
  detail::dispatch_se_a_basis_dimension(ndescrpt, [&](auto basis) {
    tabulate_fusion_se_a_grad_cpu_impl<FPTYPE, decltype(basis)::value>(
        dy_dem_x, dy_dem, dy_dtwo, table, table_info, em_x, em, two_embed, dy,
        nloc, nnei, last_layer_size, is_sorted);
  });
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
  detail::dispatch_se_a_basis_dimension(ndescrpt, [&](auto basis) {
    tabulate_fusion_se_a_grad_grad_cpu_impl<FPTYPE, decltype(basis)::value>(
        dz_dy, table, table_info, em_x, em, two_embed, dz_dy_dem_x, dz_dy_dem,
        dz_dy_dtwo, nloc, nnei, last_layer_size, is_sorted);
  });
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
  const auto layout = spline::Layout<spline::Grid::Angular, FPTYPE>::from_info(
      table_info, last_layer_size);
  if (nloc <= 0 || last_layer_size <= 0) {
    return;
  }
  memset(out, 0, sizeof(FPTYPE) * nloc * last_layer_size);
  if (nnei_i <= 0 || nnei_j <= 0) {
    return;
  }
  const std::int64_t pairs = std::int64_t(nnei_i) * nnei_j;
#pragma omp parallel for
  for (std::int64_t ii = 0; ii < nloc; ++ii) {
    const std::int64_t end = (ii + 1) * pairs;
    for (std::int64_t pair = ii * pairs; pair < end; ++pair) {
      const FPTYPE xx = em_x[pair];
      const FPTYPE weight = em[pair];
      const auto point = layout.locate(xx);
      for (int mm = 0; mm < last_layer_size; mm++) {
        const FPTYPE* coeff = table + 6 * (point.index * last_layer_size + mm);
        FPTYPE var = point.value(coeff);
        out[ii * last_layer_size + mm] += var * weight;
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
  const auto layout = spline::Layout<spline::Grid::Angular, FPTYPE>::from_info(
      table_info, last_layer_size);
  if (nloc <= 0 || nnei_i <= 0 || nnei_j <= 0) {
    return;
  }
  const std::int64_t pairs = std::int64_t(nnei_i) * nnei_j;
  memset(dy_dem_x, 0, sizeof(FPTYPE) * nloc * pairs);
  memset(dy_dem, 0, sizeof(FPTYPE) * nloc * pairs);
  if (last_layer_size <= 0) {
    return;
  }
#pragma omp parallel for
  for (std::int64_t ii = 0; ii < nloc; ++ii) {
    const std::int64_t end = (ii + 1) * pairs;
    for (std::int64_t pair = ii * pairs; pair < end; ++pair) {
      const FPTYPE xx = em_x[pair];
      const FPTYPE weight = em[pair];
      const auto point = layout.locate(xx);
      FPTYPE grad = (FPTYPE)0.0;
      for (int mm = 0; mm < last_layer_size; mm++) {
        const FPTYPE rr = dy[ii * last_layer_size + mm];
        const FPTYPE* coeff = table + 6 * (point.index * last_layer_size + mm);
        FPTYPE res_grad = point.slope(coeff);
        FPTYPE res = point.value(coeff);

        grad += res_grad * weight * rr;
        dy_dem[pair] += res * rr;
      }
      dy_dem_x[pair] = grad;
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
  const auto layout = spline::Layout<spline::Grid::Angular, FPTYPE>::from_info(
      table_info, last_layer_size);
  if (nloc <= 0 || last_layer_size <= 0) {
    return;
  }
  memset(dz_dy, 0, sizeof(FPTYPE) * nloc * last_layer_size);
  if (nnei_i <= 0 || nnei_j <= 0) {
    return;
  }
  const std::int64_t pairs = std::int64_t(nnei_i) * nnei_j;
#pragma omp parallel for
  for (std::int64_t ii = 0; ii < nloc; ++ii) {
    const std::int64_t end = (ii + 1) * pairs;
    for (std::int64_t pair = ii * pairs; pair < end; ++pair) {
      const FPTYPE xx = em_x[pair];
      const FPTYPE weight = em[pair];
      FPTYPE dz_em = dz_dy_dem[pair];
      FPTYPE dz_xx = dz_dy_dem_x[pair];

      const auto point = layout.locate(xx);
      for (int mm = 0; mm < last_layer_size; mm++) {
        const FPTYPE* coeff = table + 6 * (point.index * last_layer_size + mm);
        FPTYPE var_grad = point.slope(coeff);
        FPTYPE var = point.value(coeff);

        dz_dy[ii * last_layer_size + mm] +=
            var * dz_em + dz_xx * var_grad * weight;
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
  const auto layout = spline::Layout<grid, T>::from_info(info, width);
  if (rows <= 0 || width <= 0) {
    return;
  }
#pragma omp parallel for
  for (std::int64_t i = 0; i < rows; ++i) {
    const auto point = layout.locate(x[i]);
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
  const auto layout = spline::Layout<grid, T>::from_info(info, width);
  if (rows <= 0) {
    return;
  }
  if (width <= 0) {
    memset(dx, 0, sizeof(T) * rows);
    return;
  }
#pragma omp parallel for
  for (std::int64_t i = 0; i < rows; ++i) {
    const auto point = layout.locate(x[i]);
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
  const auto layout = spline::Layout<grid, T>::from_info(info, width);
  if (rows <= 0 || width <= 0) {
    return;
  }
#pragma omp parallel for
  for (std::int64_t i = 0; i < rows; ++i) {
    const auto point = layout.locate(x[i]);
    const T* coeff = table + 6 * point.index * width;
    for (int k = 0; k < width; ++k) {
      dz_dy[i * width + k] = dz_dx[i] * point.slope(coeff + 6 * k);
    }
  }
}

inline std::int64_t non_empty_count(int a, int b) {
  return (a > 0 && b > 0) ? std::int64_t(a) * b : 0;
}

inline std::int64_t non_empty_count(int a, int b, int c) {
  return (a > 0 && b > 0 && c > 0) ? std::int64_t(a) * b * c : 0;
}

}  // namespace

template <typename FPTYPE>
void deepmd::tabulate_fusion_se_t_tebd_cpu(FPTYPE* out,
                                           const FPTYPE* table,
                                           const FPTYPE* table_info,
                                           const FPTYPE* em_x,
                                           const FPTYPE*,
                                           const int nloc,
                                           const int nnei_i,
                                           const int nnei_j,
                                           const int last_layer_size) {
  tabulate_points<spline::Grid::Angular>(out, table, table_info, em_x,
                                         non_empty_count(nloc, nnei_i, nnei_j),
                                         last_layer_size);
}

template <typename FPTYPE>
void deepmd::tabulate_fusion_se_t_tebd_grad_cpu(FPTYPE* dy_dem_x,
                                                const FPTYPE* table,
                                                const FPTYPE* table_info,
                                                const FPTYPE* em_x,
                                                const FPTYPE*,
                                                const FPTYPE* dy,
                                                const int nloc,
                                                const int nnei_i,
                                                const int nnei_j,
                                                const int last_layer_size) {
  tabulate_points_grad<spline::Grid::Angular>(
      dy_dem_x, table, table_info, em_x, dy,
      non_empty_count(nloc, nnei_i, nnei_j), last_layer_size);
}

template <typename FPTYPE>
void deepmd::tabulate_fusion_se_t_tebd_grad_grad_cpu(
    FPTYPE* dz_dy,
    const FPTYPE* table,
    const FPTYPE* table_info,
    const FPTYPE* em_x,
    const FPTYPE*,
    const FPTYPE* dz_dy_dem_x,
    const int nloc,
    const int nnei_i,
    const int nnei_j,
    const int last_layer_size) {
  tabulate_points_grad_grad<spline::Grid::Angular>(
      dz_dy, table, table_info, em_x, dz_dy_dem_x,
      non_empty_count(nloc, nnei_i, nnei_j), last_layer_size);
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
      out, table, table_info, em, non_empty_count(nloc, nnei), last_layer_size);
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
                                             non_empty_count(nloc, nnei),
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
      dz_dy, table, table_info, em, dz_dy_dem, non_empty_count(nloc, nnei),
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
