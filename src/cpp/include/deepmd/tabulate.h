// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cstdint>
#include <string>
#include <type_traits>

#include "errors.h"

namespace deepmd {

namespace detail {

// Each basis dimension selects a distinct CPU and GPU kernel instantiation.
template <int... Widths>
struct SeABasis {
  static bool supports(std::int64_t width) noexcept {
    for (int candidate : {Widths...}) {
      if (width == candidate) {
        return true;
      }
    }
    return false;
  }

  [[noreturn]] static void reject(std::int64_t width) {
    std::string message = "Expected an environment basis dimension in {";
    const char* separator = "";
    for (int candidate : {Widths...}) {
      message += separator + std::to_string(candidate);
      separator = ", ";
    }
    throw deepmd_exception(message + "}, got " + std::to_string(width));
  }

  template <class Apply>
  static void dispatch(std::int64_t width, Apply& apply) {
    struct Kernel {
      int width;
      void (*run)(Apply&);
    };
    static const Kernel kernels[] = {
        {Widths,
         [](Apply& f) { f(std::integral_constant<int, Widths>{}); }}...};
    for (const auto& kernel : kernels) {
      if (kernel.width == width) {
        kernel.run(apply);
        return;
      }
    }
    reject(width);
  }
};

using SeABasisDimensions = SeABasis<4, 9, 16, 25>;

template <class Apply>
void dispatch_se_a_basis_dimension(std::int64_t width, Apply&& apply) {
  SeABasisDimensions::dispatch(width, apply);
}

inline void check_se_a_basis_dimension(std::int64_t width) {
  if (!SeABasisDimensions::supports(width)) {
    SeABasisDimensions::reject(width);
  }
}

}  // namespace detail

inline bool is_supported_se_a_basis_dimension(std::int64_t ndescrpt) noexcept {
  return detail::SeABasisDimensions::supports(ndescrpt);
}

// CPU and GPU calls read lower, upper, end, fine_step and coarse_step from
// the first five host entries of table_info. Store six coefficients per output
// column in ascending powers of the displacement from the row's left knot.
// SE-A and SE-R start at lower. SE-T and SE-T-TEBD start at -end, with a
// coarse segment up to lower. All use fine steps from lower to upper, then
// coarse steps to end. Extrapolation follows the nearest endpoint tangent.
//
// Supply all reachable rows. In the table precision, truncate the lower
// coarse and fine spans divided by their respective steps. Add one plus
// trunc((nextafter(end, start) - upper) / coarse_step) for the upper tail.
// For SE-A and SE-R with end <= upper, only the fine segment is used. Its
// final zero-based row is trunc((end - lower) / fine_step), clamped to the
// last fine interval.
//
// For y = f(x), the forward,
// grad and grad_grad passes compute y, a vector-Jacobian product and a
// Jacobian-vector product. The last pass differentiates the gradient with
// respect to the upstream derivative dy only.
//
// With N = nloc, K = nnei, D = ndescrpt, I = nnei_i, J = nnei_j and
// W = last_layer_size, the differentiable inputs and output shapes are
//   SE-A       em_x[N,K], em[N,K,D], optional two_embed[N,K,W] -> [N,D,W]
//   SE-R       em[N,K]                                         -> [N,K,W]
//   SE-T       em_x[N,I,J], em[N,I,J]                          -> [N,W]
//   SE-T-TEBD  em_x[N,I,J]                                     -> [N,I,J,W]
// SE-T-TEBD takes the pair dimensions from nloc, nnei_i and nnei_j.
// The numerical kernels do not read the em pointer for this variant.
//
// With is_sorted, the first SE-A entry whose em_x matches the row's last
// value and whose zero-based em components 1 through 3 are zero represents
// the entire suffix. If two_embed is non-null, its values at that entry apply
// to the whole suffix. Pass false when later entries contribute independently.
template <typename FPTYPE>
void tabulate_fusion_se_a_cpu(FPTYPE* out,
                              const FPTYPE* table,
                              const FPTYPE* table_info,
                              const FPTYPE* em_x,
                              const FPTYPE* em,
                              const FPTYPE* two_embed,
                              const int nloc,
                              const int nnei,
                              const int last_layer_size,
                              const bool is_sorted = true,
                              const int ndescrpt = 4);

template <typename FPTYPE>
void tabulate_fusion_se_a_grad_cpu(FPTYPE* dy_dem_x,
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
                                   const bool is_sorted = true,
                                   const int ndescrpt = 4);

template <typename FPTYPE>
void tabulate_fusion_se_a_grad_grad_cpu(FPTYPE* dz_dy,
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
                                        const bool is_sorted = true,
                                        const int ndescrpt = 4);

template <typename FPTYPE>
void tabulate_fusion_se_t_cpu(FPTYPE* out,
                              const FPTYPE* table,
                              const FPTYPE* table_info,
                              const FPTYPE* em_x,
                              const FPTYPE* em,
                              const int nloc,
                              const int nnei_i,
                              const int nnei_j,
                              const int last_layer_size);

template <typename FPTYPE>
void tabulate_fusion_se_t_grad_cpu(FPTYPE* dy_dem_x,
                                   FPTYPE* dy_dem,
                                   const FPTYPE* table,
                                   const FPTYPE* table_info,
                                   const FPTYPE* em_x,
                                   const FPTYPE* em,
                                   const FPTYPE* dy,
                                   const int nloc,
                                   const int nnei_i,
                                   const int nnei_j,
                                   const int last_layer_size);

template <typename FPTYPE>
void tabulate_fusion_se_t_grad_grad_cpu(FPTYPE* dz_dy,
                                        const FPTYPE* table,
                                        const FPTYPE* table_info,
                                        const FPTYPE* em_x,
                                        const FPTYPE* em,
                                        const FPTYPE* dz_dy_dem_x,
                                        const FPTYPE* dz_dy_dem,
                                        const int nloc,
                                        const int nnei_i,
                                        const int nnei_j,
                                        const int last_layer_size);

template <typename FPTYPE>
void tabulate_fusion_se_r_cpu(FPTYPE* out,
                              const FPTYPE* table,
                              const FPTYPE* table_info,
                              const FPTYPE* em,
                              const int nloc,
                              const int nnei,
                              const int last_layer_size);

template <typename FPTYPE>
void tabulate_fusion_se_r_grad_cpu(FPTYPE* dy_dem,
                                   const FPTYPE* table,
                                   const FPTYPE* table_info,
                                   const FPTYPE* em,
                                   const FPTYPE* dy,
                                   const int nloc,
                                   const int nnei,
                                   const int last_layer_size);

template <typename FPTYPE>
void tabulate_fusion_se_r_grad_grad_cpu(FPTYPE* dz_dy,
                                        const FPTYPE* table,
                                        const FPTYPE* table_info,
                                        const FPTYPE* em,
                                        const FPTYPE* dz_dy_dem,
                                        const int nloc,
                                        const int nnei,
                                        const int last_layer_size);

template <typename FPTYPE>
void tabulate_fusion_se_t_tebd_cpu(FPTYPE* out,
                                   const FPTYPE* table,
                                   const FPTYPE* table_info,
                                   const FPTYPE* em_x,
                                   const FPTYPE* em,
                                   const int nloc,
                                   const int nnei_i,
                                   const int nnei_j,
                                   const int last_layer_size);

template <typename FPTYPE>
void tabulate_fusion_se_t_tebd_grad_cpu(FPTYPE* dy_dem_x,
                                        const FPTYPE* table,
                                        const FPTYPE* table_info,
                                        const FPTYPE* em_x,
                                        const FPTYPE* em,
                                        const FPTYPE* dy,
                                        const int nloc,
                                        const int nnei_i,
                                        const int nnei_j,
                                        const int last_layer_size);

template <typename FPTYPE>
void tabulate_fusion_se_t_tebd_grad_grad_cpu(FPTYPE* dz_dy,
                                             const FPTYPE* table,
                                             const FPTYPE* table_info,
                                             const FPTYPE* em_x,
                                             const FPTYPE* em,
                                             const FPTYPE* dz_dy_dem_x,
                                             const int nloc,
                                             const int nnei_i,
                                             const int nnei_j,
                                             const int last_layer_size);

#if DEEPMD_USE_CUDA || DEEPMD_USE_ROCM
// GPU calls require a positive last_layer_size. SE-T uses one thread per
// column, limiting its width to 1024. SE-A, SE-R and SE-T-TEBD tile columns.
template <typename FPTYPE>
void tabulate_fusion_se_a_gpu(FPTYPE* out,
                              const FPTYPE* table,
                              const FPTYPE* table_info,
                              const FPTYPE* em_x,
                              const FPTYPE* em,
                              const FPTYPE* two_embed,
                              const int nloc,
                              const int nnei,
                              const int last_layer_size,
                              const bool is_sorted = true,
                              const int ndescrpt = 4);

template <typename FPTYPE>
void tabulate_fusion_se_a_grad_gpu(FPTYPE* dy_dem_x,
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
                                   const bool is_sorted = true,
                                   const int ndescrpt = 4);

template <typename FPTYPE>
void tabulate_fusion_se_a_grad_grad_gpu(FPTYPE* dz_dy,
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
                                        const bool is_sorted = true,
                                        const int ndescrpt = 4);

template <typename FPTYPE>
void tabulate_fusion_se_t_gpu(FPTYPE* out,
                              const FPTYPE* table,
                              const FPTYPE* table_info,
                              const FPTYPE* em_x,
                              const FPTYPE* em,
                              const int nloc,
                              const int nnei_i,
                              const int nnei_j,
                              const int last_layer_size);

template <typename FPTYPE>
void tabulate_fusion_se_t_grad_gpu(FPTYPE* dy_dem_x,
                                   FPTYPE* dy_dem,
                                   const FPTYPE* table,
                                   const FPTYPE* table_info,
                                   const FPTYPE* em_x,
                                   const FPTYPE* em,
                                   const FPTYPE* dy,
                                   const int nloc,
                                   const int nnei_i,
                                   const int nnei_j,
                                   const int last_layer_size);

template <typename FPTYPE>
void tabulate_fusion_se_t_grad_grad_gpu(FPTYPE* dz_dy,
                                        const FPTYPE* table,
                                        const FPTYPE* table_info,
                                        const FPTYPE* em_x,
                                        const FPTYPE* em,
                                        const FPTYPE* dz_dy_dem_x,
                                        const FPTYPE* dz_dy_dem,
                                        const int nloc,
                                        const int nnei_i,
                                        const int nnei_j,
                                        const int last_layer_size);

template <typename FPTYPE>
void tabulate_fusion_se_r_gpu(FPTYPE* out,
                              const FPTYPE* table,
                              const FPTYPE* table_info,
                              const FPTYPE* em,
                              const int nloc,
                              const int nnei,
                              const int last_layer_size);

template <typename FPTYPE>
void tabulate_fusion_se_r_grad_gpu(FPTYPE* dy_dem,
                                   const FPTYPE* table,
                                   const FPTYPE* table_info,
                                   const FPTYPE* em,
                                   const FPTYPE* dy,
                                   const int nloc,
                                   const int nnei,
                                   const int last_layer_size);

template <typename FPTYPE>
void tabulate_fusion_se_r_grad_grad_gpu(FPTYPE* dz_dy,
                                        const FPTYPE* table,
                                        const FPTYPE* table_info,
                                        const FPTYPE* em,
                                        const FPTYPE* dz_dy_dem,
                                        const int nloc,
                                        const int nnei,
                                        const int last_layer_size);

template <typename FPTYPE>
void tabulate_fusion_se_t_tebd_gpu(FPTYPE* out,
                                   const FPTYPE* table,
                                   const FPTYPE* table_info,
                                   const FPTYPE* em_x,
                                   const FPTYPE* em,
                                   const int nloc,
                                   const int nnei_i,
                                   const int nnei_j,
                                   const int last_layer_size);

template <typename FPTYPE>
void tabulate_fusion_se_t_tebd_grad_gpu(FPTYPE* dy_dem_x,
                                        const FPTYPE* table,
                                        const FPTYPE* table_info,
                                        const FPTYPE* em_x,
                                        const FPTYPE* em,
                                        const FPTYPE* dy,
                                        const int nloc,
                                        const int nnei_i,
                                        const int nnei_j,
                                        const int last_layer_size);

template <typename FPTYPE>
void tabulate_fusion_se_t_tebd_grad_grad_gpu(FPTYPE* dz_dy,
                                             const FPTYPE* table,
                                             const FPTYPE* table_info,
                                             const FPTYPE* em_x,
                                             const FPTYPE* em,
                                             const FPTYPE* dz_dy_dem_x,
                                             const int nloc,
                                             const int nnei_i,
                                             const int nnei_j,
                                             const int last_layer_size);
#endif  // DEEPMD_USE_CUDA || DEEPMD_USE_ROCM
}  // namespace deepmd
