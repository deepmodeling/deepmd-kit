// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <string>

namespace deepmd {

// Multiply non-negative tensor dimensions without invoking signed overflow.
inline bool tabulate_checked_product(const int64_t lhs,
                                     const int64_t rhs,
                                     int64_t& product) {
  if (lhs < 0 || rhs < 0 ||
      (rhs != 0 && lhs > std::numeric_limits<int64_t>::max() / rhs)) {
    return false;
  }
  product = lhs * rhs;
  return true;
}

// Native tabulation kernels accept 32-bit int dimensions (nloc, nnei,
// last_layer_size) and compute flattened element offsets in signed 32-bit int.
// Validate non-negative int64 tensor sizes before narrowing them so oversized
// CPU/GPU dimensions cannot wrap modulo 2^32.
inline bool tabulate_fits_native_int(const int64_t value) {
  return value >= 0 && value <= std::numeric_limits<int>::max();
}

// Validate that every dimension fits in a non-negative 32-bit int and that the
// flattened element count fits in signed 32-bit int (the offset type used by
// the native CPU/GPU tabulation kernels).
//
// When any dimension is zero, the tensor is empty and no native kernel loop
// body indexes into it, so the flattened extent is 0 even if non-zero sibling
// dimensions would otherwise multiply past INT_MAX.
inline bool tabulate_checked_native_int_extent(
    const std::initializer_list<int64_t> dims, int64_t& extent) {
  for (const int64_t dim : dims) {
    if (!tabulate_fits_native_int(dim)) {
      return false;
    }
  }
  for (const int64_t dim : dims) {
    if (dim == 0) {
      extent = 0;
      return true;
    }
  }
  int64_t product = 1;
  for (const int64_t dim : dims) {
    if (!tabulate_checked_product(product, dim, product) ||
        !tabulate_fits_native_int(product)) {
      return false;
    }
  }
  extent = product;
  return true;
}

// Validate the five table metadata values consumed by the native tabulation
// kernels and compute the minimum row count required so every row index
// reachable by locate_xx / locate_xx_se_t stays in bounds.
//
// Legacy serialized tables whose stored row count satisfies required_rows
// remain accepted with unchanged native locator indexing semantics; legacy
// tables that are short of required_rows (e.g., older extrapolate==1 or
// truncated-sum fractional-stride artifacts that could read past the buffer
// on high-tail inputs) are rejected and must be re-compressed. Compression-time
// region-boundary alignment is enforced by BaseTabulate.build() when creating
// new tables.
//
// Keeping this calculation shared prevents the TensorFlow and PyTorch wrappers
// from accepting different raw-buffer contracts.
template <typename FPTYPE>
bool tabulate_required_table_rows(const FPTYPE* table_info,
                                  const bool symmetric_range,
                                  int64_t& required_rows,
                                  std::string& error) {
  const FPTYPE lower_value = table_info[0];
  const FPTYPE upper_value = table_info[1];
  const FPTYPE max_value = table_info[2];
  const FPTYPE stride0_value = table_info[3];
  const FPTYPE stride1_value = table_info[4];
  const double lower = static_cast<double>(lower_value);
  const double upper = static_cast<double>(upper_value);
  const double max = static_cast<double>(max_value);
  const double stride0 = static_cast<double>(stride0_value);
  const double stride1 = static_cast<double>(stride1_value);
  if (!std::isfinite(lower) || !std::isfinite(upper) || !std::isfinite(max) ||
      !std::isfinite(stride0) || !std::isfinite(stride1)) {
    error = "table_info values must be finite";
    return false;
  }
  if (stride0 <= 0.0 || stride1 <= 0.0) {
    error = "table_info strides must be positive";
    return false;
  }

  const double min = symmetric_range ? -max : lower;
  if (min > lower || lower > upper || upper > max) {
    error = symmetric_range
                ? "table_info must satisfy -max <= lower <= upper <= max"
                : "table_info must satisfy lower <= upper <= max";
    return false;
  }

  const double total_intervals =
      (symmetric_range ? (lower - min) / stride1 : 0.0) +
      (upper - lower) / stride0 + (max - upper) / stride1;
  if (!std::isfinite(total_intervals) || total_intervals <= 0.0) {
    error = "table_info must describe at least one spline interval";
    return false;
  }

  // Native locators truncate each region in FPTYPE precision and clamp the
  // high-tail branch with nextafter. Reproduce those operations exactly and
  // size for the largest reachable table index, rather than flooring the sum
  // of fractional interval counts once.
  const FPTYPE min_value = symmetric_range ? -max_value : lower_value;
  const double native_int_max =
      static_cast<double>(std::numeric_limits<int>::max());
  auto truncate_native_ratio = [&](const FPTYPE numerator,
                                   const FPTYPE denominator,
                                   int64_t& result) -> bool {
    const FPTYPE ratio_value = numerator / denominator;
    const double ratio = static_cast<double>(ratio_value);
    if (!std::isfinite(ratio) || ratio < 0.0 || ratio > native_int_max) {
      error = "table_info describes an invalid spline index";
      return false;
    }
    result = static_cast<int>(ratio_value);
    return true;
  };

  int64_t lower_count = 0;
  int64_t middle_count = 0;
  if ((symmetric_range && !truncate_native_ratio(lower_value - min_value,
                                                 stride1_value, lower_count)) ||
      !truncate_native_ratio(upper_value - lower_value, stride0_value,
                             middle_count)) {
    return false;
  }
  const int64_t first_upper = lower_count + middle_count;
  if (first_upper > std::numeric_limits<int>::max()) {
    error = "table_info describes too many spline intervals";
    return false;
  }

  int64_t max_reachable_index = 0;
  auto include_region_end = [&](const FPTYPE end, const FPTYPE start,
                                const FPTYPE stride,
                                const int64_t base) -> bool {
    if (!(end > start)) {
      return true;
    }
    int64_t offset = 0;
    if (!truncate_native_ratio(std::nextafter(end, start) - start, stride,
                               offset)) {
      return false;
    }
    const int64_t candidate = base + offset;
    if (candidate > std::numeric_limits<int>::max()) {
      error = "table_info describes too many spline intervals";
      return false;
    }
    max_reachable_index = std::max(max_reachable_index, candidate);
    return true;
  };

  if ((symmetric_range &&
       !include_region_end(lower_value, min_value, stride1_value, 0)) ||
      !include_region_end(upper_value, lower_value, stride0_value,
                          lower_count) ||
      !include_region_end(max_value, upper_value, stride1_value, first_upper)) {
    return false;
  }

  // Inputs at or above max use this exact high-tail index. When max == upper,
  // it deliberately selects the row after an aligned middle region.
  int64_t high_tail_offset = 0;
  const FPTYPE high_tail_boundary = std::nextafter(max_value, min_value);
  const FPTYPE high_tail_delta = high_tail_boundary - upper_value;
  const FPTYPE high_tail_ratio = high_tail_delta / stride1_value;
  const double high_tail_ratio_double = static_cast<double>(high_tail_ratio);
  if (!std::isfinite(high_tail_ratio_double) ||
      high_tail_ratio_double <
          static_cast<double>(std::numeric_limits<int>::min()) ||
      high_tail_ratio_double > native_int_max) {
    error = "table_info describes an invalid spline index";
    return false;
  }
  high_tail_offset = static_cast<int>(high_tail_ratio);
  const int64_t high_tail_index = first_upper + high_tail_offset;
  if (high_tail_index < 0 ||
      high_tail_index > std::numeric_limits<int>::max()) {
    error = "table_info describes an invalid spline index";
    return false;
  }
  max_reachable_index = std::max(max_reachable_index, high_tail_index);
  required_rows = max_reachable_index + 1;
  return true;
}

// Convert the validated row count into the flattened coefficient count while
// guarding the 32-bit int table offset arithmetic used by all native CPU/GPU
// tabulation kernels (table[table_idx * last_layer_size * 6 + 6 * kk + c]).
inline bool tabulate_required_table_elements(const int64_t required_rows,
                                             const int64_t last_layer_size,
                                             int64_t& required_elements,
                                             std::string& error) {
  constexpr int64_t coefficients_per_feature = 6;
  if (required_rows <= 0 || last_layer_size <= 0) {
    error = "table dimensions must be positive";
    return false;
  }
  if (!tabulate_fits_native_int(last_layer_size)) {
    error = "last_layer_size exceeds the supported 32-bit integer range";
    return false;
  }
  if (!tabulate_checked_native_int_extent(
          {required_rows, last_layer_size, coefficients_per_feature},
          required_elements)) {
    error = "required table size exceeds the supported 32-bit integer range";
    return false;
  }
  return true;
}

// Validate SE-A / SE-Attention dimensions and all flattened tensor extents
// indexed with signed 32-bit int offsets by the native CPU/GPU forward, grad,
// and grad_grad kernels:
// - em_x / dy_dem_x / dz_dy_dem_x:     [nloc, nnei] (including the ago lookup
//                                       ii * nnei + nnei - 1, whose additive
//                                       intermediate reaches nloc * nnei)
// - em / dy_dem / dz_dy_dem:           [nloc, nnei, ndescrpt]
// - descriptor / dy / dz_dy:           [nloc, ndescrpt, last_layer_size]
// - two_embed / dy_dtwo / dz_dy_dtwo:  [nloc, nnei, last_layer_size]
//                                       (checked when has_two_embed is true)
inline bool tabulate_validate_se_a_index_ranges(const int64_t nloc,
                                                const int64_t nnei,
                                                const int64_t ndescrpt,
                                                const int64_t last_layer_size,
                                                const bool has_two_embed,
                                                int64_t& neighbor_count,
                                                int64_t& two_embed_elements,
                                                std::string& error) {
  if (!tabulate_fits_native_int(nloc) || !tabulate_fits_native_int(nnei) ||
      ndescrpt <= 0 || !tabulate_fits_native_int(ndescrpt)) {
    error = "em dimensions exceed the supported 32-bit integer range";
    return false;
  }
  if (last_layer_size <= 0) {
    error = "last_layer_size must be positive";
    return false;
  }
  if (!tabulate_fits_native_int(last_layer_size)) {
    error = "last_layer_size exceeds the supported 32-bit integer range";
    return false;
  }
  if (!tabulate_checked_native_int_extent({nloc, nnei}, neighbor_count)) {
    error =
        "em_x flattened index range exceeds the supported 32-bit integer range";
    return false;
  }
  int64_t em_elements = 0;
  if (!tabulate_checked_native_int_extent({nloc, nnei, ndescrpt},
                                          em_elements)) {
    error =
        "em flattened index range exceeds the supported 32-bit integer range";
    return false;
  }
  int64_t descriptor_elements = 0;
  if (!tabulate_checked_native_int_extent({nloc, ndescrpt, last_layer_size},
                                          descriptor_elements)) {
    error =
        "descriptor flattened index range exceeds the supported 32-bit integer "
        "range";
    return false;
  }
  two_embed_elements = 0;
  if (has_two_embed && !tabulate_checked_native_int_extent(
                           {nloc, nnei, last_layer_size}, two_embed_elements)) {
    error =
        "two_embed flattened index range exceeds the supported 32-bit integer "
        "range";
    return false;
  }
  return true;
}

// Validate SE-T / SE-T-TEBD dimensions and all flattened tensor extents
// indexed with signed 32-bit int offsets by the native CPU/GPU forward, grad,
// and grad_grad kernels:
// - em / em_x / dy_dem / dy_dem_x / dz_dy_dem / dz_dy_dem_x:
//     [nloc, nnei_i, nnei_j]
// - descriptor / dy / dz_dy:
//     [nloc, nnei_i, nnei_j, last_layer_size] when preserve_neighbor_dims is
//     true (SE-T-TEBD), or [nloc, last_layer_size] otherwise (SE-T).
inline bool tabulate_validate_se_t_index_ranges(
    const int64_t nloc,
    const int64_t nnei_i,
    const int64_t nnei_j,
    const int64_t last_layer_size,
    const bool preserve_neighbor_dims,
    int64_t& em_elements,
    std::string& error) {
  if (!tabulate_fits_native_int(nloc) || !tabulate_fits_native_int(nnei_i) ||
      !tabulate_fits_native_int(nnei_j)) {
    error = "em dimensions exceed the supported 32-bit integer range";
    return false;
  }
  if (last_layer_size <= 0) {
    error = "last_layer_size must be positive";
    return false;
  }
  if (!tabulate_fits_native_int(last_layer_size)) {
    error = "last_layer_size exceeds the supported 32-bit integer range";
    return false;
  }
  if (!tabulate_checked_native_int_extent({nloc, nnei_i, nnei_j},
                                          em_elements)) {
    error =
        "em flattened index range exceeds the supported 32-bit integer range";
    return false;
  }
  int64_t descriptor_elements = 0;
  const bool descriptor_ok =
      preserve_neighbor_dims
          ? tabulate_checked_native_int_extent(
                {nloc, nnei_i, nnei_j, last_layer_size}, descriptor_elements)
          : tabulate_checked_native_int_extent({nloc, last_layer_size},
                                               descriptor_elements);
  if (!descriptor_ok) {
    error =
        "descriptor flattened index range exceeds the supported 32-bit integer "
        "range";
    return false;
  }
  return true;
}

// Validate SE-R dimensions and all flattened tensor extents indexed with
// signed 32-bit int offsets by the native CPU/GPU forward, grad, and grad_grad
// kernels:
// - em / dy_dem / dz_dy_dem:  [nloc, nnei]
// - descriptor / dy / dz_dy:  [nloc, nnei, last_layer_size]
inline bool tabulate_validate_se_r_index_ranges(const int64_t nloc,
                                                const int64_t nnei,
                                                const int64_t last_layer_size,
                                                std::string& error) {
  if (!tabulate_fits_native_int(nloc) || !tabulate_fits_native_int(nnei)) {
    error = "em dimensions exceed the supported 32-bit integer range";
    return false;
  }
  if (last_layer_size <= 0) {
    error = "last_layer_size must be positive";
    return false;
  }
  if (!tabulate_fits_native_int(last_layer_size)) {
    error = "last_layer_size exceeds the supported 32-bit integer range";
    return false;
  }
  int64_t em_elements = 0;
  if (!tabulate_checked_native_int_extent({nloc, nnei}, em_elements)) {
    error =
        "em flattened index range exceeds the supported 32-bit integer range";
    return false;
  }
  int64_t descriptor_elements = 0;
  if (!tabulate_checked_native_int_extent({nloc, nnei, last_layer_size},
                                          descriptor_elements)) {
    error =
        "descriptor flattened index range exceeds the supported 32-bit integer "
        "range";
    return false;
  }
  return true;
}

}  // namespace deepmd
