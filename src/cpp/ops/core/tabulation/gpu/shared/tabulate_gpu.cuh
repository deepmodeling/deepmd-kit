// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "device.h"
#include "tabulation/spline.h"

namespace deepmd {
namespace detail {

// SE-T assigns one thread to each output column. Other kernels tile columns.
inline int checked_width(int width, bool se_t = false) {
  if (width <= 0 || (se_t && width > 1024)) {
    throw deepmd_exception(
        std::string("GPU tabulation requires last_layer_size ") +
        (se_t ? "between 1 and 1024" : "greater than zero") + ", got " +
        std::to_string(width));
  }
  return width;
}

// Each launch borrows the caller's stream and device storage. The interpolation
// bounds in table_info are read on the host before the launch returns.
template <typename FPTYPE>
struct TabulateSeAGpu {
  GpuStream stream;
  const FPTYPE* table;
  const FPTYPE* table_info;
  const FPTYPE* em_x;
  const FPTYPE* em;
  const FPTYPE* two_embed;
  int nloc;
  int nnei;
  int last_layer_size;
  bool is_sorted;
  int ndescrpt;

  const spline::Layout<spline::Grid::Radial, FPTYPE> layout =
      spline::Layout<spline::Grid::Radial, FPTYPE>::from_info(
          table_info, checked_width(last_layer_size));

  void forward(FPTYPE* out) const;
  void grad(FPTYPE* dy_dem_x,
            FPTYPE* dy_dem,
            FPTYPE* dy_dtwo,
            const FPTYPE* dy) const;
  void grad_grad(FPTYPE* dz_dy,
                 const FPTYPE* dz_dy_dem_x,
                 const FPTYPE* dz_dy_dem,
                 const FPTYPE* dz_dy_dtwo) const;

 private:
  template <int MTILE>
  void launch_forward(FPTYPE* out) const;
  template <int MTILE>
  void launch_grad(FPTYPE* dy_dem_x,
                   FPTYPE* dy_dem,
                   FPTYPE* dy_dtwo,
                   const FPTYPE* dy) const;
  template <int MTILE>
  void launch_grad_grad(FPTYPE* dz_dy,
                        const FPTYPE* dz_dy_dem_x,
                        const FPTYPE* dz_dy_dem,
                        const FPTYPE* dz_dy_dtwo) const;
};

template <typename FPTYPE>
struct TabulateSeTGpu {
  GpuStream stream;
  const FPTYPE* table;
  const FPTYPE* table_info;
  const FPTYPE* em_x;
  const FPTYPE* em;
  int nloc;
  int nnei_i;
  int nnei_j;
  int last_layer_size;

  const spline::Layout<spline::Grid::Angular, FPTYPE> layout =
      spline::Layout<spline::Grid::Angular, FPTYPE>::from_info(
          table_info, checked_width(last_layer_size, true));

  void forward(FPTYPE* out) const;
  void grad(FPTYPE* dy_dem_x, FPTYPE* dy_dem, const FPTYPE* dy) const;
  void grad_grad(FPTYPE* dz_dy,
                 const FPTYPE* dz_dy_dem_x,
                 const FPTYPE* dz_dy_dem) const;
};

// Each scalar supplies an independent vector of spline values.
template <spline::Grid grid, typename T>
struct TabulatePointsGpu {
  GpuStream stream;
  const T* table;
  const T* table_info;
  const T* x;
  std::int64_t count;
  int width;

  const spline::Layout<grid, T> layout =
      spline::Layout<grid, T>::from_info(table_info, checked_width(width));

  void forward(T* out) const;
  void grad(T* dx, const T* dy) const;
  void grad_grad(T* ddy, const T* direction) const;
};

}  // namespace detail
}  // namespace deepmd
