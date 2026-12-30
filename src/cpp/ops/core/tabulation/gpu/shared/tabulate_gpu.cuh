// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "device.h"
#include "tabulation/spline.h"

namespace deepmd {
namespace detail {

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
      spline::Layout<spline::Grid::Radial, FPTYPE>::from_info(table_info,
                                                              last_layer_size);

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
      spline::Layout<spline::Grid::Angular, FPTYPE>::from_info(table_info,
                                                               last_layer_size);

  void forward(FPTYPE* out) const;
  void grad(FPTYPE* dy_dem_x, FPTYPE* dy_dem, const FPTYPE* dy) const;
  void grad_grad(FPTYPE* dz_dy,
                 const FPTYPE* dz_dy_dem_x,
                 const FPTYPE* dz_dy_dem) const;

  // The type-embedding variant retains each pair instead of reducing over it.
  void forward_tebd(FPTYPE* out) const;
  void grad_tebd(FPTYPE* dy_dem_x, const FPTYPE* dy) const;
  void grad_grad_tebd(FPTYPE* dz_dy, const FPTYPE* dz_dy_dem_x) const;
};

template <typename FPTYPE>
struct TabulateSeRGpu {
  GpuStream stream;
  const FPTYPE* table;
  const FPTYPE* table_info;
  const FPTYPE* em;
  int nloc;
  int nnei;
  int last_layer_size;

  const spline::Layout<spline::Grid::Radial, FPTYPE> layout =
      spline::Layout<spline::Grid::Radial, FPTYPE>::from_info(table_info,
                                                              last_layer_size);

  void forward(FPTYPE* out) const;
  void grad(FPTYPE* dy_dem, const FPTYPE* dy) const;
  void grad_grad(FPTYPE* dz_dy, const FPTYPE* dz_dy_dem) const;
};

}  // namespace detail
}  // namespace deepmd
