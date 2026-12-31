// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include "components.h"
#include "tabulate.h"
#include "tabulation_test.h"

namespace {

using deepmd_test::expect_components;
using deepmd_test::Quintic;
using deepmd_test::read_output;
using deepmd_test::Values;

template <class Buffer, class Forward, class Grad, class GradGrad>
void check_points(const Values& knots,
                  const Values& info,
                  const Values& x,
                  int channels,
                  Forward forward,
                  Grad grad,
                  GradGrad grad_grad) {
  Values expected, dy, direction, expected_dx(x.size()), expected_ddy;
  for (int p = 0; p < x.size(); ++p) {
    direction.push_back((2 * p - 9) / 8.);
    for (int c = 0; c < channels; ++c) {
      dy.push_back(((7 * p + 3 * c) % 17 - 8) / 8.);
      expected.push_back(Quintic::value(x[p], c));
      const double slope = Quintic::slope(x[p], c);
      expected_dx[p] += dy.back() * slope;
      expected_ddy.push_back(direction.back() * slope);
    }
  }
  const Buffer table(Quintic::coefficients(knots, channels)), points(x),
      upstream(dy), probe(direction);
  Buffer y(expected.size()), dx(x.size()), ddy(expected.size());
  forward(y.data(), table.data(), info.data(), points.data());
  grad(dx.data(), table.data(), info.data(), points.data(), upstream.data());
  grad_grad(ddy.data(), table.data(), info.data(), points.data(), probe.data());
  expect_components(read_output(ddy, expected.size()), expected_ddy, 1e-10,
                    channels);
  expect_components(read_output(y, expected.size()), expected, 1e-10, channels);
  expect_components(read_output(dx, x.size()), expected_dx, 1e-10);
}

template <class Buffer, class Forward, class Grad, class GradGrad>
void check_radial(Forward forward, Grad grad, GradGrad grad_grad) {
  constexpr int width = 19;
  // The neighbor axis spans a full four-warp tile and a partial tile.
  check_points<Buffer>(
      deepmd_test::radial_knots, deepmd_test::radial_info,
      {0.125, 0.5, 1., 2.125, 0.625, 1.25, 0.375, 2.5, 0.75, 1.875}, width,
      [&](auto y, auto table, auto info, auto points) {
        forward(y, table, info, points, 2, 5, width);
      },
      [&](auto dx, auto table, auto info, auto points, auto dy) {
        grad(dx, table, info, points, dy, 2, 5, width);
      },
      [&](auto ddy, auto table, auto info, auto points, auto direction) {
        grad_grad(ddy, table, info, points, direction, 2, 5, width);
      });
}

template <class Buffer, class Forward, class Grad, class GradGrad>
void check_angular(Forward forward, Grad grad, GradGrad grad_grad) {
  constexpr int width = 4;
  // Two asymmetric 2 x 3 arrays include both coarse segments and the
  // partial final interval [3, 4].
  check_points<Buffer>(
      {-4., -2., -1., 0., 1., 3.}, {-2., 1., 4., 1., 2.},
      {-3.5, -2., 0.5, 1.25, 2., 3.875, 1., -0.25, -1.5, 0., 3., -2.625}, width,
      [&](auto y, auto table, auto info, auto points) {
        forward(y, table, info, points, nullptr, 2, 2, 3, width);
      },
      [&](auto dx, auto table, auto info, auto points, auto dy) {
        grad(dx, table, info, points, nullptr, dy, 2, 2, 3, width);
      },
      [&](auto ddy, auto table, auto info, auto points, auto direction) {
        grad_grad(ddy, table, info, points, nullptr, direction, 2, 2, 3, width);
      });
}

TEST(TabulatePoints, radial_cpu) {
  check_radial<Values>(deepmd::tabulate_fusion_se_r_cpu<double>,
                       deepmd::tabulate_fusion_se_r_grad_cpu<double>,
                       deepmd::tabulate_fusion_se_r_grad_grad_cpu<double>);
}

TEST(TabulatePoints, angular_cpu) {
  check_angular<Values>(
      deepmd::tabulate_fusion_se_t_tebd_cpu<double>,
      deepmd::tabulate_fusion_se_t_tebd_grad_cpu<double>,
      deepmd::tabulate_fusion_se_t_tebd_grad_grad_cpu<double>);
}

#if DEEPMD_USE_CUDA || DEEPMD_USE_ROCM
using deepmd_test::DeviceValues;

TEST(TabulatePoints, radial_gpu) {
  check_radial<DeviceValues>(
      deepmd::tabulate_fusion_se_r_gpu<double>,
      deepmd::tabulate_fusion_se_r_grad_gpu<double>,
      deepmd::tabulate_fusion_se_r_grad_grad_gpu<double>);
}

TEST(TabulatePoints, angular_gpu) {
  check_angular<DeviceValues>(
      deepmd::tabulate_fusion_se_t_tebd_gpu<double>,
      deepmd::tabulate_fusion_se_t_tebd_grad_gpu<double>,
      deepmd::tabulate_fusion_se_t_tebd_grad_grad_gpu<double>);
}
#endif

}  // namespace
