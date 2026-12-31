// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <algorithm>
#include <vector>

#include "components.h"
#include "tabulate.h"
#include "tabulation_test.h"

namespace {

using deepmd_test::expect_components;
using deepmd_test::Quintic;
using deepmd_test::read_output;
using deepmd_test::Values;

constexpr int channels = 4;
const Values info = {-1., 1., 3., 1., 2., -1.};
const Values table = Quintic::coefficients({-3., -1., 0., 1.}, channels);

template <class Buffer, class Forward, class Grad, class GradGrad>
void check_pairs(Forward forward, Grad grad, GradGrad grad_grad) {
  constexpr int nloc = 4, ni = 3;
  const Buffer coefficients(table);
  // The second neighbor axis spans full and partial four-warp tiles.
  for (int nj : {1, 3, 4, 5}) {
    SCOPED_TRACE(nj);
    const int pairs = ni * nj;
    Values x(nloc * pairs), weights(x.size()), dy(nloc * channels);
    Values vx(x.size()), vw(x.size());
    Values expected(dy.size()), expected_dx(x.size()), expected_dw(x.size()),
        expected_ddy(dy.size());
    for (int i = 0; i < dy.size(); ++i) {
      dy[i] = (i % 17 - 8) / 8.;
    }
    // Adjacent samples exercise coefficient reuse within an interval as
    // well as changes of interval on both sides of the fine grid.
    for (int p = 0; p < x.size(); ++p) {
      x[p] = (p % 47 - 23) / 8.;
      weights[p] = ((p * 7) % 31 - 15) / 16.;
      vx[p] = (p % 11 - 5) / 8.;
      vw[p] = (p % 13 - 6) / 8.;
      for (int c = 0; c < channels; ++c) {
        const int index = p / pairs * channels + c;
        const double value = Quintic::value(x[p], c);
        const double slope = weights[p] * Quintic::slope(x[p], c);
        expected[index] += weights[p] * value;
        expected_dx[p] += dy[index] * slope;
        expected_dw[p] += dy[index] * value;
        // The derivative with respect to dy is the directional derivative
        // of the weighted sum along the independent point and weight probes.
        expected_ddy[index] += vx[p] * slope + vw[p] * value;
      }
    }
    const Buffer points(x), factors(weights), upstream(dy), probe_x(vx),
        probe_w(vw);
    Buffer y(expected.size()), dx(x.size()), dw(weights.size()), ddy(dy.size());
    forward(y.data(), coefficients.data(), info.data(), points.data(),
            factors.data(), nloc, ni, nj, channels);
    grad(dx.data(), dw.data(), coefficients.data(), info.data(), points.data(),
         factors.data(), upstream.data(), nloc, ni, nj, channels);
    grad_grad(ddy.data(), coefficients.data(), info.data(), points.data(),
              factors.data(), probe_x.data(), probe_w.data(), nloc, ni, nj,
              channels);
    expect_components(read_output(y, expected.size()), expected, 1e-10,
                      channels);
    expect_components(read_output(dx, x.size()), expected_dx, 1e-10, pairs);
    expect_components(read_output(dw, x.size()), expected_dw, 1e-10, pairs);
    expect_components(read_output(ddy, dy.size()), expected_ddy, 1e-10,
                      channels);
  }
}

TEST(TestTabulateSeT, tabulate_fusion_se_t_cpu) {
  check_pairs<Values>(deepmd::tabulate_fusion_se_t_cpu<double>,
                      deepmd::tabulate_fusion_se_t_grad_cpu<double>,
                      deepmd::tabulate_fusion_se_t_grad_grad_cpu<double>);
}

TEST(TestTabulateSeT, empty_axes_cpu) {
  constexpr int nnei_j = 4;
  deepmd::tabulate_fusion_se_t_cpu<double>(nullptr, table.data(), info.data(),
                                           nullptr, nullptr, 0, 0, 0, channels);
  deepmd::tabulate_fusion_se_t_grad_cpu<double>(nullptr, nullptr, table.data(),
                                                info.data(), nullptr, nullptr,
                                                nullptr, 0, 0, 0, channels);
  deepmd::tabulate_fusion_se_t_grad_grad_cpu<double>(
      nullptr, table.data(), info.data(), nullptr, nullptr, nullptr, nullptr, 0,
      0, 0, channels);

  std::vector<double> out(2 * channels, 1.0);
  deepmd::tabulate_fusion_se_t_cpu<double>(out.data(), table.data(),
                                           info.data(), nullptr, nullptr, 2, 0,
                                           nnei_j, channels);
  for (double value : out) {
    EXPECT_EQ(value, 0.0);
  }
  deepmd::tabulate_fusion_se_t_grad_cpu<double>(
      nullptr, nullptr, table.data(), info.data(), nullptr, nullptr, out.data(),
      2, 0, nnei_j, channels);
  std::fill(out.begin(), out.end(), 1.0);
  deepmd::tabulate_fusion_se_t_grad_grad_cpu<double>(
      out.data(), table.data(), info.data(), nullptr, nullptr, nullptr, nullptr,
      2, 0, nnei_j, channels);
  for (double value : out) {
    EXPECT_EQ(value, 0.0);
  }
}

#if DEEPMD_USE_CUDA || DEEPMD_USE_ROCM
using deepmd_test::DeviceBuffer;

TEST(TestTabulateSeT, tabulate_fusion_se_t_gpu) {
  check_pairs<DeviceBuffer<double>>(
      deepmd::tabulate_fusion_se_t_gpu<double>,
      deepmd::tabulate_fusion_se_t_grad_gpu<double>,
      deepmd::tabulate_fusion_se_t_grad_grad_gpu<double>);
}

TEST(TestTabulateSeT, gpu_launch_width) {
  DeviceBuffer<double> output(1024);
  const auto empty = [&](int width) {
    deepmd::tabulate_fusion_se_t_gpu<double>(
        output.data(), nullptr, info.data(), nullptr, nullptr, 1, 0, 0, width);
  };
  EXPECT_THROW(empty(0), deepmd::deepmd_exception);
  EXPECT_THROW(empty(1025), deepmd::deepmd_exception);
  empty(1024);
  EXPECT_EQ(deepmd_test::read_output(output, 1024), std::vector<double>(1024));
}
#endif

}  // namespace
