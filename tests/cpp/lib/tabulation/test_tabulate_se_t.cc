// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "components.h"
#include "tabulate.h"
#include "tabulation_test.h"

namespace {

using deepmd_test::expect_components;
using deepmd_test::Quintic;

class TestTabulateSeT : public ::testing::Test {
 protected:
  static constexpr int nloc = 192;
  static constexpr int nnei_i = 4;
  static constexpr int nnei_j = 4;
  static constexpr int pairs = nnei_i * nnei_j;
  static constexpr int channels = 4;
  const std::vector<double> info = {-1., 1., 3., 1., 2., -1.};
  std::vector<double> table, x, weights, dy;
  std::vector<double> expected, expected_dx, expected_dw;

  void SetUp() override {
    table = Quintic::coefficients({-3., -1., 0., 1.}, channels);

    for (int i = 0; i < nloc * channels; ++i) {
      dy.push_back((i % 17 - 8) / 8.);
    }
    expected.resize(nloc * channels);
    expected_dx.resize(nloc * pairs);
    expected_dw.resize(nloc * pairs);
    for (int p = 0; p < nloc * pairs; ++p) {
      x.push_back(((p * 13) % 47 - 23) / 8.);
      weights.push_back(((p * 7) % 31 - 15) / 16.);
      for (int c = 0; c < channels; ++c) {
        const int index = p / pairs * channels + c;
        const double value = Quintic::value(x[p], c);
        const double slope = Quintic::slope(x[p], c);
        expected[index] += weights[p] * value;
        expected_dx[p] += dy[index] * weights[p] * slope;
        expected_dw[p] += dy[index] * value;
      }
    }
  }
};

TEST_F(TestTabulateSeT, tabulate_fusion_se_t_cpu) {
  std::vector<double> result(nloc * channels);
  deepmd::tabulate_fusion_se_t_cpu(result.data(), table.data(), info.data(),
                                   x.data(), weights.data(), nloc, nnei_i,
                                   nnei_j, channels);
  expect_components(result, expected, 1e-5, channels);
}

TEST_F(TestTabulateSeT, tabulate_fusion_se_t_grad_cpu) {
  std::vector<double> dx(x.size()), dw(weights.size());
  deepmd::tabulate_fusion_se_t_grad_cpu(
      dx.data(), dw.data(), table.data(), info.data(), x.data(), weights.data(),
      dy.data(), nloc, nnei_i, nnei_j, channels);
  expect_components(dx, expected_dx, 1e-5, pairs);
  expect_components(dw, expected_dw, 1e-5, pairs);
}

TEST_F(TestTabulateSeT, empty_axes_cpu) {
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

TEST_F(TestTabulateSeT, tabulate_fusion_se_t_gpu) {
  DeviceBuffer<double> coefficients(table), points(x), multipliers(weights);
  std::vector<double> result(nloc * channels);
  DeviceBuffer<double> output(result.size());
  deepmd::tabulate_fusion_se_t_gpu(
      output.data(), coefficients.data(), info.data(), points.data(),
      multipliers.data(), nloc, nnei_i, nnei_j, channels);
  deepmd::memcpy_device_to_host(output.data(), result);
  expect_components(result, expected, 1e-5, channels);
}

TEST_F(TestTabulateSeT, gpu_launch_width) {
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

TEST_F(TestTabulateSeT, tabulate_fusion_se_t_grad_gpu) {
  DeviceBuffer<double> coefficients(table), points(x), multipliers(weights),
      upstream(dy), dx(x.size()), dw(weights.size());
  deepmd::tabulate_fusion_se_t_grad_gpu(
      dx.data(), dw.data(), coefficients.data(), info.data(), points.data(),
      multipliers.data(), upstream.data(), nloc, nnei_i, nnei_j, channels);
  std::vector<double> grad_x(x.size()), grad_w(weights.size());
  deepmd::memcpy_device_to_host(dx.data(), grad_x);
  deepmd::memcpy_device_to_host(dw.data(), grad_w);
  expect_components(grad_x, expected_dx, 1e-5, pairs);
  expect_components(grad_w, expected_dw, 1e-5, pairs);
}

TEST_F(TestTabulateSeT, grad_grad_gpu_matches_cpu_within_one_interval) {
  const double knot = info[0] + info[3];
  const std::vector<double> points = {
      knot + 0.125 * info[3], knot + 0.25 * info[3], knot + 0.75 * info[3]};
  const std::vector<double> factors = {-0.75, 0.25, 0.5};
  const std::vector<double> vx = {0.5, -0.25, 0.75};
  const std::vector<double> vw = {-0.2, 0.4, 0.1};
  std::vector<double> reference(channels), actual(channels);
  deepmd::tabulate_fusion_se_t_grad_grad_cpu(
      reference.data(), table.data(), info.data(), points.data(),
      factors.data(), vx.data(), vw.data(), 1, 1, points.size(), channels);

  DeviceBuffer<double> output(channels), coefficients(table), input(points),
      multipliers(factors), direction_x(vx), direction_w(vw);
  deepmd::tabulate_fusion_se_t_grad_grad_gpu(
      output.data(), coefficients.data(), info.data(), input.data(),
      multipliers.data(), direction_x.data(), direction_w.data(), 1, 1,
      points.size(), channels);
  deepmd::memcpy_device_to_host(output.data(), actual);
  expect_components(actual, reference, 1e-10, channels);
}

TEST_F(TestTabulateSeT, grad_gpu_partial_neighbor_tiles) {
  DeviceBuffer<double> coefficients(table);
  DeviceBuffer<double> upstream(
      std::vector<double>(dy.begin(), dy.begin() + channels));
  for (int count : {1, 3, 5}) {
    SCOPED_TRACE(count);
    std::vector<double> ref_x(count), ref_w(count);
    deepmd::tabulate_fusion_se_t_grad_cpu(
        ref_x.data(), ref_w.data(), table.data(), info.data(), x.data(),
        weights.data(), dy.data(), 1, 1, count, channels);

    DeviceBuffer<double> points(
        std::vector<double>(x.begin(), x.begin() + count));
    DeviceBuffer<double> multipliers(
        std::vector<double>(weights.begin(), weights.begin() + count));
    DeviceBuffer<double> dx(count), dw(count);
    deepmd::tabulate_fusion_se_t_grad_gpu(
        dx.data(), dw.data(), coefficients.data(), info.data(), points.data(),
        multipliers.data(), upstream.data(), 1, 1, count, channels);
    std::vector<double> grad_x(count), grad_w(count);
    deepmd::memcpy_device_to_host(dx.data(), grad_x);
    deepmd::memcpy_device_to_host(dw.data(), grad_w);
    expect_components(grad_x, ref_x, 1e-10, count);
    expect_components(grad_w, ref_w, 1e-10, count);
  }
}
#endif

}  // namespace
