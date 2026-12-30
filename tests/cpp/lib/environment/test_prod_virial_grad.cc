// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <vector>

#include "device_buffer.h"
#include "periodic_environment.h"
#include "prod_virial_grad.h"

namespace {

using deepmd_test::decreasing_values;
using deepmd_test::expect_components;
using deepmd_test::PeriodicEnvironment;
using Kernel = decltype(&deepmd::prod_virial_grad_r_cpu<double>);

const std::vector<double> kAngular = {
    5.01828,  4.97546,  -0.09569, -1.15305, 0.00000,  0.00000,  0.00000,
    0.00000,  0.00000,  0.00000,  0.00000,  0.00000,  0.00000,  0.00000,
    0.00000,  0.00000,  0.00000,  0.00000,  0.00000,  0.00000,  -0.61704,
    1.06623,  0.15319,  0.24608,  5.28467,  -2.59553, 3.00729,  -8.19962,
    5.03021,  5.02151,  -0.86956, 0.26289,  2.75500,  2.70125,  0.22900,
    -0.54729, 0.00000,  0.00000,  0.00000,  0.00000,  -0.61704, -1.06623,
    -0.15319, -0.24608, 2.32844,  2.23467,  -0.16758, -0.70940, 0.00000,
    0.00000,  0.00000,  0.00000,  0.00000,  0.00000,  0.00000,  0.00000,
    0.00000,  0.00000,  0.00000,  0.00000,  1.74748,  -0.30379, -1.11004,
    -3.49833, 2.42774,  2.39284,  -0.45567, -0.22216, 0.60993,  0.59054,
    0.02135,  -0.15332, 0.00000,  0.00000,  0.00000,  0.00000,  0.00000,
    0.00000,  0.00000,  0.00000,  5.28467,  2.59553,  -3.00729, 8.19962,
    4.77234,  4.62396,  -1.90919, -0.44792, 0.00000,  0.00000,  0.00000,
    0.00000,  0.00000,  0.00000,  0.00000,  0.00000,  0.00000,  0.00000,
    0.00000,  0.00000,  1.74748,  0.30379,  1.11004,  3.49833,  4.06655,
    3.57849,  -2.07817, 0.88468,  3.61241,  3.58881,  -0.57839, -0.39969,
    0.00000,  0.00000,  0.00000,  0.00000,  0.00000,  0.00000,  0.00000,
    0.00000,  5.01828,  -4.97546, 0.09569,  1.15305,  0.00000,  0.00000,
    0.00000,  0.00000,  0.00000,  0.00000,  0.00000,  0.00000,  0.00000,
    0.00000,  0.00000,  0.00000,  0.00000,  0.00000,  0.00000,  0.00000,
    0.07573,  -3.82089, -2.40143, -0.67375, 9.64382,  8.39638,  -2.48922,
    -9.00792, 4.77234,  -4.62396, 1.90919,  0.44792,  2.32844,  -2.23467,
    0.16758,  0.70940,  0.00000,  0.00000,  0.00000,  0.00000,  0.07573,
    3.82089,  2.40143,  0.67375,  5.03021,  -5.02151, 0.86956,  -0.26289,
    0.00000,  0.00000,  0.00000,  0.00000,  0.00000,  0.00000,  0.00000,
    0.00000,  0.00000,  0.00000,  0.00000,  0.00000,  1.44012,  -1.15994,
    -0.66718, -3.33981, 4.06655,  -3.57849, 2.07817,  -0.88468, 2.42774,
    -2.39284, 0.45567,  0.22216,  0.00000,  0.00000,  0.00000,  0.00000,
    0.00000,  0.00000,  0.00000,  0.00000,  9.64382,  -8.39638, 2.48922,
    9.00792,  2.75500,  -2.70125, -0.22900, 0.54729,  0.00000,  0.00000,
    0.00000,  0.00000,  0.00000,  0.00000,  0.00000,  0.00000,  0.00000,
    0.00000,  0.00000,  0.00000,  1.44012,  1.15994,  0.66718,  3.33981,
    3.61241,  -3.58881, 0.57839,  0.39969,  0.60993,  -0.59054, -0.02135,
    0.15332,  0.00000,  0.00000,  0.00000,  0.00000,  0.00000,  0.00000,
    0.00000,  0.00000,
};

const std::vector<double> kRadial = {
    5.01828,   0.00000, 0.00000,   0.00000,  0.00000,   0.00000,  0.00000,
    0.00000,   0.00000, 0.00000,   -0.61704, -21.60321, 0.00000,  0.00000,
    0.00000,   0.42750, -0.17937,  -0.88567, 0.00000,   0.00000,  5.28467,
    -10.73121, 0.00000, 0.00000,   0.00000,  -1.13085,  -2.11178, -0.59649,
    0.00000,   0.00000, 5.01828,   0.00000,  0.00000,   0.00000,  0.00000,
    0.00000,   0.00000, 0.00000,   0.00000,  0.00000,   0.07573,  43.00720,
    0.00000,   0.00000, 0.00000,   0.73130,  0.71210,   -0.24082, 0.00000,
    0.00000,   9.64382, -42.10583, 0.00000,  0.00000,   0.00000,  -0.33429,
    -0.19384,  0.55423, 0.00000,   0.00000,
};

void check_cpu(const PeriodicEnvironment& e,
               Kernel kernel,
               const std::vector<double>& expected) {
  std::vector<double> grad_net(e.nloc * e.ndescrpt);
  const auto incoming = decreasing_values(9, 10., 1.);
  kernel(grad_net.data(), incoming.data(), e.env_deriv.data(), e.rij.data(),
         e.nlist.data(), e.nloc, e.nnei);
  expect_components(grad_net, expected);
}

TEST(TestProdVirialGradA, cpu) {
  check_cpu({deepmd::env_mat_a_cpu<double>, 4},
            deepmd::prod_virial_grad_a_cpu<double>, kAngular);
}

TEST(TestProdVirialGradR, cpu) {
  check_cpu({deepmd::env_mat_a_cpu<double>, 1},
            deepmd::prod_virial_grad_r_cpu<double>, kRadial);
}

#if DEEPMD_USE_CUDA || DEEPMD_USE_ROCM
using deepmd_test::DeviceBuffer;

void check_gpu(const PeriodicEnvironment& e,
               Kernel kernel,
               const std::vector<double>& expected) {
  std::vector<double> grad_net(e.nloc * e.ndescrpt);
  DeviceBuffer<double> output(grad_net.size());
  DeviceBuffer<double> incoming(decreasing_values(9, 10., 1.));
  DeviceBuffer<double> derivatives(e.env_deriv);
  DeviceBuffer<double> vectors(e.rij);
  DeviceBuffer<int> indices(e.nlist);
  kernel(output.data(), incoming.data(), derivatives.data(), vectors.data(),
         indices.data(), e.nloc, e.nnei);
  deepmd::memcpy_device_to_host(output.data(), grad_net);
  expect_components(grad_net, expected);
}

TEST(TestProdVirialGradA, gpu) {
  check_gpu({deepmd::env_mat_a_cpu<double>, 4},
            deepmd::prod_virial_grad_a_gpu<double>, kAngular);
}

TEST(TestProdVirialGradR, gpu) {
  check_gpu({deepmd::env_mat_a_cpu<double>, 1},
            deepmd::prod_virial_grad_r_gpu<double>, kRadial);
}
#endif

}  // namespace
