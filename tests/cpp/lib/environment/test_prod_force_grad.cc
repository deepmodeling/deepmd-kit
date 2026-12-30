// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <vector>

#include "device_buffer.h"
#include "periodic_environment.h"
#include "prod_force_grad.h"

namespace {

using deepmd_test::decreasing_values;
using deepmd_test::expect_components;
using deepmd_test::PeriodicEnvironment;
using deepmd_test::repeat_vector;

constexpr int kFrames = 2;
using Kernel = decltype(&deepmd::prod_force_grad_r_cpu<double>);

const std::vector<double> kAngular = {
    -0.12141, -0.11963, 0.01198,  0.04647,  0.00000,  0.00000,  0.00000,
    0.00000,  0.00000,  0.00000,  0.00000,  0.00000,  0.00000,  0.00000,
    0.00000,  0.00000,  0.00000,  0.00000,  0.00000,  0.00000,  -0.04188,
    0.37642,  0.28680,  0.26547,  -0.40861, 0.25610,  -0.02009, 1.00344,
    -0.16166, -0.16355, 0.03691,  0.01165,  -0.08770, -0.08561, -0.00398,
    0.02366,  0.00000,  0.00000,  0.00000,  0.00000,  -0.04188, -0.37642,
    -0.28680, -0.26547, -0.03357, -0.03151, 0.00454,  0.01377,  0.00000,
    0.00000,  0.00000,  0.00000,  0.00000,  0.00000,  0.00000,  0.00000,
    0.00000,  0.00000,  0.00000,  0.00000,  -0.04304, 0.05219,  0.08677,
    0.16032,  -0.05232, -0.05123, 0.01227,  0.00935,  -0.01420, -0.01366,
    -0.00022, 0.00404,  0.00000,  0.00000,  0.00000,  0.00000,  0.00000,
    0.00000,  0.00000,  0.00000,  -0.40861, -0.25610, 0.02009,  -1.00344,
    -0.04863, -0.04701, 0.02501,  0.01556,  0.00000,  0.00000,  0.00000,
    0.00000,  0.00000,  0.00000,  0.00000,  0.00000,  0.00000,  0.00000,
    0.00000,  0.00000,  -0.04304, -0.05219, -0.08677, -0.16032, -0.08249,
    -0.07502, 0.04767,  -0.00448, -0.08260, -0.08165, 0.01821,  0.01869,
    0.00000,  0.00000,  0.00000,  0.00000,  0.00000,  0.00000,  0.00000,
    0.00000,  -0.12141, 0.11963,  -0.01198, -0.04647, 0.00000,  0.00000,
    0.00000,  0.00000,  0.00000,  0.00000,  0.00000,  0.00000,  0.00000,
    0.00000,  0.00000,  0.00000,  0.00000,  0.00000,  0.00000,  0.00000,
    -0.16227, 0.28667,  0.50683,  0.06651,  -0.58330, -0.45376, 0.37464,
    0.93891,  -0.04863, 0.04701,  -0.02501, -0.01556, -0.03357, 0.03151,
    -0.00454, -0.01377, 0.00000,  0.00000,  0.00000,  0.00000,  -0.16227,
    -0.28667, -0.50683, -0.06651, -0.16166, 0.16355,  -0.03691, -0.01165,
    0.00000,  0.00000,  0.00000,  0.00000,  0.00000,  0.00000,  0.00000,
    0.00000,  0.00000,  0.00000,  0.00000,  0.00000,  -0.04418, 0.09284,
    0.09569,  0.19565,  -0.08249, 0.07502,  -0.04767, 0.00448,  -0.05232,
    0.05123,  -0.01227, -0.00935, 0.00000,  0.00000,  0.00000,  0.00000,
    0.00000,  0.00000,  0.00000,  0.00000,  -0.58330, 0.45376,  -0.37464,
    -0.93891, -0.08770, 0.08561,  0.00398,  -0.02366, 0.00000,  0.00000,
    0.00000,  0.00000,  0.00000,  0.00000,  0.00000,  0.00000,  0.00000,
    0.00000,  0.00000,  0.00000,  -0.04418, -0.09284, -0.09569, -0.19565,
    -0.08260, 0.08165,  -0.01821, -0.01869, -0.01420, 0.01366,  0.00022,
    -0.00404, 0.00000,  0.00000,  0.00000,  0.00000,  0.00000,  0.00000,
    0.00000,  0.00000,
};

const std::vector<double> kRadial = {
    -0.12141, -1.33062, 0.12948,  0.50970,  0.00000,  0.00000,  0.00000,
    0.00000,  0.00000,  0.00000,  -0.04188, 0.75283,  9.26593,  8.54987,
    -0.54546, -0.01575, 0.00681,  0.02755,  0.00000,  0.00000,  -0.40861,
    0.12805,  -0.45057, 15.54539, -1.52411, 0.04701,  0.05002,  0.04668,
    0.00000,  0.00000,  -0.12141, -1.21099, 0.11750,  0.46323,  0.00000,
    0.00000,  0.00000,  0.00000,  0.00000,  0.00000,  -0.16227, -1.14667,
    14.61804, 1.94488,  1.18285,  -0.04089, -0.01845, -0.00874, 0.00000,
    0.00000,  -0.58330, 1.13439,  5.18696,  13.10426, 0.49773,  0.01712,
    0.00239,  -0.01893, 0.00000,  0.00000,
};

std::vector<double> incoming_gradient(const PeriodicEnvironment& e) {
  return repeat_vector(decreasing_values(e.nloc * 3, 10., 0.1), kFrames);
}

void check_cpu(const PeriodicEnvironment& e,
               Kernel kernel,
               const std::vector<double>& expected) {
  std::vector<double> grad_net(kFrames * e.nloc * e.ndescrpt);
  const auto incoming = incoming_gradient(e);
  const auto derivatives = repeat_vector(e.env_deriv, kFrames);
  const auto indices = repeat_vector(e.nlist, kFrames);
  kernel(grad_net.data(), incoming.data(), derivatives.data(), indices.data(),
         e.nloc, e.nnei, kFrames);
  expect_components(grad_net, repeat_vector(expected, kFrames));
}

TEST(TestProdForceGradA, cpu) {
  check_cpu({deepmd::env_mat_a_cpu<double>, 4},
            deepmd::prod_force_grad_a_cpu<double>, kAngular);
}

TEST(TestProdForceGradR, cpu) {
  check_cpu({deepmd::env_mat_a_cpu<double>, 1},
            deepmd::prod_force_grad_r_cpu<double>, kRadial);
}

#if DEEPMD_USE_CUDA || DEEPMD_USE_ROCM
using deepmd_test::DeviceBuffer;

void check_gpu(const PeriodicEnvironment& e,
               Kernel kernel,
               const std::vector<double>& expected) {
  std::vector<double> grad_net(kFrames * e.nloc * e.ndescrpt);
  DeviceBuffer<double> output(grad_net.size());
  DeviceBuffer<double> incoming(incoming_gradient(e));
  DeviceBuffer<double> derivatives(repeat_vector(e.env_deriv, kFrames));
  DeviceBuffer<int> indices(repeat_vector(e.nlist, kFrames));
  kernel(output.data(), incoming.data(), derivatives.data(), indices.data(),
         e.nloc, e.nnei, kFrames);
  deepmd::memcpy_device_to_host(output.data(), grad_net);
  expect_components(grad_net, repeat_vector(expected, kFrames));
}

TEST(TestProdForceGradA, gpu) {
  check_gpu({deepmd::env_mat_a_cpu<double>, 4},
            deepmd::prod_force_grad_a_gpu<double>, kAngular);
}

TEST(TestProdForceGradR, gpu) {
  check_gpu({deepmd::env_mat_a_cpu<double>, 1},
            deepmd::prod_force_grad_r_gpu<double>, kRadial);
}
#endif

}  // namespace
