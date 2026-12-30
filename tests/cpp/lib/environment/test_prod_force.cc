// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <vector>

#include "device_buffer.h"
#include "periodic_environment.h"
#include "prod_force.h"

namespace {

using deepmd_test::decreasing_values;
using deepmd_test::expect_components;
using deepmd_test::PeriodicEnvironment;
using deepmd_test::repeat_vector;

constexpr int kFrames = 2;
using Kernel = decltype(&deepmd::prod_force_r_cpu<double>);

const std::vector<double> kAngular = {
    9.44498,   -13.86254, 10.52884,  -19.42688, 8.09273,   19.64478, 4.81771,
    11.39255,  12.38830,  -16.65832, 6.65153,   -10.15585, 1.16660,  -14.43259,
    22.97076,  22.86479,  7.42726,   -11.41943, -7.67893,  -7.23287, -11.33442,
    -4.51184,  -3.80588,  -2.44935,  0.00000,   0.00000,   0.00000,  0.00000,
    0.00000,   0.00000,   0.00000,   0.00000,   0.00000,   0.00000,  0.00000,
    0.00000,   0.00000,   0.00000,   0.00000,   0.00000,   0.00000,  0.00000,
    0.00000,   0.00000,   0.00000,   0.00000,   0.00000,   0.00000,  0.00000,
    0.00000,   0.00000,   0.00000,   0.00000,   0.00000,   0.00000,  0.00000,
    0.00000,   0.00000,   0.00000,   0.00000,   0.00000,   0.00000,  0.00000,
    0.00000,   0.00000,   0.00000,   0.00000,   0.00000,   0.00000,  0.00000,
    0.00000,   0.00000,   0.00000,   0.00000,   0.00000,   0.00000,  0.00000,
    0.00000,   0.00000,   0.00000,   0.00000,   0.00000,   0.00000,  0.00000,
    0.00000,   0.00000,   0.00000,   0.00000,   0.00000,   0.00000,  0.00000,
    0.00000,   0.00000,   0.00000,   0.00000,   0.00000,   1.16217,  6.16192,
    -28.79094, 3.81076,   -0.01986,  -1.01629,  3.65869,   -0.49195, -0.07437,
    1.35028,   0.11969,   -0.29201,  0.00000,   0.00000,   0.00000,  0.00000,
    0.00000,   0.00000,   0.00000,   0.00000,   0.00000,   0.00000,  0.00000,
    0.00000,   0.00000,   0.00000,   0.00000,   0.00000,   0.00000,  0.00000,
    0.00000,   0.00000,   0.00000,   0.00000,   0.00000,   0.00000,  0.00000,
    0.00000,   0.00000,   0.00000,   0.00000,   0.00000,   0.00000,  0.00000,
    0.00000,   0.00000,   0.00000,   0.00000,
};

const std::vector<double> kRadial = {
    8.47974,  -14.40744, -6.87937,  -20.21879, 5.47417,   14.86084, -0.70576,
    9.63198,  -8.41144,  -17.41399, 6.52118,   -13.13187, 2.88846,  -16.66137,
    25.88393, 26.73044,  9.31580,   -12.21548, -7.12901,  -7.68483, 4.98461,
    -4.37014, -1.12277,  2.89025,   0.00000,   0.00000,   0.00000,  0.00000,
    0.00000,  0.00000,   0.00000,   0.00000,   0.00000,   0.00000,  0.00000,
    0.00000,  0.00000,   0.00000,   0.00000,   0.00000,   0.00000,  0.00000,
    0.00000,  0.00000,   0.00000,   0.00000,   0.00000,   0.00000,  0.00000,
    0.00000,  0.00000,   0.00000,   0.00000,   0.00000,   0.00000,  0.00000,
    0.00000,  0.00000,   0.00000,   0.00000,   0.00000,   0.00000,  0.00000,
    0.00000,  0.00000,   0.00000,   0.00000,   0.00000,   0.00000,  0.00000,
    0.00000,  0.00000,   0.00000,   0.00000,   0.00000,   0.00000,  0.00000,
    0.00000,  0.00000,   0.00000,   0.00000,   0.00000,   0.00000,  0.00000,
    0.00000,  0.00000,   0.00000,   0.00000,   0.00000,   0.00000,  0.00000,
    0.00000,  0.00000,   0.00000,   0.00000,   0.00000,   7.16157,  8.72191,
    -7.70101, 2.00363,   0.18561,   -0.28694,  1.86052,   -0.06905, 0.11829,
    0.71335,  0.09481,   -0.11182,  0.00000,   0.00000,   0.00000,  0.00000,
    0.00000,  0.00000,   0.00000,   0.00000,   0.00000,   0.00000,  0.00000,
    0.00000,  0.00000,   0.00000,   0.00000,   0.00000,   0.00000,  0.00000,
    0.00000,  0.00000,   0.00000,   0.00000,   0.00000,   0.00000,  0.00000,
    0.00000,  0.00000,   0.00000,   0.00000,   0.00000,   0.00000,  0.00000,
    0.00000,  0.00000,   0.00000,   0.00000,
};

std::vector<double> incoming_gradient(const PeriodicEnvironment& e) {
  return repeat_vector(decreasing_values(e.nloc * e.ndescrpt, 10., 0.01),
                       kFrames);
}

void check_cpu(const PeriodicEnvironment& e,
               Kernel kernel,
               const std::vector<double>& expected) {
  std::vector<double> force(kFrames * e.nall * 3);
  const auto incoming = incoming_gradient(e);
  const auto derivatives = repeat_vector(e.env_deriv, kFrames);
  const auto indices = repeat_vector(e.nlist, kFrames);
  kernel(force.data(), incoming.data(), derivatives.data(), indices.data(),
         e.nloc, e.nall, e.nnei, kFrames);
  expect_components(force, repeat_vector(expected, kFrames));
}

TEST(TestProdForceA, cpu) {
  check_cpu({deepmd::env_mat_a_cpu<double>, 4},
            deepmd::prod_force_a_cpu<double>, kAngular);
}

TEST(TestProdForceR, cpu) {
  check_cpu({deepmd::env_mat_r_cpu<double>, 1},
            deepmd::prod_force_r_cpu<double>, kRadial);
}

#if DEEPMD_USE_CUDA || DEEPMD_USE_ROCM
using deepmd_test::DeviceBuffer;

void check_gpu(const PeriodicEnvironment& e,
               Kernel kernel,
               const std::vector<double>& expected) {
  std::vector<double> force(kFrames * e.nall * 3);
  DeviceBuffer<double> output(force.size());
  DeviceBuffer<double> incoming(incoming_gradient(e));
  DeviceBuffer<double> derivatives(repeat_vector(e.env_deriv, kFrames));
  DeviceBuffer<int> indices(repeat_vector(e.nlist, kFrames));
  kernel(output.data(), incoming.data(), derivatives.data(), indices.data(),
         e.nloc, e.nall, e.nnei, kFrames);
  deepmd::memcpy_device_to_host(output.data(), force);
  expect_components(force, repeat_vector(expected, kFrames));
}

TEST(TestProdForceA, gpu) {
  check_gpu({deepmd::env_mat_a_cpu<double>, 4},
            deepmd::prod_force_a_gpu<double>, kAngular);
}

TEST(TestProdForceR, gpu) {
  check_gpu({deepmd::env_mat_r_cpu<double>, 1},
            deepmd::prod_force_r_gpu<double>, kRadial);
}
#endif

}  // namespace
