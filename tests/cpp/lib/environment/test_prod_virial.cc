// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <numeric>
#include <vector>

#include "device_buffer.h"
#include "periodic_environment.h"
#include "prod_virial.h"
#include "prod_virial_grad.h"

namespace {

using deepmd_test::Basis;
using deepmd_test::decreasing_values;
using deepmd_test::expect_components;
using deepmd_test::gradient_reference;
using deepmd_test::HostBuffer;
using deepmd_test::PeriodicEnvironment;
using deepmd_test::read_output;
using Gradient = decltype(&deepmd::prod_virial_grad_r_cpu<double>);
using Kernel = decltype(&deepmd::prod_virial_r_cpu<double>);

const std::vector<double> kAngular = {
    100.14628, 7.21146,   -24.62874, 6.19651,  23.31547,
    -19.77773, -26.79150, -20.92554, 38.84203,
};
const auto kAngularAtomic = deepmd_test::atomic_reference<9>({{
    {-3.24191, 1.35810, 2.45333, -9.14879, 3.83260, 6.92341, -10.54930, 4.41930,
     7.98326},
    {14.83563, -6.21493, -11.22697, 4.51124, -1.88984, -3.41391, 2.04717,
     -0.85760, -1.54921},
    {0.84708, -0.10308, 0.07324, 3.51825, -0.49788, 0.40314, 2.91345, -0.37264,
     0.27386},
    {12.62246, -5.19874, 7.42677, 4.80217, -2.69029, 5.41896, 9.55811, -2.42899,
     5.14893},
    {9.90295, 4.54279, -7.75115, -2.89155, 13.50055, -20.91993, 4.00314,
     -1.76293, 2.92724},
    {20.15105, 2.86856, -3.55868, -4.22796, -1.12700, 1.46999, -21.43180,
     -9.30194, 12.54538},
    {2.86811, 5.92934, -3.94618, 4.83313, 5.21197, -3.36488, 6.67852, 8.34225,
     -5.44992},
    {5.97941, 1.92669, -4.70211, 4.91215, 1.63145, -3.96250, 3.27415, 1.02612,
     -2.52585},
    {1.38833, 0.50613, -1.26233, 1.39901, 5.18116, -2.18118, -17.72748,
     -19.52039, 18.66001},
    {14.31034, 1.31715, -2.05955, -0.10872, 0.00743, 0.03656, -3.85572,
     -0.33481, 0.57900},
    {14.31190, -0.53814, 0.89498, -1.94166, 0.07960, -0.10726, -0.35985,
     0.03981, 0.03397},
    {6.17091, 0.81760, -0.97011, 0.53923, 0.07572, -0.08012, -1.34189, -0.17373,
     0.21536},
}});

const std::vector<double> kRadial = {
    105.83531, 8.37873,   -26.31645, 8.37873,  25.29640,
    -22.08303, -26.31645, -22.08303, 41.52565,
};
const auto kRadialAtomic = deepmd_test::atomic_reference<9>({{
    {5.82162, -2.43879, -4.40555, -2.43879, 1.02165, 1.84557, -4.40555, 1.84557,
     3.33393},
    {5.85102, -2.45110, -4.42780, -2.45110, 1.02681, 1.85489, -4.42780, 1.85489,
     3.35077},
    {12.99134, -1.65136, 1.27337, -1.65136, 0.31236, -0.30952, 1.27337,
     -0.30952, 0.34172},
    {14.20717, 0.71207, -0.80046, 0.71207, 3.33417, -5.06665, -0.80046,
     -5.06665, 7.86673},
    {6.35288, -0.15554, 0.00838, -0.15554, 4.67701, -7.17573, 0.00838, -7.17573,
     11.07561},
    {14.50559, 3.80226, -5.12103, 3.80226, 2.16638, -2.99774, -5.12103,
     -2.99774, 4.20621},
    {13.02204, 4.00163, -2.38372, 4.00163, 5.79404, -3.84611, -2.38372,
     -3.84611, 2.60729},
    {9.69976, 1.23534, -3.98748, 1.23534, 0.53911, -1.23540, -3.98748, -1.23540,
     3.03034},
    {5.21346, 4.51882, -5.24989, 4.51882, 6.27021, -5.00845, -5.24989, -5.00845,
     5.37572},
    {7.57664, 0.67053, -1.12262, 0.67053, 0.07524, -0.08028, -1.12262, -0.08028,
     0.18921},
    {7.32402, -0.29298, 0.42021, -0.29298, 0.01974, 0.00042, 0.42021, 0.00042,
     0.06112},
    {3.26976, 0.42787, -0.51985, 0.42787, 0.05967, -0.06402, -0.51985, -0.06402,
     0.08700},
}});

const std::vector<double> kAngularGradient = {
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

template <template <class> class Buffer>
void check(Basis basis, Kernel forward, Gradient backward) {
  const PeriodicEnvironment e(basis);
  const auto net = decreasing_values(e.nloc * e.ndescrpt, 10., 0.01);
  const auto adjoint = decreasing_values(9, 10., 1.);
  const Buffer<double> input(net), upstream(adjoint), derivatives(e.env_deriv),
      vectors(e.rij);
  const Buffer<int> indices(e.nlist);
  Buffer<double> output(9), atoms(e.nall * 9), gradient(net.size());
  forward(output.data(), atoms.data(), input.data(), derivatives.data(),
          vectors.data(), indices.data(), e.nloc, e.nall, e.nnei);
  backward(gradient.data(), upstream.data(), derivatives.data(), vectors.data(),
           indices.data(), e.nloc, e.nnei);
  const auto virial = read_output(output, 9);
  const auto grad = read_output(gradient, net.size());
  const bool angular = basis == Basis::Angular;
  expect_components(virial, angular ? kAngular : kRadial, 1e-5, 9);
  expect_components(read_output(atoms, e.nall * 9),
                    angular ? kAngularAtomic : kRadialAtomic, 1e-5, 9);
  expect_components(grad, gradient_reference(basis, kAngularGradient), 1e-5,
                    e.ndescrpt);
  const double work =
      std::inner_product(adjoint.begin(), adjoint.end(), virial.begin(), 0.);
  EXPECT_NEAR(work,
              std::inner_product(net.begin(), net.end(), grad.begin(), 0.),
              1e-10);
}

TEST(TestProdVirialA, cpu) {
  check<HostBuffer>(Basis::Angular, deepmd::prod_virial_a_cpu<double>,
                    deepmd::prod_virial_grad_a_cpu<double>);
}

TEST(TestProdVirialR, cpu) {
  check<HostBuffer>(Basis::Radial, deepmd::prod_virial_r_cpu<double>,
                    deepmd::prod_virial_grad_r_cpu<double>);
}

#if DEEPMD_USE_CUDA || DEEPMD_USE_ROCM
using deepmd_test::DeviceBuffer;

TEST(TestProdVirialA, gpu) {
  check<DeviceBuffer>(Basis::Angular, deepmd::prod_virial_a_gpu<double>,
                      deepmd::prod_virial_grad_a_gpu<double>);
}

TEST(TestProdVirialR, wide_gpu_rows) {
  const DeviceBuffer<double> grad(std::vector<double>(9, 1.));
  for (int width : {65535, 65536}) {
    std::vector<int> row(width, -1);
    row.back() = 1;
    const DeviceBuffer<int> neighbors(row);
    const DeviceBuffer<double> values(std::vector<double>(3 * width, 1.));
    DeviceBuffer<double> output(width);
    deepmd::prod_virial_grad_r_gpu(output.data(), grad.data(), values.data(),
                                   values.data(), neighbors.data(), 1, width);
    const auto result = read_output(output, width);
    EXPECT_EQ(result.front(), 0.);
    EXPECT_EQ(result.back(), 9.);
  }
}

TEST(TestProdVirialR, gpu) {
  check<DeviceBuffer>(Basis::Radial, deepmd::prod_virial_r_gpu<double>,
                      deepmd::prod_virial_grad_r_gpu<double>);
}

#endif

}  // namespace
