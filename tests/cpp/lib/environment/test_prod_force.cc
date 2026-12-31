// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <numeric>
#include <vector>

#include "device_buffer.h"
#include "periodic_environment.h"
#include "prod_force.h"
#include "prod_force_grad.h"

namespace {

using deepmd_test::Basis;
using deepmd_test::decreasing_values;
using deepmd_test::expect_components;
using deepmd_test::gradient_reference;
using deepmd_test::HostBuffer;
using deepmd_test::opposite_frames;
using deepmd_test::PeriodicEnvironment;
using deepmd_test::read_output;

constexpr int kFrames = 2;
using Gradient = decltype(&deepmd::prod_force_grad_r_cpu<double>);
using Kernel = decltype(&deepmd::prod_force_r_cpu<double>);

const auto kAngular = deepmd_test::atomic_reference<3>({{
    {9.44498, -13.86254, 10.52884},
    {-19.42688, 8.09273, 19.64478},
    {4.81771, 11.39255, 12.38830},
    {-16.65832, 6.65153, -10.15585},
    {1.16660, -14.43259, 22.97076},
    {22.86479, 7.42726, -11.41943},
    {-7.67893, -7.23287, -11.33442},
    {-4.51184, -3.80588, -2.44935},
    {1.16217, 6.16192, -28.79094},
    {3.81076, -0.01986, -1.01629},
    {3.65869, -0.49195, -0.07437},
    {1.35028, 0.11969, -0.29201},
}});

const auto kRadial = deepmd_test::atomic_reference<3>({{
    {8.47974, -14.40744, -6.87937},
    {-20.21879, 5.47417, 14.86084},
    {-0.70576, 9.63198, -8.41144},
    {-17.41399, 6.52118, -13.13187},
    {2.88846, -16.66137, 25.88393},
    {26.73044, 9.31580, -12.21548},
    {-7.12901, -7.68483, 4.98461},
    {-4.37014, -1.12277, 2.89025},
    {7.16157, 8.72191, -7.70101},
    {2.00363, 0.18561, -0.28694},
    {1.86052, -0.06905, 0.11829},
    {0.71335, 0.09481, -0.11182},
}});

const std::vector<double> kAngularGradient = {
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

template <template <class> class Buffer>
void check(Basis basis, Kernel forward, Gradient backward) {
  const PeriodicEnvironment e(basis);
  const auto net =
      opposite_frames(decreasing_values(e.nloc * e.ndescrpt, 10., 0.01));
  const auto adjoint = opposite_frames(decreasing_values(e.nloc * 3, 10., 0.1));
  // The last slot in the second frame connects its final atom to atom
  // zero. Its only nonzero derivative acts along z.
  auto values = e.env_deriv;
  auto neighbors = e.nlist;
  values.resize(kFrames * values.size());
  neighbors.resize(kFrames * neighbors.size(), -1);
  values.back() = 0.5;
  neighbors.back() = 0;
  const Buffer<double> input(net), upstream(adjoint), derivatives(values);
  const Buffer<int> indices(neighbors);
  Buffer<double> output(kFrames * e.nall * 3), gradient(net.size());
  forward(output.data(), input.data(), derivatives.data(), indices.data(),
          e.nloc, e.nall, e.nnei, kFrames);
  backward(gradient.data(), upstream.data(), derivatives.data(), indices.data(),
           e.nloc, e.nnei, kFrames);
  const auto force = read_output(output, kFrames * e.nall * 3);
  const auto grad = read_output(gradient, net.size());
  auto expected = basis == Basis::Angular ? kAngular : kRadial;
  expected.resize(force.size());
  expected[3 * (e.nall + e.nloc) - 1] = -0.5 * net.back();
  expected[3 * e.nall + 2] = 0.5 * net.back();
  auto expected_grad = gradient_reference(basis, kAngularGradient);
  expected_grad.resize(grad.size());
  expected_grad.back() = 0.5 * (adjoint[3 * e.nloc + 2] - adjoint.back());
  expect_components(force, expected, 1e-5, 3);
  expect_components(grad, expected_grad, 1e-5, e.ndescrpt);

  // The adjoint receives local atoms. Contract each image with its owner's
  // gradient, including the second frame's independent sign change.
  double work = 0.;
  for (int f = 0; f < kFrames; ++f) {
    for (int j = 0; j < e.nall; ++j) {
      const int owner = deepmd_test::two_cells.expected_owners[j];
      for (int d = 0; d < 3; ++d) {
        work += force[(f * e.nall + j) * 3 + d] *
                adjoint[(f * e.nloc + owner) * 3 + d];
      }
    }
  }
  EXPECT_NEAR(work,
              std::inner_product(net.begin(), net.end(), grad.begin(), 0.),
              1e-10);

  // A self image cancels exactly, even at disparate component scales.
  const Buffer<double> large(std::vector<double>{1e16, 1., 0.});
  const Buffer<double> unit(std::vector<double>(3 * e.ndescrpt / e.nnei, 1.));
  const Buffer<int> image(std::vector<int>{1});
  backward(gradient.data(), large.data(), unit.data(), image.data(), 1, 1, 1);
  EXPECT_EQ(read_output(gradient, 1)[0], 0.);
}

TEST(TestProdForceA, cpu) {
  check<HostBuffer>(Basis::Angular, deepmd::prod_force_a_cpu<double>,
                    deepmd::prod_force_grad_a_cpu<double>);
}

TEST(TestProdForceR, cpu) {
  check<HostBuffer>(Basis::Radial, deepmd::prod_force_r_cpu<double>,
                    deepmd::prod_force_grad_r_cpu<double>);
}

#if DEEPMD_USE_CUDA || DEEPMD_USE_ROCM
using deepmd_test::DeviceBuffer;

TEST(TestProdForceA, gpu) {
  check<DeviceBuffer>(Basis::Angular, deepmd::prod_force_a_gpu<double>,
                      deepmd::prod_force_grad_a_gpu<double>);
}

TEST(TestProdForceR, gpu) {
  check<DeviceBuffer>(Basis::Radial, deepmd::prod_force_r_gpu<double>,
                      deepmd::prod_force_grad_r_gpu<double>);
}

#endif

}  // namespace
