// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <vector>

#include "device_buffer.h"
#include "gelu.h"

namespace {

// The logistic form of the tanh approximation supplies a scalar reference
// without sharing the kernel's first or second derivative formulas.
long double value(long double x) {
  const long double factor = 2 * std::sqrt(2 / std::acos(-1.L));
  return x / (1 + std::exp(-factor * x * (1 + 0.044715L * x * x)));
}

template <class T,
          template <class> class Buffer,
          class Forward,
          class Grad,
          class GradGrad>
void check(Forward forward, Grad grad, GradGrad grad_grad) {
  const std::vector<T> x = {-8,      -3,  -1, -0.5, -0x1p-12, 0,
                            0x1p-12, 0.5, 1,  3,    8};
  const int n = x.size();
  std::vector<T> dy(n), dy2(n);
  for (int i = 0; i < n; ++i) {
    dy[i] = (i % 2 ? -1 : 1) * (i + 1) / T{16};
    dy2[i] = (2 * i - 9) / T{16};
  }
  const Buffer<T> input(x), first(dy), second(dy2);
  Buffer<T> output(n);
  forward(output.data(), input.data(), n);
  const auto y = deepmd_test::read_output(output, n);
  grad(output.data(), input.data(), first.data(), n);
  const auto gradient = deepmd_test::read_output(output, n);
  grad_grad(output.data(), input.data(), first.data(), second.data(), n);
  const auto curvature = deepmd_test::read_output(output, n);

  // Five-point centered differences have fourth-order truncation error.
  constexpr long double h = 0x1p-9L;
  constexpr double eps = std::numeric_limits<T>::epsilon();
  for (int i = 0; i < n; ++i) {
    SCOPED_TRACE(x[i]);
    const long double p = x[i];
    const auto a = value(p - 2 * h), b = value(p - h), c = value(p);
    const auto d = value(p + h), e = value(p + 2 * h);
    const auto slope = (a - 8 * b + 8 * d - e) / (12 * h);
    const auto curve = (-a + 16 * b - 30 * c + 16 * d - e) / (12 * h * h);
    EXPECT_NEAR(y[i], c, 8 * eps);
    EXPECT_NEAR(gradient[i], dy[i] * slope, 8 * eps + 1e-10);
    EXPECT_NEAR(curvature[i], dy[i] * dy2[i] * curve, 16 * eps + 1e-8);
  }
}

template <class T>
class TestGelu : public ::testing::Test {};
using Precisions = ::testing::Types<float, double>;
TYPED_TEST_SUITE(TestGelu, Precisions);

TYPED_TEST(TestGelu, cpu) {
  check<TypeParam, deepmd_test::HostBuffer>(
      deepmd::gelu_cpu<TypeParam>, deepmd::gelu_grad_cpu<TypeParam>,
      deepmd::gelu_grad_grad_cpu<TypeParam>);
}

#if DEEPMD_USE_CUDA || DEEPMD_USE_ROCM
TYPED_TEST(TestGelu, gpu) {
  check<TypeParam, deepmd_test::DeviceBuffer>(
      deepmd::gelu_gpu<TypeParam>, deepmd::gelu_grad_gpu<TypeParam>,
      deepmd::gelu_grad_grad_gpu<TypeParam>);
}
#endif

}  // namespace
