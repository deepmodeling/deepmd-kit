// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <cmath>
#include <numeric>
#include <vector>

#include "tabulate.h"
#include "tabulation_test.h"

namespace {

using deepmd_test::read_output;
using deepmd_test::Values;
#if DEEPMD_USE_CUDA || DEEPMD_USE_ROCM
using deepmd_test::DeviceValues;
#endif

constexpr double kStep = 1e-6;
constexpr double kTolerance = 1e-10;

const Values kInfo = {-1., 1., 2., 1., 1., -1.};
const Values kOffGridInfo = {-1., 1., 2.5, 1., 1., -1.};
const Values kTable = {
    10.0, 2.0, 3.0,  0.25, -0.5, 0.1, 20.0, -1.0, 0.5, -0.2, 0.25,  -0.05,
    30.0, 4.0, -2.0, 1.0,  0.1,  0.2, 40.0, -3.0, 1.0, 0.5,  -0.25, 0.05,
};

struct Endpoint {
  double x;
  double value;
  double slope;

  double tangent(double point) const { return value + slope * (point - x); }
};

// The upper radial and angular endpoints use rows 2 and 3 at offset 1.
// The partial radial interval stops halfway through row 3.
constexpr Endpoint kRadialLeft{-1., 10., 2.};
constexpr Endpoint kRadialRight{2., 33.3, 4.4};
constexpr Endpoint kAngularLeft{-2., 10., 2.};
constexpr Endpoint kAngularRight{2., 38.3, -0.25};
constexpr Endpoint kOffGridRight{2.5, 38.7984375, -1.734375};

template <class Function>
double central_diff(Function evaluate, double x) {
  return (evaluate(x + kStep) - evaluate(x - kStep)) / (2 * kStep);
}

template <class Forward, class Gradient>
void check_linear(Endpoint end,
                  double x,
                  Forward forward,
                  Gradient gradient,
                  double scale = 1.) {
  SCOPED_TRACE(x);
  const double slope = gradient(x);
  EXPECT_NEAR(forward(x), scale * end.tangent(x), kTolerance);
  EXPECT_NEAR(slope, scale * end.slope, kTolerance);
  if (x != end.x) {
    EXPECT_NEAR(central_diff(forward, x), slope, 1e-8);
    EXPECT_NEAR(central_diff(gradient, x), 0., 1e-10);
  }
}

template <class Projection>
void check_second(const Values& actual, Values dy, Projection projection) {
  ASSERT_EQ(actual.size(), dy.size());
  for (size_t i = 0; i < dy.size(); ++i) {
    auto projected = [&](double weight) {
      auto perturbed = dy;
      perturbed[i] = weight;
      return projection(perturbed);
    };
    EXPECT_NEAR(actual[i], central_diff(projected, dy[i]), 1e-8) << i;
  }
}

template <class Buffer, class Forward, class Grad, class GradGrad>
void check_se_a(Forward forward, Grad grad, GradGrad grad_grad) {
  constexpr double embedding = 0.75;
  const Values direction_x = {0.6};
  const Values direction_em = {0.2, -0.3, 0.4, -0.5};
  const Buffer table(kTable), em(Values{1., -0.25, 0.5, -0.75});
  const Buffer vx(direction_x), vem(direction_em), two(Values{embedding});
  const Buffer unit(Values{1., 0., 0., 0.});
  Buffer output(4), dx(1), dem(4), dtwo(1);

  for (bool embedded : {false, true}) {
    SCOPED_TRACE(embedded);
    const double* gate = embedded ? two.data() : nullptr;
    auto value = [&](double x) {
      const Buffer point(Values{x});
      forward(output.data(), table.data(), kInfo.data(), point.data(),
              em.data(), gate, 1, 1, 1, true, 4);
      return read_output(output, 4)[0];
    };
    auto backward = [&](double x, const Buffer& upstream) {
      const Buffer point(Values{x});
      grad(dx.data(), dem.data(), embedded ? dtwo.data() : nullptr,
           table.data(), kInfo.data(), point.data(), em.data(), gate,
           upstream.data(), 1, 1, 1, true, 4);
      return read_output(dx, 1)[0];
    };
    auto slope = [&](double x) { return backward(x, unit); };
    if (embedded) {
      constexpr double x = 2.25;
      check_linear(kRadialRight, x, value, slope, 1. + embedding);
      backward(x, unit);
      EXPECT_NEAR(read_output(dtwo, 1)[0], kRadialRight.tangent(x), kTolerance);
      continue;
    }
    check_linear(kRadialRight, 2., value, slope);
    for (const auto& end : {kRadialLeft, kRadialRight}) {
      const double x = end.x + (end.x < 0 ? -0.25 : 0.25);
      SCOPED_TRACE(x);
      check_linear(end, x, value, slope);
      const Buffer point(Values{x});
      grad_grad(output.data(), table.data(), kInfo.data(), point.data(),
                em.data(), nullptr, vx.data(), vem.data(), nullptr, 1, 1, 1,
                true, 4);
      const auto actual = read_output(output, 4);
      check_second(actual, {0.1, -0.2, 0.3, -0.4}, [&](const Values& dy) {
        const double grad_x = backward(x, Buffer(dy));
        const auto grad_em = read_output(dem, 4);
        return std::inner_product(grad_em.begin(), grad_em.end(),
                                  direction_em.begin(),
                                  grad_x * direction_x[0]);
      });
    }
  }
}

template <class Buffer, class Forward, class Grad, class GradGrad>
void check_se_r(Forward forward, Grad grad, GradGrad grad_grad) {
  const Values direction = {0.6};
  const Buffer table(kTable), vx(direction);
  Buffer output(1), dx(1);
  for (const auto& end : {kRadialLeft, kRadialRight, kOffGridRight}) {
    const auto& info = end.x == kOffGridRight.x ? kOffGridInfo : kInfo;
    auto value = [&](double x) {
      const Buffer point(Values{x});
      forward(output.data(), table.data(), info.data(), point.data(), 1, 1, 1);
      return read_output(output, 1)[0];
    };
    auto backward = [&](double x, const Values& dy) {
      const Buffer point(Values{x}), upstream(dy);
      grad(dx.data(), table.data(), info.data(), point.data(), upstream.data(),
           1, 1, 1);
      return read_output(dx, 1)[0];
    };
    auto slope = [&](double x) { return backward(x, {1.}); };
    const double x = end.x + (end.x < 0 ? -0.25 : 0.25);
    SCOPED_TRACE(x);
    check_linear(end, end.x, value, slope);
    check_linear(end, x, value, slope);
    const Buffer point(Values{x});
    grad_grad(output.data(), table.data(), info.data(), point.data(), vx.data(),
              1, 1, 1);
    check_second(read_output(output, 1), {0.1}, [&](const Values& dy) {
      return backward(x, dy) * direction[0];
    });
  }
}

template <class Buffer, class Forward, class Grad, class GradGrad>
void check_se_t(Forward forward, Grad grad, GradGrad grad_grad) {
  const Values direction_x = {0.6}, direction_weight = {-0.4};
  const Buffer table(kTable), vx(direction_x), vw(direction_weight);
  Buffer output(1), dx(1), dw(1);
  // Along the path (lookup, weight) = (x, x), the total derivative
  // of x*f(x) is the sum of the two partial derivatives.
  auto value = [&](double x) {
    const Buffer point(Values{x});
    forward(output.data(), table.data(), kInfo.data(), point.data(),
            point.data(), 1, 1, 1, 1);
    return read_output(output, 1)[0];
  };
  for (const auto& end : {kAngularLeft, kAngularRight}) {
    for (double x : {end.x, end.x + (end.x < 0 ? -0.25 : 0.25)}) {
      SCOPED_TRACE(x);
      const Buffer point(Values{x});
      auto backward = [&](const Values& dy) {
        const Buffer upstream(dy);
        grad(dx.data(), dw.data(), table.data(), kInfo.data(), point.data(),
             point.data(), upstream.data(), 1, 1, 1, 1);
      };
      backward({1.});
      const double grad_x = read_output(dx, 1)[0];
      const double grad_weight = read_output(dw, 1)[0];
      EXPECT_NEAR(value(x), x * end.tangent(x), kTolerance);
      EXPECT_NEAR(grad_x, x * end.slope, kTolerance);
      EXPECT_NEAR(grad_weight, end.tangent(x), kTolerance);
      EXPECT_NEAR(central_diff(value, x), grad_x + grad_weight, 1e-5);
      if (x != end.x) {
        grad_grad(output.data(), table.data(), kInfo.data(), point.data(),
                  point.data(), vx.data(), vw.data(), 1, 1, 1, 1);
        check_second(read_output(output, 1), {0.1}, [&](const Values& dy) {
          backward(dy);
          return read_output(dx, 1)[0] * direction_x[0] +
                 read_output(dw, 1)[0] * direction_weight[0];
        });
      }
    }
  }
}

template <class Buffer, class Forward, class Grad, class GradGrad>
void check_se_t_tebd(Forward forward, Grad grad, GradGrad grad_grad) {
  const Values direction = {0.6};
  const Buffer table(kTable), vx(direction);
  Buffer output(1), dx(1);
  auto value = [&](double x) {
    const Buffer point(Values{x});
    forward(output.data(), table.data(), kInfo.data(), point.data(), nullptr, 1,
            1, 1, 1);
    return read_output(output, 1)[0];
  };
  auto backward = [&](double x, const Values& dy) {
    const Buffer point(Values{x}), upstream(dy);
    grad(dx.data(), table.data(), kInfo.data(), point.data(), nullptr,
         upstream.data(), 1, 1, 1, 1);
    return read_output(dx, 1)[0];
  };
  auto slope = [&](double x) { return backward(x, {1.}); };
  for (const auto& end : {kAngularLeft, kAngularRight}) {
    const double x = end.x + (end.x < 0 ? -0.25 : 0.25);
    SCOPED_TRACE(x);
    check_linear(end, end.x, value, slope);
    check_linear(end, x, value, slope);
    const Buffer point(Values{x});
    grad_grad(output.data(), table.data(), kInfo.data(), point.data(), nullptr,
              vx.data(), 1, 1, 1, 1);
    check_second(read_output(output, 1), {0.1}, [&](const Values& dy) {
      return backward(x, dy) * direction[0];
    });
  }
}

TEST(TabulateExtrapolate, SeACpu) {
  check_se_a<Values>(deepmd::tabulate_fusion_se_a_cpu<double>,
                     deepmd::tabulate_fusion_se_a_grad_cpu<double>,
                     deepmd::tabulate_fusion_se_a_grad_grad_cpu<double>);
}

TEST(TabulateExtrapolate, SeRCpu) {
  check_se_r<Values>(deepmd::tabulate_fusion_se_r_cpu<double>,
                     deepmd::tabulate_fusion_se_r_grad_cpu<double>,
                     deepmd::tabulate_fusion_se_r_grad_grad_cpu<double>);
}

TEST(TabulateExtrapolate, SeTCpu) {
  check_se_t<Values>(deepmd::tabulate_fusion_se_t_cpu<double>,
                     deepmd::tabulate_fusion_se_t_grad_cpu<double>,
                     deepmd::tabulate_fusion_se_t_grad_grad_cpu<double>);
}

TEST(TabulateExtrapolate, SeTTebdCpu) {
  check_se_t_tebd<Values>(
      deepmd::tabulate_fusion_se_t_tebd_cpu<double>,
      deepmd::tabulate_fusion_se_t_tebd_grad_cpu<double>,
      deepmd::tabulate_fusion_se_t_tebd_grad_grad_cpu<double>);
}

TEST(TabulateExtrapolate, SegmentBoundaryAndAdmissionCpu) {
  // In float32, nextafter(lo, -end) and nextafter(hi, lo) round
  // (x - origin) / stride up to the segment count. Each must stay in its own
  // segment rather than jumping to the adjacent segment's knot origin.
  const float fine = 0.3f, coarse = 0.6f, lo = -fine, hi = fine;
  const float end = hi + coarse;
  const std::vector<float> info = {lo, hi, end, fine, coarse, -1.0f};
  const std::vector<float> table = {
      10.0f, 2.0f, 0.0f, 0.0f, 0.0f, 0.0f, 20.0f, -1.0f, 0.0f, 0.0f, 0.0f, 0.0f,
      30.0f, 4.0f, 0.0f, 0.0f, 0.0f, 0.0f, 40.0f, -3.0f, 0.0f, 0.0f, 0.0f, 0.0f,
  };
  const float x_lo = std::nextafter(lo, -end);
  const float x_hi = std::nextafter(hi, lo);
  const float dy[2] = {1.0f, 1.0f};
  const float angular_x[2] = {x_lo, x_hi};
  float out[2] = {}, dx[2] = {};
  deepmd::tabulate_fusion_se_t_tebd_cpu<float>(out, table.data(), info.data(),
                                               angular_x, nullptr, 2, 1, 1, 1);
  deepmd::tabulate_fusion_se_t_tebd_grad_cpu<float>(
      dx, table.data(), info.data(), angular_x, nullptr, dy, 2, 1, 1, 1);
  EXPECT_NEAR(out[0], 10.0f + 2.0f * (x_lo + end), 1e-5f);
  EXPECT_NEAR(dx[0], 2.0f, 1e-5f);
  EXPECT_NEAR(out[1], 30.0f + 4.0f * (x_hi - 0.0f), 1e-5f);
  EXPECT_NEAR(dx[1], 4.0f, 1e-5f);

  float radial_out = 0.0f, radial_dx = 0.0f;
  deepmd::tabulate_fusion_se_r_cpu<float>(&radial_out, table.data(),
                                          info.data(), &x_hi, 1, 1, 1);
  deepmd::tabulate_fusion_se_r_grad_cpu<float>(&radial_dx, table.data(),
                                               info.data(), &x_hi, dy, 1, 1, 1);
  EXPECT_NEAR(radial_out, 20.0f - 1.0f * (x_hi - 0.0f), 1e-5f);
  EXPECT_NEAR(radial_dx, -1.0f, 1e-5f);
}

template <class Radial, class Angular>
void check_invalid_layouts(Radial radial, Angular angular) {
  // Invalid layouts must be rejected before any coefficient or data access.
  const std::vector<double> bad_infos[] = {
      {0.0, 0.5, 2.0, 1.0, 1.0, -1.0},  // lower < upper with zero fine rows
      {0.0, 1.0, 2.0, 0.0, 1.0, -1.0},  // non-positive fine stride
      {2.0, 1.0, 2.0, 0.5, 1.0, -1.0},  // inverted bounds
      {0.0, 1.0, 1.0, 2.0, 1.0, -1.0},  // fine-only with zero fine rows
  };
  for (const auto& bad : bad_infos) {
    EXPECT_THROW(radial(nullptr, nullptr, bad.data(), nullptr, 0, 0, 1),
                 deepmd::deepmd_exception);
  }
  const std::vector<double> bad_angular = {-0.5, 0.5, 1.0, 0.5, 1.0, -1.0};
  EXPECT_THROW(angular(nullptr, nullptr, bad_angular.data(), nullptr, nullptr,
                       0, 0, 0, 1),
               deepmd::deepmd_exception);
  const std::vector<double> wide_info = {0.0, 1e6, 2e6, 1.0, 1.0, -1.0};
  EXPECT_THROW(radial(nullptr, nullptr, wide_info.data(), nullptr, 0, 0, 1000),
               deepmd::deepmd_exception);
}

TEST(TabulateExtrapolate, InvalidLayoutsCpu) {
  check_invalid_layouts(deepmd::tabulate_fusion_se_r_cpu<double>,
                        deepmd::tabulate_fusion_se_t_cpu<double>);
}

#if DEEPMD_USE_CUDA || DEEPMD_USE_ROCM
TEST(TabulateExtrapolate, InvalidLayoutsGpu) {
  check_invalid_layouts(deepmd::tabulate_fusion_se_r_gpu<double>,
                        deepmd::tabulate_fusion_se_t_gpu<double>);
}

TEST(TabulateExtrapolate, SeAGpu) {
  check_se_a<DeviceValues>(deepmd::tabulate_fusion_se_a_gpu<double>,
                           deepmd::tabulate_fusion_se_a_grad_gpu<double>,
                           deepmd::tabulate_fusion_se_a_grad_grad_gpu<double>);
}

TEST(TabulateExtrapolate, SeRGpu) {
  check_se_r<DeviceValues>(deepmd::tabulate_fusion_se_r_gpu<double>,
                           deepmd::tabulate_fusion_se_r_grad_gpu<double>,
                           deepmd::tabulate_fusion_se_r_grad_grad_gpu<double>);
}

TEST(TabulateExtrapolate, SeTGpu) {
  check_se_t<DeviceValues>(deepmd::tabulate_fusion_se_t_gpu<double>,
                           deepmd::tabulate_fusion_se_t_grad_gpu<double>,
                           deepmd::tabulate_fusion_se_t_grad_grad_gpu<double>);
}

TEST(TabulateExtrapolate, SeTTebdGpu) {
  check_se_t_tebd<DeviceValues>(
      deepmd::tabulate_fusion_se_t_tebd_gpu<double>,
      deepmd::tabulate_fusion_se_t_tebd_grad_gpu<double>,
      deepmd::tabulate_fusion_se_t_tebd_grad_grad_gpu<double>);
}
#endif

}  // namespace
