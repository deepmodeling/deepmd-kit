// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <cfenv>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

#include "errors.h"
#include "periodic_environment.h"
#include "soft_min_switch.h"
#include "soft_min_switch_force.h"
#include "soft_min_switch_force_grad.h"
#include "soft_min_switch_virial.h"
#include "soft_min_switch_virial_grad.h"

namespace {

using deepmd_test::decreasing_values;
using deepmd_test::expect_components;

struct SwitchInput {
  deepmd_test::PeriodicEnvironment environment{deepmd_test::Basis::Angular};
  std::vector<double> derivative;
  std::vector<double> values;

  SwitchInput()
      : derivative(environment.rij.size()),
        values(evaluate(environment.rij, derivative)) {}

  std::vector<double> evaluate(const std::vector<double>& rij,
                               std::vector<double>& gradient) const {
    const auto& e = environment;
    std::vector<double> result(e.nloc);
    deepmd::soft_min_switch_cpu(result.data(), gradient.data(), rij.data(),
                                e.nlist.data(), e.nloc, e.nnei, 0.5, 0.8, 1.5);
    return result;
  }
};

TEST(TestSoftMinSwitch, invalid_distances) {
  const auto evaluate = [](double alpha, double rmin, double rmax) {
    const int neighbor = 1;
    const double rij[] = {1., 0., 0.};
    double value, derivative[3];
    deepmd::soft_min_switch_cpu(&value, derivative, rij, &neighbor, 1, 1, alpha,
                                rmin, rmax);
  };
  const auto inf = std::numeric_limits<double>::infinity();
  for (double alpha :
       {0., -1., inf, std::numeric_limits<double>::quiet_NaN()}) {
    EXPECT_THROW(evaluate(alpha, 0., 1.), deepmd::deepmd_exception);
  }
  EXPECT_THROW(evaluate(0.5, -1., 1.), deepmd::deepmd_exception);
  EXPECT_THROW(evaluate(0.5, 1., 1.), deepmd::deepmd_exception);
  EXPECT_THROW(evaluate(0.5, 2., 1.), deepmd::deepmd_exception);
  EXPECT_THROW(evaluate(0.5, 0., inf), deepmd::deepmd_exception);
}

TEST(TestSoftMinSwitch, values_and_displacement_derivatives) {
  const SwitchInput input;
  const auto& e = input.environment;
  std::vector<double> scratch(e.rij.size());
  expect_components(input.values,
                    {0.84693, 0.57040, 0.41834, 0.89258, 0.63482, 0.60391});

  constexpr double step = 1e-5;
  for (size_t i = 0; i < e.rij.size(); ++i) {
    if (e.nlist[i / 3] < 0) {
      continue;
    }
    const int center = i / (3 * e.nnei);
    auto displaced = e.rij;
    displaced[i] += step;
    const double plus = input.evaluate(displaced, scratch)[center];
    displaced[i] = e.rij[i] - step;
    const double minus = input.evaluate(displaced, scratch)[center];
    EXPECT_LT(std::abs((plus - minus) / (2 * step) - input.derivative[i]), 1e-5)
        << "displacement component " << i;
  }
}

template <typename T>
void check_switch_rows(T alpha, T half_width = 1) {
  SCOPED_TRACE(::testing::Message()
               << "alpha=" << alpha << ", half_width=" << half_width);
  const int nlist[] = {-1, 2, 1};
  const T rij[] = {0, 0, 0, 3, 0, 0, 0, 0, 0};
  T values[] = {7, 7, 7};
  std::vector<T> derivatives(9, 7);

  std::feclearexcept(FE_ALL_EXCEPT);
  deepmd::soft_min_switch_cpu(values, derivatives.data(), rij, nlist, 3, 1,
                              alpha, 3 - half_width, 3 + half_width);
  EXPECT_EQ(std::fetestexcept(FE_INVALID | FE_DIVBYZERO), 0);

  // A single neighbor fixes the mean even when exp(-r / alpha) underflows.
  // The quintic has slope -15/8 at the midpoint of the unit interval.
  EXPECT_EQ(values[0], 0);
  EXPECT_EQ(values[1], 0.5);
  EXPECT_EQ(values[2], 1);
  for (size_t i = 0; i < derivatives.size(); ++i) {
    EXPECT_EQ(derivatives[i], i == 3 ? -15 / (16 * half_width) : 0)
        << "displacement component " << i;
  }
}

template <typename T>
void check_two_neighbor_edge_cases() {
  const int nlist[] = {1, 2};
  T value = 7;
  std::vector<T> deriv(6, 7);

  // Equal distances under small alpha split the midpoint slope equally.
  const T equal_rij[] = {3, 0, 0, 0, 3, 0};
  std::feclearexcept(FE_ALL_EXCEPT);
  deepmd::soft_min_switch_cpu(&value, deriv.data(), equal_rij, nlist, 1, 2,
                              T(0.001), T(2), T(4));
  EXPECT_EQ(std::fetestexcept(FE_INVALID | FE_DIVBYZERO), 0);
  EXPECT_EQ(value, T(0.5));
  EXPECT_EQ(deriv[0], T(-15) / T(32));
  EXPECT_EQ(deriv[4], T(-15) / T(32));
  EXPECT_EQ(deriv[1], 0);
  EXPECT_EQ(deriv[2], 0);
  EXPECT_EQ(deriv[3], 0);
  EXPECT_EQ(deriv[5], 0);

  // A 1-ULP gap with alpha equal to that gap tests uncancelled (mean_u - u_j).
  const T near_r = std::nextafter(T(3), T(4));
  const T ulp_alpha = near_r - T(3);
  const T near_rij[] = {3, 0, 0, 0, near_r, 0};
  std::feclearexcept(FE_ALL_EXCEPT);
  deepmd::soft_min_switch_cpu(&value, deriv.data(), near_rij, nlist, 1, 2,
                              ulp_alpha, T(2), T(4));
  EXPECT_EQ(std::fetestexcept(FE_INVALID | FE_DIVBYZERO), 0);
  EXPECT_EQ(value, T(0.5));
  const double e_inv = std::exp(-1.0);
  const double denom = (1.0 + e_inv) * (1.0 + e_inv);
  const double expected_d0 = -0.9375 * (1.0 + 2.0 * e_inv) / denom;
  const double expected_d1 = -0.9375 * (e_inv * e_inv) / denom;
  const double tol = static_cast<double>(std::numeric_limits<T>::epsilon()) * 8;
  EXPECT_NEAR(static_cast<double>(deriv[0]), expected_d0, tol);
  EXPECT_NEAR(static_cast<double>(deriv[4]), expected_d1, tol);

  // A distant second neighbor with minimum positive alpha overflows delta/alpha
  // while exp(-delta/alpha) underflows to zero; no invalid exception may occur.
  const T far_rij[] = {3, 0, 0, 0, 10, 0};
  std::feclearexcept(FE_ALL_EXCEPT);
  deepmd::soft_min_switch_cpu(&value, deriv.data(), far_rij, nlist, 1, 2,
                              std::numeric_limits<T>::min(), T(2), T(4));
  EXPECT_EQ(std::fetestexcept(FE_INVALID | FE_DIVBYZERO), 0);
  EXPECT_EQ(value, T(0.5));
  EXPECT_EQ(deriv[0], T(-15) / T(16));
  for (size_t i = 1; i < deriv.size(); ++i) {
    EXPECT_EQ(deriv[i], 0) << "displacement component " << i;
  }
}

TEST(TestSoftMinSwitch, empty_single_and_coincident_neighbors) {
  check_switch_rows(0.05f);
  check_switch_rows(0.01f);
  check_switch_rows(0.005);
  check_switch_rows(0.001);
  check_switch_rows(0.1, 0x1p-26);
  check_two_neighbor_edge_cases<float>();
  check_two_neighbor_edge_cases<double>();

  // A coincident neighbor paired with a finite neighbor inside (rmin, rmax)
  // keeps zero displacement derivative at r = 0 while preserving the finite
  // neighbor's FP64 value and derivative.
  const int nlist[] = {1, 2};
  const double rij[] = {0, 0, 0, 0, 1, 0};
  double value = 7;
  std::vector<double> deriv(6, 7);
  std::feclearexcept(FE_ALL_EXCEPT);
  deepmd::soft_min_switch_cpu(&value, deriv.data(), rij, nlist, 1, 2, 1.0, 0.2,
                              0.5);
  EXPECT_EQ(std::fetestexcept(FE_INVALID | FE_DIVBYZERO), 0);
  const double e_inv = std::exp(-1.0);
  const double mean_r = e_inv / (1.0 + e_inv);
  const double u = (mean_r - 0.2) / 0.3;
  const double one_minus_u = 1.0 - u;
  const double expected_value =
      one_minus_u * one_minus_u * one_minus_u * (1.0 + 3.0 * u + 6.0 * u * u);
  const double expected_slope = -30.0 * u * u * one_minus_u * one_minus_u / 0.3;
  const double expected_d1 =
      expected_slope * (e_inv * e_inv) / ((1.0 + e_inv) * (1.0 + e_inv));
  EXPECT_NEAR(value, expected_value, 1e-12);
  EXPECT_EQ(deriv[0], 0.0);
  EXPECT_EQ(deriv[1], 0.0);
  EXPECT_EQ(deriv[2], 0.0);
  EXPECT_EQ(deriv[3], 0.0);
  EXPECT_NEAR(deriv[4], expected_d1, 1e-12);
  EXPECT_EQ(deriv[5], 0.0);

  // Near-rmax FP32 evaluation preserves small positive switch and negative
  // slope.
  const int one_nlist[] = {1};
  const float near_rmax_rij[] = {std::nextafter(1.f, 0.f), 0.f, 0.f};
  float near_val = 0.f;
  float near_deriv[3] = {0.f, 0.f, 0.f};
  deepmd::soft_min_switch_cpu(&near_val, near_deriv, near_rmax_rij, one_nlist,
                              1, 1, 0.5f, 0.f, 1.f);
  EXPECT_GT(near_val, 0.f);
  EXPECT_LT(near_val, 1e-18f);
  EXPECT_LT(near_deriv[0], 0.f);

  // Non-finite neighbor displacements propagate NaN instead of zeroing out.
  const double nan_rij[] = {
      3.0, 0.0, 0.0, std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0};
  value = 0.0;
  std::fill(deriv.begin(), deriv.end(), 0.0);
  deepmd::soft_min_switch_cpu(&value, deriv.data(), nan_rij, nlist, 1, 2, 0.5,
                              2.0, 4.0);
  EXPECT_TRUE(std::isnan(value));
  EXPECT_TRUE(std::isnan(deriv[0]));
}

TEST(TestSoftMinSwitchForce, cpu) {
  const auto expected_force = deepmd_test::atomic_reference<3>({{
      {2.24044, -1.75363, -1.50088},
      {-2.54065, 1.08035, 1.93630},
      {1.12909, 1.64972, -1.10112},
      {-2.07854, 0.69062, -1.29217},
      {0.14032, -1.16008, 1.86286},
      {1.71311, 0.49339, -0.59049},
      {-0.88441, -1.66176, 1.09480},
      {-0.01957, -0.01188, 0.02612},
      {0.36743, 0.67600, -0.43959},
      {-0.03250, -0.00298, 0.00469},
      {-0.02791, 0.00109, -0.00167},
      {-0.00681, -0.00083, 0.00115},
  }});

  const SwitchInput input;
  const auto& e = input.environment;
  const auto incoming = decreasing_values(e.nloc, 1., 0.1);
  std::vector<double> force(e.nall * 3);
  deepmd::soft_min_switch_force_cpu(force.data(), incoming.data(),
                                    input.derivative.data(), e.nlist.data(),
                                    e.nloc, e.nall, e.nnei);
  expect_components(force, expected_force, 1e-5, 3);
}

TEST(TestSoftMinSwitchForceGrad, periodic_self_image) {
  const float upstream[] = {1e8f, 1.f, 0.f}, derivative[] = {1.f, 1.f, 0.f};
  const int image = 1;
  float self;
  deepmd::soft_min_switch_force_grad_cpu(&self, upstream, derivative, &image, 1,
                                         1);
  EXPECT_EQ(self, 0.f);
}

TEST(TestSoftMinSwitchVirial, cpu) {
  const std::vector<double> expected_virial = {
      3.06079,  0.53537,  -2.41160, 0.53537, 2.78437,
      -1.61110, -2.41160, -1.61110, 3.49276,
  };
  const auto expected_atom_virial = deepmd_test::atomic_reference<9>({{
      {1.35376, -0.56712, -1.02447, -0.56712, 0.23758, 0.42917, -1.02447,
       0.42917, 0.77527},
      {0.54989, -0.23036, -0.41613, -0.23036, 0.09650, 0.17433, -0.41613,
       0.17433, 0.31491},
      {-0.19229, 0.02835, -0.02453, 0.02835, -0.00576, 0.00594, -0.02453,
       0.00594, -0.00660},
      {0.87609, 0.15772, -0.10844, 0.15772, 0.43891, -0.68116, -0.10844,
       -0.68116, 1.06620},
      {-0.07197, 0.02107, -0.01394, 0.02107, 0.17539, -0.28148, -0.01394,
       -0.28148, 0.45073},
      {0.41749, 0.14761, -0.17569, 0.14761, 0.06082, -0.08056, -0.17569,
       -0.08056, 0.10804},
      {0.25593, 0.69163, -0.46058, 0.69163, 1.26326, -0.83076, -0.46058,
       -0.83076, 0.54550},
      {-0.01118, 0.01474, -0.02646, 0.01474, 0.00500, -0.01216, -0.02646,
       -0.01216, 0.02792},
      {0.14854, 0.28167, -0.17934, 0.28167, 0.51470, -0.33630, -0.17934,
       -0.33630, 0.21579},
      {-0.12311, -0.01078, 0.01838, -0.01078, -0.00120, 0.00130, 0.01838,
       0.00130, -0.00312},
      {-0.11042, 0.00462, -0.00589, 0.00462, -0.00032, -0.00002, -0.00589,
       -0.00002, -0.00089},
      {-0.03191, -0.00379, 0.00549, -0.00379, -0.00050, 0.00060, 0.00549,
       0.00060, -0.00100},
  }});

  const SwitchInput input;
  const auto& e = input.environment;
  const auto incoming = decreasing_values(e.nloc, 1., 0.1);
  std::vector<double> virial(9);
  std::vector<double> atom_virial(e.nall * 9);
  deepmd::soft_min_switch_virial_cpu(virial.data(), atom_virial.data(),
                                     incoming.data(), input.derivative.data(),
                                     e.rij.data(), e.nlist.data(), e.nloc,
                                     e.nall, e.nnei);
  expect_components(virial, expected_virial, 1e-5, 9);
  expect_components(atom_virial, expected_atom_virial, 1e-5, 9);
}

TEST(TestSoftMinSwitch, force_and_virial_adjoints) {
  const SwitchInput input;
  const auto& e = input.environment;
  auto weight = decreasing_values(e.nloc * 3, 2., 0.1);
  for (double& value : weight) {
    value *= value;
  }
  const auto tensor = decreasing_values(9, 1., 0.1);
  std::vector<double> df(e.nloc), dv(e.nloc);
  deepmd::soft_min_switch_force_grad_cpu(df.data(), weight.data(),
                                         input.derivative.data(),
                                         e.nlist.data(), e.nloc, e.nnei);
  deepmd::soft_min_switch_virial_grad_cpu(dv.data(), tensor.data(),
                                          input.derivative.data(), e.rij.data(),
                                          e.nlist.data(), e.nloc, e.nnei);

  // Each basis vector gives one exact column of both linear maps.
  std::vector<double> basis(e.nloc), force(e.nall * 3), virial(9),
      sites(e.nall * 9);
  for (int i = 0; i < e.nloc; ++i) {
    basis[i] = 1.;
    deepmd::soft_min_switch_force_cpu(force.data(), basis.data(),
                                      input.derivative.data(), e.nlist.data(),
                                      e.nloc, e.nall, e.nnei);
    deepmd::soft_min_switch_virial_cpu(
        virial.data(), sites.data(), basis.data(), input.derivative.data(),
        e.rij.data(), e.nlist.data(), e.nloc, e.nall, e.nnei);
    basis[i] = 0.;
    double work = 0.;
    for (int j = 0; j < e.nall; ++j) {
      const int owner = deepmd_test::two_cells.expected_owners[j];
      for (int d = 0; d < 3; ++d) {
        work += force[3 * j + d] * weight[3 * owner + d];
      }
    }
    EXPECT_NEAR(df[i], work, 1e-12);
    EXPECT_NEAR(
        dv[i],
        std::inner_product(virial.begin(), virial.end(), tensor.begin(), 0.),
        1e-12);
  }
}

}  // namespace
