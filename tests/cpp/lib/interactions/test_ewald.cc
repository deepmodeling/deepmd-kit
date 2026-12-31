// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <utility>
#include <vector>

#include "components.h"
#include "energy_derivatives.h"
#include "errors.h"
#include "ewald.h"
#include "periodic_neighbors.h"

TEST(TestEwald, cpu) {
  const auto& coord = deepmd_test::deeppot_coord();
  const auto& boxt = deepmd_test::deeppot_box();
  const std::vector<double> charge = {-2, 1, 1, -2, 1, 1};
  deepmd::EwaldParameters<double> eparam;
  double expected_e = 4.7215808340392229e+00;
  std::vector<double> expected_f = {
      -5.4937025715874448e+00, 5.6659817006308417e+00,  3.8059426028301313e-01,
      2.5210962791915938e+00,  -2.6383552457553545e+00, -4.8998411247787405e-01,
      2.7390037416771147e+00,  -3.2890571945143514e+00, 3.8057620258450320e-01,
      6.7561832843578351e+00,  -1.3707287681111919e+00, 2.7733203842981604e+00,
      -3.3297964389679557e+00, 1.0404967238120841e+00,  -1.8035649784287722e+00,
      -3.1927842946711418e+00, 5.9166278393797123e-01,  -1.2409417562590299e+00,
  };
  std::vector<double> expected_v = {
      6.5088081157418898e-01,  1.9076542856278367e+00, -9.8010077026955389e-01,
      1.9076542856278367e+00,  1.3101841366497322e+00, 1.9794445391572657e-01,
      -9.8010077026955389e-01, 1.9794445391572657e-01, 1.9232614011636004e+00};

  double ener;
  std::vector<double> force, virial;
  deepmd::Region<double> region;
  init_region_cpu(region, boxt.data());
  ewald_recp(ener, force, virial, coord, charge, region, eparam);
  EXPECT_LT(fabs(ener - expected_e), 1e-10);
  deepmd_test::expect_components(force, expected_f, 1e-10, 3);
  deepmd_test::expect_components(virial, expected_v, 1e-10, 9);

  auto positions = coord;
  auto charges = charge;
  ewald_recp(ener, positions, charges, positions, charges, region, eparam);
  EXPECT_NEAR(ener, expected_e, 1e-10);
  deepmd_test::expect_components(positions, expected_f, 1e-10, 3);
  deepmd_test::expect_components(charges, expected_v, 1e-10, 9);
}

template <class T>
class TestEwaldDerivatives : public ::testing::Test {};

using EwaldTypes = testing::Types<double, float>;
TYPED_TEST_SUITE(TestEwaldDerivatives, EwaldTypes);

TYPED_TEST(TestEwaldDerivatives, force_and_virial_match_energy_derivatives) {
  using T = TypeParam;
  using namespace deepmd_test;
  const std::vector<T> coord(deeppot_coord().begin(), deeppot_coord().end());
  const std::vector<T> charge = {-2, 1, 1, -2, 1, 1};
  std::vector<T> box(deeppot_box().begin(), deeppot_box().end());
  deepmd::EwaldParameters<T> parameters;
  parameters.beta = 0.4;
  const auto evaluate = [&](const auto& xyz, const auto& cell, auto& force,
                            auto& virial) {
    deepmd::Region<T> region;
    init_region_cpu(region, cell.data());
    T energy;
    ewald_recp(energy, force, virial, xyz, charge, region, parameters);
    return energy;
  };
  check_derivatives(coord, box, evaluate);
  const std::pair<int, double> strains[] = {{1, -0.2}, {2, 0.5},  {4, 0.2},
                                            {3, -0.3}, {6, -0.7}, {7, 0.6}};
  for (const auto& [component, change] : strains) {
    SCOPED_TRACE(component);
    box[component] += change;
    check_derivatives(coord, box, evaluate);
  }
}

TEST(TestEwald, single_precision_periodic_translation) {
  const float box[] = {13, 0, 0, 0, 13, 0, 0, 0, 13};
  deepmd::Region<float> region;
  deepmd::init_region_cpu(region, box);
  std::vector<float> x = {1.25f, 2.5f, 3.75f, 4.f, 5.f, 6.f};
  float energy, shifted;
  std::vector<float> force, virial, translated_force, translated_virial;
  deepmd::ewald_recp(energy, force, virial, x, {1, -1}, region, {});
  for (int d = 0; d < 3; ++d) {
    x[d] += 13000.f;
  }
  deepmd::ewald_recp(shifted, translated_force, translated_virial, x, {1, -1},
                     region, {});
  EXPECT_FLOAT_EQ(energy, shifted);
  for (int d = 0; d < 3; ++d) {
    EXPECT_FLOAT_EQ(force[d], translated_force[d]);
    EXPECT_NEAR(translated_force[d] + translated_force[3 + d], 0.f, 1e-6);
  }
  for (int d = 0; d < 9; ++d) {
    EXPECT_FLOAT_EQ(virial[d], translated_virial[d]);
  }
}

TEST(TestEwald, validates_inputs_and_grid_overflow) {
  auto expect_rejected = [](const std::vector<double>& coord,
                            const std::vector<double>& charge,
                            const deepmd::Region<double>& region,
                            const deepmd::EwaldParameters<double>& param) {
    double ener = 42.0;
    std::vector<double> force = {1.5};
    std::vector<double> virial = {2.5};
    EXPECT_THROW(
        deepmd::ewald_recp(ener, force, virial, coord, charge, region, param),
        deepmd::deepmd_exception);
    EXPECT_EQ(ener, 42.0);
    EXPECT_EQ(force, std::vector<double>({1.5}));
    EXPECT_EQ(virial, std::vector<double>({2.5}));
  };

  const std::vector<double> unit_box = {13., 0., 0., 0., 13., 0., 0., 0., 13.};
  const std::vector<double> coord = {0., 0., 0., 1., 1., 1.};
  const std::vector<double> charge = {1., -1.};
  deepmd::Region<double> region;
  deepmd::init_region_cpu(region, unit_box.data());
  const deepmd::EwaldParameters<double> valid_param;

  // Mismatched sizes, invalid spacing/beta, null pointers, and singular cells.
  expect_rejected({0., 0., 0.}, charge, region, valid_param);
  for (double bad : {0.0, -1.0, std::numeric_limits<double>::quiet_NaN(),
                     std::numeric_limits<double>::infinity()}) {
    deepmd::EwaldParameters<double> param = valid_param;
    param.spacing = bad;
    expect_rejected(coord, charge, region, param);
    param = valid_param;
    param.beta = bad;
    expect_rejected(coord, charge, region, param);
  }
  {
    deepmd::Region<double> null_region(nullptr, nullptr);
    expect_rejected(coord, charge, null_region, valid_param);
    const std::vector<double> singular_box = {13., 0., 0., 0., 0.,
                                              0.,  0., 0., 13.};
    deepmd::Region<double> singular_region;
    deepmd::init_region_cpu(singular_region, singular_box.data());
    expect_rejected(coord, charge, singular_region, valid_param);
    std::vector<double> nan_box = unit_box;
    nan_box[0] = std::numeric_limits<double>::quiet_NaN();
    deepmd::Region<double> nan_region;
    deepmd::init_region_cpu(nan_region, nan_box.data());
    expect_rejected(coord, charge, nan_region, valid_param);
  }

  // Single-axis and three-axis grid product overflows fail before allocation
  // (1431 * 1625 * 1847 = 2^32 + 329 and even-rounded 1431 * 1625 * 925).
  {
    deepmd::EwaldParameters<double> tiny_spacing = valid_param;
    tiny_spacing.spacing = 1e-12;
    expect_rejected(coord, charge, region, tiny_spacing);
    const double overflow_box[] = {178.75, 0., 0., 0.,    203.,
                                   0.,     0., 0., 230.75};
    deepmd::Region<double> overflow_region;
    deepmd::init_region_cpu(overflow_region, overflow_box);
    deepmd::EwaldParameters<double> param;
    param.spacing = 0.125;
    expect_rejected(coord, charge, overflow_region, param);
    const double boundary_box[] = {178.75, 0., 0., 0.,     203.,
                                   0.,     0., 0., 115.375};
    deepmd::Region<double> boundary_region;
    deepmd::init_region_cpu(boundary_region, boundary_box);
    expect_rejected(coord, charge, boundary_region, param);
  }
  {
    const float overflow_box_f[] = {178.75f, 0.f, 0.f, 0.f,    203.f,
                                    0.f,     0.f, 0.f, 230.75f};
    deepmd::Region<float> overflow_region_f;
    deepmd::init_region_cpu(overflow_region_f, overflow_box_f);
    deepmd::EwaldParameters<float> param_f;
    param_f.spacing = 0.125f;
    float ener_f = 0.f;
    std::vector<float> force_f, virial_f;
    EXPECT_THROW(deepmd::ewald_recp(ener_f, force_f, virial_f,
                                    {0.f, 0.f, 0.f, 1.f, 1.f, 1.f}, {1.f, -1.f},
                                    overflow_region_f, param_f),
                 deepmd::deepmd_exception);
  }

  // Empty systems, extreme finite positive beta, and NaN coordinates behave
  // consistently with the physical limit and floating-point propagation.
  {
    double ener = 7.0;
    std::vector<double> force(3, 7.0), virial(9, 7.0);
    deepmd::ewald_recp(ener, force, virial, {}, {}, region, valid_param);
    EXPECT_EQ(ener, 0.0);
    EXPECT_TRUE(force.empty());
    EXPECT_EQ(virial, std::vector<double>(9, 0.0));

    deepmd::EwaldParameters<double> tiny_beta = valid_param;
    tiny_beta.beta = std::numeric_limits<double>::min();
    deepmd::ewald_recp(ener, force, virial, coord, charge, region, tiny_beta);
    EXPECT_EQ(ener, 0.0);
    EXPECT_EQ(force, std::vector<double>(6, 0.0));
    EXPECT_EQ(virial, std::vector<double>(9, 0.0));

    deepmd::ewald_recp(ener, force, virial,
                       {std::numeric_limits<double>::quiet_NaN(), 0., 0.}, {1.},
                       region, valid_param);
    EXPECT_TRUE(std::isnan(ener));
  }
  {
    const float box_f[] = {13.f, 0.f, 0.f, 0.f, 13.f, 0.f, 0.f, 0.f, 13.f};
    deepmd::Region<float> region_f;
    deepmd::init_region_cpu(region_f, box_f);
    deepmd::EwaldParameters<float> param_f;
    param_f.beta = 1e-23f;
    float ener_f = 1.f;
    std::vector<float> force_f, virial_f;
    deepmd::ewald_recp(ener_f, force_f, virial_f,
                       {0.f, 0.f, 0.f, 1.f, 1.f, 1.f}, {1.f, -1.f}, region_f,
                       param_f);
    EXPECT_EQ(ener_f, 0.f);
    param_f.beta = 1e25f;
    deepmd::ewald_recp(ener_f, force_f, virial_f,
                       {0.f, 0.f, 0.f, 1.f, 1.f, 1.f}, {1.f, -1.f}, region_f,
                       param_f);
    EXPECT_TRUE(std::isfinite(ener_f));
  }
}
