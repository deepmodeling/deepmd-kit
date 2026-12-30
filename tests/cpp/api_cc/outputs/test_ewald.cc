// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <utility>
#include <vector>

#include "ewald.h"
#include "test_utils.h"

template <class T>
class TestInferEwald : public ::testing::Test {};

TYPED_TEST_SUITE(TestInferEwald, ValueTypes);

TYPED_TEST(TestInferEwald, cpu_numfv) {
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
