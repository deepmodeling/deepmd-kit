// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <cmath>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#include "c_api.h"
#include "deepmd.hpp"
#include "deeppot_universal_test_common.h"

namespace {

template <typename T>
void check_spin_values(const deepmd_test::ExpectedRef& reference,
                       const std::string& section,
                       double energy,
                       const std::vector<T>& force,
                       const std::vector<T>& magnetic,
                       const std::vector<T>* sites,
                       double tolerance,
                       double atomic_tolerance) {
  const auto expected_e = reference.get(section, "expected_e");
  const auto expected_f = reference.get(section, "expected_f");
  const auto expected_m = reference.get(section, "expected_fm");
  const auto total = std::accumulate(expected_e.begin(), expected_e.end(), 0.0);
  EXPECT_LT(std::abs(energy - total), tolerance);
  ASSERT_EQ(force.size(), expected_f.size());
  ASSERT_EQ(magnetic.size(), expected_m.size());
  ASSERT_EQ(force.size(), magnetic.size());
  for (std::size_t i = 0; i < force.size(); ++i) {
    EXPECT_LT(std::abs(force[i] - expected_f[i]), tolerance);
    EXPECT_LT(std::abs(magnetic[i] - expected_m[i]), tolerance);
  }
  if (sites) {
    ASSERT_EQ(sites->size(), expected_e.size());
    for (std::size_t i = 0; i < sites->size(); ++i) {
      EXPECT_LT(std::abs((*sites)[i] - expected_e[i]), atomic_tolerance);
    }
  }
}

void check_status(DP_DeepSpin* dp) {
  const char* error = DP_DeepSpinCheckOK(dp);
  const std::string message(error);
  DP_DeleteChar(error);
  ASSERT_TRUE(message.empty()) << message;
}

template <typename T, typename Compute>
void check_spin(DP_DeepSpin* handle,
                deepmd::hpp::DeepSpin& wrapper,
                const deepmd_test::ExpectedRef& reference,
                Compute compute,
                double tolerance,
                double atomic_tolerance) {
  using deepmd_test::universal::cast_values;
  const auto coord = cast_values<T>(deepmd_test::deeppot_coord());
  auto box = cast_values<T>(deepmd_test::deeppot_box());
  const auto& types = deepmd_test::deeppot_atype();
  std::vector<T> spin = {0.13, 0.02, 0.03, 0., 0., 0., 0., 0., 0.,
                         0.14, 0.10, 0.12, 0., 0., 0., 0., 0., 0.};
  const int n = static_cast<int>(types.size());
  const double wrapper_tolerance =
      std::is_same<T, double>::value ? 1e-10 : 1e-4;
  double energy;
  std::vector<T> force, magnetic, virial, sites, tensors;
  for (const std::string section : {"pbc", "nopbc"}) {
    SCOPED_TRACE(section);
    if (section == "nopbc") {
      box.clear();
    }
    force.resize(coord.size());
    magnetic.resize(spin.size());
    virial.resize(9);
    sites.resize(n);
    tensors.resize(n * 9);
    compute(handle, 1, n, coord.data(), spin.data(), types.data(),
            box.empty() ? nullptr : box.data(), nullptr, nullptr, &energy,
            force.data(), magnetic.data(), virial.data(), sites.data(),
            tensors.data());
    ASSERT_NO_FATAL_FAILURE(check_status(handle));
    check_spin_values(reference, section, energy, force, magnetic, &sites,
                      tolerance, atomic_tolerance);

    const auto check_wrapper = [&](const auto&... list) {
      wrapper.compute(energy, force, magnetic, virial, coord, spin, types, box,
                      list...);
      check_spin_values<T>(reference, section, energy, force, magnetic, nullptr,
                           wrapper_tolerance, wrapper_tolerance);
      wrapper.compute(energy, force, magnetic, virial, sites, tensors, coord,
                      spin, types, box, list...);
      check_spin_values(reference, section, energy, force, magnetic, &sites,
                        wrapper_tolerance, wrapper_tolerance);
    };
    check_wrapper();
    if (box.empty()) {
      std::vector<std::vector<int>> rows = {{1, 2, 3, 4, 5}, {0, 2, 3, 4, 5},
                                            {0, 1, 3, 4, 5}, {0, 1, 2, 4, 5},
                                            {0, 1, 2, 3, 5}, {0, 1, 2, 3, 4}};
      std::vector<int> centers(n), counts(n);
      std::vector<int*> neighbors(n);
      deepmd::hpp::InputNlist list(n, centers.data(), counts.data(),
                                   neighbors.data());
      deepmd::hpp::convert_nlist(list, rows);
      check_wrapper(0, list, 0);
    }
  }
  spin.pop_back();
  EXPECT_THROW(
      wrapper.compute(energy, force, magnetic, virial, coord, spin, types,
                      cast_values<T>(deepmd_test::deeppot_box())),
      deepmd::hpp::deepmd_exception);
}

TEST(DeepSpinC, virtual_spin_with_and_without_periodic_images) {
  const char* model = DP_TEST_MODELS "/deeppot_dpa_spin.pt2";
  std::unique_ptr<DP_DeepSpin, decltype(&DP_DeleteDeepSpin)> dp(
      DP_NewDeepSpin(model), DP_DeleteDeepSpin);
  ASSERT_NE(dp, nullptr);
  ASSERT_NO_FATAL_FAILURE(check_status(dp.get()));
  EXPECT_EQ(DP_DeepSpinGetCutoff(dp.get()), 6.0);
  EXPECT_EQ(DP_DeepSpinGetNumbTypes(dp.get()), 3);
  EXPECT_EQ(DP_DeepSpinGetNumbTypesSpin(dp.get()), 1);
  const char* type_map = DP_DeepSpinGetTypeMap(dp.get());
  EXPECT_STREQ(type_map, "Ni O H");
  DP_DeleteChar(type_map);

  deepmd::hpp::DeepSpin wrapper(model);
  EXPECT_EQ(wrapper.virtual_scale(), (std::vector<double>{0.314, 0., 0.}));
  deepmd_test::ExpectedRef reference;
  reference.load(DP_TEST_MODELS "/deeppot_dpa_spin.expected");
  check_spin<double>(dp.get(), wrapper, reference, DP_DeepSpinCompute2, 1e-10,
                     1e-10);
  check_spin<float>(dp.get(), wrapper, reference, DP_DeepSpinComputef2, 1e-6,
                    1e-5);
}

}  // namespace
