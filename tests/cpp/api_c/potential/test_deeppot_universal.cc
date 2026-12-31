// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <limits>
#include <string>
#include <vector>

#include "c_strings.h"
#include "deeppot_universal_test_common.h"

namespace {

using deepmd_test::read_string;

using namespace deepmd_test::universal;

class DeepPotCTest : public ::testing::Test {
 protected:
  DP_DeepPot* dp = nullptr;

  void load(const char* path) {
    dp = DP_NewDeepPot(path);
    check_status();
  }

  void check_status() { ASSERT_EQ(read_string(DP_DeepPotCheckOK(dp)), ""); }

  void TearDown() override { DP_DeleteDeepPot(dp); }
};

template <typename T, typename Compute>
void check_compute(DP_DeepPot* dp,
                   const deepmd_test::DeepPotRef& ref,
                   double tol,
                   Compute compute,
                   bool with_parameters) {
  const auto& types = with_parameters ? deepmd_test::fparam_aparam_atype()
                                      : deepmd_test::deeppot_atype();
  const auto coord = cast_values<T>(deepmd_test::deeppot_coord());
  const auto box = cast_values<T>(deepmd_test::deeppot_box());
  const auto fparam = cast_values<T>(deepmd_test::fparam_value());
  const auto aparam = cast_values<T>(deepmd_test::aparam_value());
  const int n = static_cast<int>(types.size());
  const T nan = std::numeric_limits<T>::quiet_NaN();
  double energy = nan;
  std::vector<T> force(n * 3, nan), virial(9, nan), sites(n, nan),
      tensors(n * 9, nan);
  compute(dp, 1, n, coord.data(), types.data(), box.data(),
          with_parameters ? fparam.data() : nullptr,
          with_parameters ? aparam.data() : nullptr, &energy, force.data(),
          virial.data(), sites.data(), tensors.data());
  ASSERT_EQ(read_string(DP_DeepPotCheckOK(dp)), "");
  expect_atomic_reference(energy, force, virial, sites, tensors, ref, tol);
}

template <typename T, typename Compute>
void check_legacy(DP_DeepPot* dp, double tol, Compute compute) {
  const auto& types = deepmd_test::deeppot_atype();
  const auto coord = cast_values<T>(deepmd_test::deeppot_coord());
  const auto box = cast_values<T>(deepmd_test::deeppot_box());
  const int n = static_cast<int>(types.size());
  for (bool periodic : {true, false}) {
    const auto& ref = periodic ? deepmd_test::sea_deeppot_ref()
                               : deepmd_test::sea_deeppot_no_pbc_ref();
    SCOPED_TRACE(periodic ? "periodic" : "nonperiodic");
    const T nan = std::numeric_limits<T>::quiet_NaN();
    double energy = nan;
    std::vector<T> force(n * 3, nan), virial(9, nan), sites(n, nan),
        tensors(n * 9, nan);
    compute(dp, n, coord.data(), types.data(), periodic ? box.data() : nullptr,
            &energy, force.data(), virial.data(), sites.data(), tensors.data());
    ASSERT_EQ(read_string(DP_DeepPotCheckOK(dp)), "");
    expect_atomic_reference(energy, force, virial, sites, tensors, ref, tol);
  }
}

TEST_F(DeepPotCTest, Inference) {
  ASSERT_NO_FATAL_FAILURE(load(DP_TEST_MODELS "/deeppot_sea.pt2"));
  const auto& ref = deepmd_test::sea_deeppot_ref();
  const deepmd_test::SeaMetadata sea;

  EXPECT_DOUBLE_EQ(DP_DeepPotGetCutoff(dp), sea.cutoff);
  EXPECT_EQ(DP_DeepPotGetNumbTypes(dp), sea.numb_types);
  EXPECT_EQ(DP_DeepPotGetNumbTypesSpin(dp), sea.numb_types_spin);
  EXPECT_EQ(DP_DeepPotGetDimFParam(dp), sea.dim_fparam);
  EXPECT_EQ(DP_DeepPotGetDimAParam(dp), sea.dim_aparam);
  EXPECT_EQ(DP_DeepPotIsAParamNAll(dp), sea.aparam_nall);
  EXPECT_EQ(DP_DeepPotHasDefaultFParam(dp), sea.has_default_fparam);
  EXPECT_FALSE(DP_DeepPotSupportsDeviceEdgeInference(dp));
  EXPECT_FALSE(DP_DeepPotUsesFP32EdgeVectors(dp));
  EXPECT_FALSE(DP_DeepPotUsesCanonicalGraphInference(dp));

  EXPECT_EQ(read_string(DP_DeepPotGetTypeMap(dp)), sea.type_map);

  check_compute<double>(dp, ref, 1e-10, DP_DeepPotCompute2, false);
  check_legacy<double>(dp, 1e-10, DP_DeepPotCompute);
  check_compute<float>(dp, ref, 1e-4, DP_DeepPotComputef2, false);
  check_legacy<float>(dp, 1e-4, DP_DeepPotComputef);

  // An empty domain has no coordinates to distinguish one frame from two.
  DP_Nlist* empty = DP_NewNlist(0, nullptr, nullptr, nullptr);
  double energy[] = {123.0, 456.0};
  DP_DeepPotComputeNList2(dp, 2, 0, nullptr, nullptr, nullptr, 0, empty, 0,
                          nullptr, nullptr, energy, nullptr, nullptr, nullptr,
                          nullptr);
  DP_DeleteNlist(empty);
  const auto error = read_string(DP_DeepPotCheckOK(dp));
  EXPECT_NE(error.find("exactly one frame"), std::string::npos) << error;
  EXPECT_EQ(energy[0], 123.0);
  EXPECT_EQ(energy[1], 456.0);
}

TEST_F(DeepPotCTest, AtomicEnergiesWithoutAtomicVirials) {
  ASSERT_NO_FATAL_FAILURE(
      load(DP_TEST_MODELS "/deeppot_sea_no_atomic_virial.pt2"));
  const auto& ref = deepmd_test::sea_deeppot_ref();
  const auto& types = deepmd_test::deeppot_atype();
  std::vector<double> sites(types.size(),
                            std::numeric_limits<double>::quiet_NaN());
  DP_DeepPotCompute2(dp, 1, types.size(), deepmd_test::deeppot_coord().data(),
                     types.data(), deepmd_test::deeppot_box().data(), nullptr,
                     nullptr, nullptr, nullptr, nullptr, sites.data(), nullptr);
  ASSERT_NO_FATAL_FAILURE(check_status());
  ASSERT_EQ(sites.size(), ref.atomic_energy.size());
  for (size_t i = 0; i < sites.size(); ++i) {
    EXPECT_NEAR(sites[i], ref.atomic_energy[i], 1e-10);
  }
}

TEST_F(DeepPotCTest, FrameAndAtomParameters) {
  ASSERT_NO_FATAL_FAILURE(load(DP_TEST_MODELS "/fparam_aparam.pt2"));
  const auto ref = fparam_reference();
  EXPECT_EQ(DP_DeepPotGetDimFParam(dp), 1);
  EXPECT_FALSE(DP_DeepPotUsesFP32FParam(dp));
  EXPECT_EQ(DP_DeepPotGetDimAParam(dp), 1);
  EXPECT_FALSE(DP_DeepPotIsAParamNAll(dp));
  EXPECT_FALSE(DP_DeepPotHasDefaultFParam(dp));
  check_compute<double>(dp, ref, 1e-7, DP_DeepPotCompute2, true);
  check_compute<float>(dp, ref, 1e-4, DP_DeepPotComputef2, true);
}

}  // namespace
