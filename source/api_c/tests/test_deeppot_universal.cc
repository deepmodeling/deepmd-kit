// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <cstdio>
#include <string>
#include <vector>

#include "c_api.h"
#include "deeppot_universal_test_common.h"

namespace {

using namespace deepmd_test::universal;

template <class Case>
class DeepPotCTest : public ::testing::TestWithParam<Case> {
 protected:
  DP_DeepPot* dp = nullptr;
  std::string converted_model;

  void SetUp() override {
    const auto& param = this->GetParam();
    if (!backend_enabled(param.backend)) {
      GTEST_SKIP() << backend_name(param.backend) << " support is not enabled.";
    }
    ASSERT_TRUE(path_exists(param.model_path)) << param.model_path;
    std::string model_path = param.model_path;
    if (param.convert_pbtxt) {
      converted_model = "deeppot_c_universal_" + param.name + ".pb";
      DP_ConvertPbtxtToPb(model_path.c_str(), converted_model.c_str());
      ASSERT_TRUE(path_exists(converted_model)) << converted_model;
      model_path = converted_model;
    }
    dp = DP_NewDeepPot(model_path.c_str());
    const char* error = DP_DeepPotCheckOK(dp);
    const std::string message(error);
    DP_DeleteChar(error);
    ASSERT_TRUE(message.empty()) << message;
  }

  void TearDown() override {
    DP_DeleteDeepPot(dp);
    if (!converted_model.empty()) {
      remove(converted_model.c_str());
    }
  }
};

using UniversalDeepPotCTest = DeepPotCTest<ModelCase>;
using FParamAParamDeepPotCTest = DeepPotCTest<FParamAParamCase>;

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
  double energy = 0.0;
  std::vector<T> force(n * 3), virial(9), sites(n), tensors(n * 9);
  compute(dp, 1, n, coord.data(), types.data(), box.data(),
          with_parameters ? fparam.data() : nullptr,
          with_parameters ? aparam.data() : nullptr, &energy, force.data(),
          virial.data(), sites.data(), tensors.data());
  expect_atomic_reference(energy, force, virial, sites, tensors, ref, tol);
}

template <typename T, typename Compute>
void check_legacy(DP_DeepPot* dp,
                  const ModelCase& param,
                  double tol,
                  Compute compute) {
  const auto& types = deepmd_test::deeppot_atype();
  const auto coord = cast_values<T>(deepmd_test::deeppot_coord());
  const auto box = cast_values<T>(deepmd_test::deeppot_box());
  const int n = static_cast<int>(types.size());
  for (const auto* ref : {param.ref, param.no_pbc_ref}) {
    if (!ref) {
      continue;
    }
    const bool periodic = ref == param.ref;
    SCOPED_TRACE(periodic ? "periodic" : "nonperiodic");
    double energy = 0.0;
    std::vector<T> force(n * 3), virial(9), sites(n), tensors(n * 9);
    compute(dp, n, coord.data(), types.data(), periodic ? box.data() : nullptr,
            &energy, force.data(), virial.data(), sites.data(), tensors.data());
    expect_atomic_reference(energy, force, virial, sites, tensors, *ref, tol);
  }
}

TEST_P(UniversalDeepPotCTest, Inference) {
  const auto& param = GetParam();
  const auto& ref = *param.ref;

  EXPECT_DOUBLE_EQ(DP_DeepPotGetCutoff(dp), ref.cutoff);
  EXPECT_EQ(DP_DeepPotGetNumbTypes(dp), ref.numb_types);
  EXPECT_EQ(DP_DeepPotGetNumbTypesSpin(dp), ref.numb_types_spin);
  EXPECT_EQ(DP_DeepPotGetDimFParam(dp), ref.dim_fparam);
  EXPECT_EQ(DP_DeepPotGetDimAParam(dp), ref.dim_aparam);
  EXPECT_EQ(DP_DeepPotIsAParamNAll(dp), ref.aparam_nall);
  EXPECT_EQ(DP_DeepPotHasDefaultFParam(dp), ref.has_default_fparam);
  EXPECT_FALSE(DP_DeepPotSupportsDeviceEdgeInference(dp));
  EXPECT_FALSE(DP_DeepPotUsesFP32EdgeVectors(dp));
  EXPECT_FALSE(DP_DeepPotUsesCanonicalGraphInference(dp));

  const char* type_map = DP_DeepPotGetTypeMap(dp);
  EXPECT_STREQ(type_map, ref.type_map.c_str());
  DP_DeleteChar(type_map);

  check_compute<double>(dp, ref, param.double_tol, DP_DeepPotCompute2, false);
  check_legacy<double>(dp, param, param.double_tol, DP_DeepPotCompute);
  if (param.supports_float) {
    check_compute<float>(dp, ref, param.float_tol, DP_DeepPotComputef2, false);
    check_legacy<float>(dp, param, param.float_tol, DP_DeepPotComputef);
  }
}

TEST_P(FParamAParamDeepPotCTest, Inference) {
  const auto& param = GetParam();
  const auto ref = fparam_reference(param);
  EXPECT_EQ(DP_DeepPotGetDimFParam(dp), 1);
  EXPECT_EQ(DP_DeepPotGetDimAParam(dp), 1);
  EXPECT_FALSE(DP_DeepPotHasDefaultFParam(dp));
  check_compute<double>(dp, ref, param.double_tol, DP_DeepPotCompute2, true);
  check_compute<float>(dp, ref, param.float_tol, DP_DeepPotComputef2, true);
}

INSTANTIATE_TEST_SUITE_P(
    AvailableBackends,
    UniversalDeepPotCTest,
    ::testing::ValuesIn(model_cases()),
    [](const ::testing::TestParamInfo<UniversalDeepPotCTest::ParamType>& info) {
      return info.param.name;
    });

INSTANTIATE_TEST_SUITE_P(
    FParamAParamBackends,
    FParamAParamDeepPotCTest,
    ::testing::ValuesIn(fparam_aparam_cases()),
    [](const ::testing::TestParamInfo<FParamAParamDeepPotCTest::ParamType>&
           info) { return info.param.name; });

}  // namespace
