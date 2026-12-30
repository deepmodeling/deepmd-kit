// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <cmath>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#include "c_api.h"
#include "deeppot_universal_test_common.h"

namespace {

struct SpinReference {
  std::vector<double> energy, force, magnetic;
};

const SpinReference& spin_reference(bool use_box) {
  static const SpinReference periodic = {{
                                             7.020322773655288e-03,
                                             1.099636038493644e-01,
                                             1.093176595258250e-01,
                                             4.865300228001564e-02,
                                             1.096547558413134e-01,
                                             1.099754340356070e-01,
                                         },
                                         {
                                             2.980086586841411e-02,
                                             2.670602118823960e-03,
                                             -6.205408022135627e-03,
                                             -7.946653268248605e-03,
                                             4.217792180550986e-03,
                                             1.822080579891798e-03,
                                             -3.416928812442276e-03,
                                             -6.992749479424899e-03,
                                             4.728288289346775e-03,
                                             5.049869641953204e-03,
                                             1.550913149717830e-02,
                                             1.801899070929784e-02,
                                             -1.411871008097311e-02,
                                             -8.283139367982638e-03,
                                             -7.058623315726573e-03,
                                             -9.368443348703582e-03,
                                             -7.121636949145627e-03,
                                             -1.130532824067422e-02,
                                         },
                                         {
                                             -1.112646578617150e+00,
                                             -2.239176906831133e-01,
                                             -2.513101985142691e-01,
                                             0.000000000000000e+00,
                                             0.000000000000000e+00,
                                             0.000000000000000e+00,
                                             0.000000000000000e+00,
                                             0.000000000000000e+00,
                                             0.000000000000000e+00,
                                             -9.763058480695873e-02,
                                             1.564710428447471e-02,
                                             -3.735332673990924e-02,
                                             0.000000000000000e+00,
                                             0.000000000000000e+00,
                                             0.000000000000000e+00,
                                             0.000000000000000e+00,
                                             0.000000000000000e+00,
                                             0.000000000000000e+00,
                                         }};
  static const SpinReference cluster = {{
                                            1.298915294144196e-02,
                                            1.095576145701290e-01,
                                            1.083914166945241e-01,
                                            4.932338375417146e-02,
                                            1.099860785812512e-01,
                                            1.100478936528533e-01,
                                        },
                                        {
                                            1.300765817095240e-02,
                                            -1.593967210478553e-03,
                                            -3.196759265340465e-03,
                                            -1.300765817095220e-02,
                                            1.593967210478477e-03,
                                            3.196759265340509e-03,
                                            9.196695370628910e-03,
                                            -9.044559760114149e-04,
                                            5.658266727670325e-04,
                                            1.012744085443978e-02,
                                            1.680427054831429e-02,
                                            1.807036969424208e-02,
                                            -1.133453822298158e-02,
                                            -8.941333904804914e-03,
                                            -6.627672717506913e-03,
                                            -7.989598002087154e-03,
                                            -6.958480667497971e-03,
                                            -1.200852364950221e-02,
                                        },
                                        {
                                            -9.651705644713781e-01,
                                            -1.704326891282164e-01,
                                            -2.605677204117113e-01,
                                            0.000000000000000e+00,
                                            0.000000000000000e+00,
                                            0.000000000000000e+00,
                                            0.000000000000000e+00,
                                            0.000000000000000e+00,
                                            0.000000000000000e+00,
                                            -9.168034653189444e-02,
                                            1.736913887115685e-02,
                                            -3.908906640474424e-02,
                                            0.000000000000000e+00,
                                            0.000000000000000e+00,
                                            0.000000000000000e+00,
                                            0.000000000000000e+00,
                                            0.000000000000000e+00,
                                            0.000000000000000e+00,
                                        }};
  return use_box ? periodic : cluster;
}

class TestInferDeepSpinA : public ::testing::Test {
 protected:
  std::unique_ptr<DP_DeepSpin, decltype(&DP_DeleteDeepSpin)> dp{
      nullptr, DP_DeleteDeepSpin};

  void check_status() {
    const char* error = DP_DeepSpinCheckOK(dp.get());
    const std::string message(error);
    DP_DeleteChar(error);
    ASSERT_TRUE(message.empty()) << message;
  }

  void SetUp() override {
    dp.reset(DP_NewDeepSpin("../../tests/infer/deeppot_dpa_spin.pt2"));
    ASSERT_NE(dp, nullptr);
    check_status();
  }

  template <typename T, typename Compute>
  void check(Compute compute, double tol, double atomic_tol) {
    using deepmd_test::universal::cast_values;
    const auto coord = cast_values<T>(deepmd_test::deeppot_coord());
    const auto cell = cast_values<T>(deepmd_test::deeppot_box());
    const auto& types = deepmd_test::deeppot_atype();
    const std::vector<T> spin = {0.13, 0.02, 0.03, 0., 0., 0., 0., 0., 0.,
                                 0.14, 0.10, 0.12, 0., 0., 0., 0., 0., 0.};
    for (bool periodic : {true, false}) {
      SCOPED_TRACE(periodic ? "periodic" : "nonperiodic");
      double energy;
      std::vector<T> force(coord.size()), magnetic(spin.size()), virial(9),
          sites(types.size()), tensors(types.size() * 9);
      compute(dp.get(), 1, types.size(), coord.data(), spin.data(),
              types.data(), periodic ? cell.data() : nullptr, nullptr, nullptr,
              &energy, force.data(), magnetic.data(), virial.data(),
              sites.data(), tensors.data());
      ASSERT_NO_FATAL_FAILURE(check_status());
      const auto& ref = spin_reference(periodic);
      ASSERT_EQ(force.size(), ref.force.size());
      ASSERT_EQ(magnetic.size(), ref.magnetic.size());
      ASSERT_EQ(sites.size(), ref.energy.size());
      const double total =
          std::accumulate(ref.energy.begin(), ref.energy.end(), 0.0);
      EXPECT_LT(std::abs(energy - total), tol);
      for (size_t i = 0; i < force.size(); ++i) {
        EXPECT_LT(std::abs(force[i] - ref.force[i]), tol);
        EXPECT_LT(std::abs(magnetic[i] - ref.magnetic[i]), tol);
      }
      for (size_t i = 0; i < sites.size(); ++i) {
        EXPECT_LT(std::abs(sites[i] - ref.energy[i]), atomic_tol);
      }
    }
  }
};

TEST_F(TestInferDeepSpinA, inference) {
  check<double>(DP_DeepSpinCompute2, 1e-10, 1e-10);
  check<float>(DP_DeepSpinComputef2, 1e-6, 1e-5);
}

TEST_F(TestInferDeepSpinA, metadata) {
  EXPECT_EQ(DP_DeepSpinGetCutoff(dp.get()), 6.0);
  EXPECT_EQ(DP_DeepSpinGetNumbTypes(dp.get()), 3);
  EXPECT_EQ(DP_DeepSpinGetNumbTypesSpin(dp.get()), 1);
  const char* type_map = DP_DeepSpinGetTypeMap(dp.get());
  EXPECT_STREQ(type_map, "Ni O H");
  DP_DeleteChar(type_map);
}

}  // namespace
