// SPDX-License-Identifier: LGPL-3.0-or-later
// Test C++ inference for the native-spin DPA4C archive, which the backend
// dispatch routes to NativeSpinPTExpt as it does every archive that declares
// spin_scheme "native" (see source/tests/infer/gen_dpa4c_spin.py and
// DeepPotPTExptPlugin.cc).
//
// The cases here pin how the standalone entry point divides its inputs among
// frames, which is the whole of what distinguishes a multi-frame call from a
// sequence of single-frame ones.
#include <gtest/gtest.h>

#include <cmath>
#include <fstream>
#include <string>
#include <vector>

#include "DeepSpin.h"
// Defines BUILD_PT_EXPT_NATIVE_SPIN, which says whether the class under test
// was compiled at all, and names the class these cases reach.
#include "NativeSpinPTExpt.h"
#include "expected_ref.h"
#include "test_utils.h"

namespace {
constexpr const char* kRefPath =
    "../../tests/infer/deeppot_dpa4c_spin_graph.expected";
constexpr const char* kModelPath =
    "../../tests/infer/deeppot_dpa4c_spin_graph.pt2";
}  // namespace

template <class VALUETYPE>
class TestInferNativeSpinDpa4cPtExpt : public ::testing::Test {
 protected:
  // 6-atom system (3 Ni, magnetic; 3 O, not), verbatim from the gen script.
  std::vector<VALUETYPE> coord = {1.0, 1.0, 1.0, 3.2, 1.4, 1.1, 1.3, 1.8, 1.0,
                                  0.4, 1.2, 1.6, 3.6, 2.0, 1.3, 3.4, 0.7, 1.7};
  std::vector<VALUETYPE> coord_alt = {1.2, 0.9, 1.3, 3.0, 1.6, 0.9,
                                      1.5, 2.0, 1.2, 0.6, 1.0, 1.4,
                                      3.4, 2.2, 1.5, 3.6, 0.5, 1.9};
  std::vector<VALUETYPE> spin = {0.11,  0.05,  -0.02, -0.07, 0.09,  0.03,
                                 0.02,  -0.06, 0.08,  0.01,  -0.01, 0.02,
                                 -0.02, 0.03,  -0.01, 0.015, 0.02,  -0.03};
  std::vector<int> atype = {0, 0, 0, 1, 1, 1};
  std::vector<VALUETYPE> box = {6., 0., 0., 0., 6., 0., 0., 0., 6.};
  std::vector<VALUETYPE> fparam = {0.3, -0.2};
  std::vector<VALUETYPE> aparam = {0.1, -0.4, 0.7, -0.3, 0.5, 0.2};
  std::vector<double> charge_spin_default = {0.0, 1.0};
  std::vector<double> charge_spin_other = {1.0, 2.0};

  int natoms;
  double expected_e_frame0, expected_e_frame1, expected_e_other_state;
  std::vector<VALUETYPE> expected_f_frame0, expected_f_frame1;
  std::vector<VALUETYPE> expected_fm_frame0, expected_fm_frame1;

  deepmd::DeepSpin dp;

  double total_energy(const deepmd_test::ExpectedRef& ref,
                      const char* section) {
    const std::vector<VALUETYPE> atom_energy =
        ref.template get<VALUETYPE>(section, "expected_e");
    double total = 0.;
    for (std::size_t ii = 0; ii < atom_energy.size(); ++ii) {
      total += atom_energy[ii];
    }
    return total;
  }

  void SetUp() override {
#if !defined(BUILD_PYTORCH) || !BUILD_PT_EXPT_NATIVE_SPIN
    GTEST_SKIP() << "Skip because native-spin PyTorch support is not enabled.";
#endif
    std::ifstream model_file(kModelPath);
    if (!model_file.good()) {
      GTEST_SKIP() << "Skip because " << kModelPath
                   << " was not generated (run "
                      "source/tests/infer/gen_dpa4c_spin.py).";
    }
    dp.init(kModelPath);
    deepmd_test::ExpectedRef ref;
    ref.load(kRefPath);
    expected_f_frame0 = ref.template get<VALUETYPE>("frame0", "expected_f");
    expected_f_frame1 = ref.template get<VALUETYPE>("frame1", "expected_f");
    expected_fm_frame0 = ref.template get<VALUETYPE>("frame0", "expected_fm");
    expected_fm_frame1 = ref.template get<VALUETYPE>("frame1", "expected_fm");
    expected_e_frame0 = total_energy(ref, "frame0");
    expected_e_frame1 = total_energy(ref, "frame1");
    expected_e_other_state = total_energy(ref, "frame0_other_state");
    natoms = static_cast<int>(atype.size());
  }

  /** @brief Lay two frames' worth of a per-frame input end to end. */
  template <typename T>
  static std::vector<T> two(const std::vector<T>& first,
                            const std::vector<T>& second) {
    std::vector<T> both(first);
    both.insert(both.end(), second.begin(), second.end());
    return both;
  }

  void type_map() {
    std::string type_map;
    dp.get_type_map(type_map);
    EXPECT_EQ(type_map, "Ni O");
  }

  void check_frames() {
    const auto coords = two(coord, coord_alt);
    const auto spins = two(spin, spin);
    const auto cells = two(box, box);
    std::vector<double> energy, shared;
    std::vector<VALUETYPE> force, magnetic, virial;
    dp.compute(energy, force, magnetic, virial, coords, spins, atype, cells,
               two(fparam, fparam), two(aparam, aparam),
               two(charge_spin_default, charge_spin_default));
    ASSERT_EQ(energy.size(), 2u);
    ASSERT_EQ(force.size(), 2 * natoms * 3);
    ASSERT_EQ(magnetic.size(), 2 * natoms * 3);
    EXPECT_EQ(virial.size(), 18u);
    EXPECT_LT(fabs(energy[0] - expected_e_frame0), EPSILON);
    EXPECT_LT(fabs(energy[1] - expected_e_frame1), EPSILON);
    for (int i = 0; i < natoms * 3; ++i) {
      EXPECT_LT(fabs(force[i] - expected_f_frame0[i]), EPSILON);
      EXPECT_LT(fabs(force[natoms * 3 + i] - expected_f_frame1[i]), EPSILON);
      EXPECT_LT(fabs(magnetic[i] - expected_fm_frame0[i]), EPSILON);
      EXPECT_LT(fabs(magnetic[natoms * 3 + i] - expected_fm_frame1[i]),
                EPSILON);
    }

    // A single parameter block applies to both frames.
    dp.compute(shared, force, magnetic, virial, coords, spins, atype, cells,
               fparam, aparam, charge_spin_default);
    ASSERT_EQ(shared.size(), 2u);
    EXPECT_DOUBLE_EQ(shared[0], energy[0]);
    EXPECT_DOUBLE_EQ(shared[1], energy[1]);

    dp.compute(energy, force, magnetic, virial, two(coord, coord), spins, atype,
               cells, two(fparam, fparam), two(aparam, aparam),
               two(charge_spin_other, charge_spin_other));
    ASSERT_EQ(energy.size(), 2u);
    EXPECT_LT(fabs(energy[0] - expected_e_other_state), EPSILON);
    EXPECT_LT(fabs(energy[1] - expected_e_other_state), EPSILON);
  }

  void check_charge_spin() {
    double energy;
    std::vector<VALUETYPE> force, magnetic, virial;
    dp.compute(energy, force, magnetic, virial, coord, spin, atype, box, fparam,
               aparam, charge_spin_default);
    EXPECT_LT(fabs(energy - expected_e_frame0), EPSILON);
    ASSERT_EQ(force.size(), natoms * 3);
    ASSERT_EQ(magnetic.size(), natoms * 3);
    for (int i = 0; i < natoms * 3; ++i) {
      EXPECT_LT(fabs(force[i] - expected_f_frame0[i]), EPSILON);
      EXPECT_LT(fabs(magnetic[i] - expected_fm_frame0[i]), EPSILON);
    }

    // An explicit condition applies only to this call. Installing it changes
    // the fallback for every subsequent call that omits the condition.
    ASSERT_GT(fabs(expected_e_other_state - expected_e_frame0), 1e-6);
    dp.compute(energy, force, magnetic, virial, coord, spin, atype, box, fparam,
               aparam, charge_spin_other);
    EXPECT_LT(fabs(energy - expected_e_other_state), EPSILON);
    dp.compute(energy, force, magnetic, virial, coord, spin, atype, box, fparam,
               aparam);
    EXPECT_LT(fabs(energy - expected_e_frame0), EPSILON);
    dp.set_charge_spin(charge_spin_other);
    dp.compute(energy, force, magnetic, virial, coord, spin, atype, box, fparam,
               aparam);
    EXPECT_LT(fabs(energy - expected_e_other_state), EPSILON);
  }
};

TYPED_TEST_SUITE(TestInferNativeSpinDpa4cPtExpt, ValueTypes);

TYPED_TEST(TestInferNativeSpinDpa4cPtExpt, Inference) {
  ASSERT_NO_FATAL_FAILURE(this->type_map());
  ASSERT_NO_FATAL_FAILURE(this->check_frames());
  ASSERT_NO_FATAL_FAILURE(this->check_charge_spin());
}
