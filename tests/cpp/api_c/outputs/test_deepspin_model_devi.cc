// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <memory>
#include <vector>

#include "c_strings.h"
#include "model_deviation.h"

namespace {
using namespace deepmd_test;

template <typename T, typename Single, typename Ensemble>
void check_virials(DP_DeepSpin* const members[],
                   DP_DeepSpinModelDevi* ensemble,
                   Single single,
                   Ensemble compute) {
  const auto frame = virtual_frame<T>();
  const int atoms = frame.types.size();
  const int width = atoms * 9;
  const auto nan = std::numeric_limits<T>::quiet_NaN();
  std::vector<T> expected(2 * width, nan), actual(2 * width, nan);
  const auto evaluate = [&](auto call, auto* model, T* output) {
    call(model, 1, atoms, frame.coord.data(), frame.spin.data(),
         frame.types.data(), frame.box.data(), nullptr, nullptr, nullptr,
         nullptr, nullptr, nullptr, nullptr, output);
  };
  for (int i = 0; i < 2; ++i) {
    evaluate(single, members[i], expected.data() + i * width);
    ASSERT_EQ(read_string(DP_DeepSpinCheckOK(members[i])), "");
  }
  double separation = 0;
  for (int i = 0; i < width; ++i) {
    separation = std::max<double>(separation,
                                  std::abs(expected[i] - expected[i + width]));
  }
  ASSERT_GT(separation, 2 * epsilon<T>);
  evaluate(compute, ensemble, actual.data());
  ASSERT_EQ(read_string(DP_DeepSpinModelDeviCheckOK(ensemble)), "");
  for (int i = 0; i < 2 * width; ++i) {
    EXPECT_LT(std::abs(actual[i] - expected[i]), epsilon<T>)
        << "model " << i / width << ", component " << i % width;
  }
}

TEST(TestInferDeepSpinModelDeviC, copies_atomic_virial_for_every_model) {
  using Model = std::unique_ptr<DP_DeepSpin, decltype(&DP_DeleteDeepSpin)>;
  const char* paths[] = {spin_models[0], spin_models[1]};
  Model first(DP_NewDeepSpin(paths[0]), DP_DeleteDeepSpin);
  Model second(DP_NewDeepSpin(paths[1]), DP_DeleteDeepSpin);
  DP_DeepSpin* members[] = {first.get(), second.get()};
  for (auto* model : members) {
    ASSERT_EQ(read_string(DP_DeepSpinCheckOK(model)), "");
  }
  std::unique_ptr<DP_DeepSpinModelDevi, decltype(&DP_DeleteDeepSpinModelDevi)>
      ensemble(DP_NewDeepSpinModelDevi(paths, 2), DP_DeleteDeepSpinModelDevi);
  ASSERT_EQ(read_string(DP_DeepSpinModelDeviCheckOK(ensemble.get())), "");
  check_virials<double>(members, ensemble.get(), DP_DeepSpinCompute2,
                        DP_DeepSpinModelDeviCompute2);
  check_virials<float>(members, ensemble.get(), DP_DeepSpinComputef2,
                       DP_DeepSpinModelDeviComputef2);
}

}  // namespace
