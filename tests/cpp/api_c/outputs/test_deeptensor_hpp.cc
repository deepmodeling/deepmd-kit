// SPDX-License-Identifier: LGPL-3.0-or-later
#include "c_strings.h"
#include "deepmd.hpp"
#include "deeptensor_test_common.h"

template <typename T>
class TestDeepTensorHpp : public testing::Test {};

TYPED_TEST_SUITE(TestDeepTensorHpp, ValueTypes);

TYPED_TEST(TestDeepTensorHpp, PeriodicTensors) {
  for (const auto* task : {"dipole", "polar"}) {
    SCOPED_TRACE(task);
    deepmd_test::tensor::check_model<TypeParam, deepmd::hpp::DeepTensor,
                                     deepmd::hpp::InputNlist,
                                     deepmd::hpp::deepmd_exception>(task);
  }
}

TEST(TestDeepTensorC, AtomicBuffer) {
  using namespace deepmd_test::tensor;
  const auto& data = reference();
  const auto coord = values<double>(data.at("coord"));
  const auto types = values<int>(data.at("atype"));
  const auto box = values<double>(data.at("box"));
  std::unique_ptr<DP_DeepTensor, decltype(&DP_DeleteDeepTensor)> model(
      DP_NewDeepTensor(DP_TEST_MODELS "/deeptensor_polar.pt2"),
      DP_DeleteDeepTensor);
  ASSERT_EQ(deepmd_test::read_string(DP_DeepTensorCheckOK(model.get())), "");
  double* atomic = nullptr;
  int size = 0;
  DP_DeepTensorComputeTensor(model.get(), types.size(), coord.data(),
                             types.data(), box.data(), &atomic, &size);
  std::unique_ptr<double[], decltype(&DP_DeleteDouble)> buffer(atomic,
                                                               DP_DeleteDouble);
  ASSERT_EQ(deepmd_test::read_string(DP_DeepTensorCheckOK(model.get())), "");
  ASSERT_NE(atomic, nullptr);
  ASSERT_EQ(size, 9 * types.size());
  check(std::vector<double>(atomic, atomic + size), "polar");
}
