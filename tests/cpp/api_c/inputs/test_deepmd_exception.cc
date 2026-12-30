// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "c_api.h"
#include "deepmd.hpp"

namespace {

std::string read_error(const char* error) {
  const std::string message(error);
  DP_DeleteChar(error);
  return message;
}

TEST(TestDeepmdException, deepmdexception_nofile) {
  ASSERT_THROW(deepmd::hpp::DeepPot("_no_such_file.pt2"),
               deepmd::hpp::deepmd_exception);
}

TEST(TestDeepmdException, invalid_content_length_is_reported_on_the_handle) {
  std::unique_ptr<DP_DeepPot, decltype(&DP_DeleteDeepPot)> dp(
      DP_NewDeepPotWithParam2("_no_such_file.pt2", 0, "abc", -1),
      DP_DeleteDeepPot);
  ASSERT_NE(dp, nullptr);
  const auto message = read_error(DP_DeepPotCheckOK(dp.get()));
  EXPECT_NE(message.find("zero bytes"), std::string::npos) << message;
}

#ifdef BUILD_PYTORCH
TEST(TestDeepmdException,
     copied_model_survives_retry_and_original_destruction) {
  deepmd::hpp::DeepPot copy;
  {
    deepmd::hpp::DeepPot model;
    ASSERT_THROW(model.init("_no_such_file.pt2"),
                 deepmd::hpp::deepmd_exception);
    model.init(DP_TEST_MODELS "/deeppot_sea.pt2");
    copy = model;
  }
  std::string types;
  copy.get_type_map(types);
  EXPECT_EQ(types, "O H");
  EXPECT_DOUBLE_EQ(copy.cutoff(), 6.0);
}
#endif

// The model handles carry a load error. A subsequent invalid request must
// report its own frame error before accessing the model or any input array.
TEST(ModelDeviationC, validates_frame_count_before_reading_inputs) {
  const char* models[] = {"_no_such_file.pt2"};
  for (int frames : {-1, 0, 2}) {
    SCOPED_TRACE(frames);
    std::unique_ptr<DP_DeepPotModelDevi, decltype(&DP_DeleteDeepPotModelDevi)>
        dp(DP_NewDeepPotModelDevi(models, 1), DP_DeleteDeepPotModelDevi);
    ASSERT_NE(dp, nullptr);
    const auto before = read_error(DP_DeepPotModelDeviCheckOK(dp.get()));
    ASSERT_FALSE(before.empty());
    DP_DeepPotModelDeviCompute2(dp.get(), frames, 1, nullptr, nullptr, nullptr,
                                nullptr, nullptr, nullptr, nullptr, nullptr,
                                nullptr, nullptr);
    const auto message = read_error(DP_DeepPotModelDeviCheckOK(dp.get()));
    EXPECT_NE(message, before);
    EXPECT_NE(message.find("exactly one frame"), std::string::npos) << message;
  }
  std::unique_ptr<DP_DeepSpinModelDevi, decltype(&DP_DeleteDeepSpinModelDevi)>
      spin(DP_NewDeepSpinModelDevi(models, 1), DP_DeleteDeepSpinModelDevi);
  ASSERT_NE(spin, nullptr);
  const auto before = read_error(DP_DeepSpinModelDeviCheckOK(spin.get()));
  ASSERT_FALSE(before.empty());
  DP_DeepSpinModelDeviComputeNListf2(
      spin.get(), 2, 1, nullptr, nullptr, nullptr, nullptr, 0, nullptr, 0,
      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
  const auto message = read_error(DP_DeepSpinModelDeviCheckOK(spin.get()));
  EXPECT_NE(message, before);
  EXPECT_NE(message.find("exactly one frame"), std::string::npos) << message;
}

#ifdef BUILD_PYTORCH
TEST(ChargeSpinC, rejects_missing_values_for_a_conditioned_model) {
  std::unique_ptr<DP_DeepPot, decltype(&DP_DeleteDeepPot)> dp(
      DP_NewDeepPot(DP_TEST_MODELS "/chg_spin.pt2"), DP_DeleteDeepPot);
  ASSERT_NE(dp, nullptr);
  ASSERT_TRUE(read_error(DP_DeepPotCheckOK(dp.get())).empty());
  const int width = DP_DeepPotGetDimChgSpin(dp.get());
  ASSERT_GT(width, 0);
  DP_DeepPotSetChargeSpin(dp.get(), nullptr, width);
  const auto error = read_error(DP_DeepPotCheckOK(dp.get()));
  EXPECT_NE(error.find("null"), std::string::npos) << error;
}
#endif

TEST(TestInputNlist, move_assignment_transfers_c_handle) {
  deepmd::hpp::InputNlist source;
  DP_Nlist* source_handle = source.nl;
  deepmd::hpp::InputNlist target;

  target = std::move(source);

  EXPECT_EQ(target.nl, source_handle);
  EXPECT_EQ(source.nl, nullptr);
}

TEST(ChargeSpinHpp, frame_layout_and_defaults) {
  using deepmd::hpp::validate_charge_spin;
  std::vector<double> tiled;
  const std::vector<double> frames = {1.0, 2.0, 3.0, 4.0};
  EXPECT_EQ(validate_charge_spin(frames, 2, 2, tiled), frames.data());
  EXPECT_TRUE(tiled.empty());
  EXPECT_EQ(validate_charge_spin({}, 2, 3, tiled), nullptr);
  EXPECT_EQ(validate_charge_spin(frames, 0, 1, tiled), nullptr);
  EXPECT_THROW(validate_charge_spin({1., 2., 3.}, 2, 2, tiled),
               deepmd::hpp::deepmd_exception);
  const auto* values = validate_charge_spin({1., 2.}, 2, 3, tiled);
  EXPECT_EQ(values, tiled.data());
  EXPECT_EQ(tiled, (std::vector<double>{1., 2., 1., 2., 1., 2.}));
}

}  // namespace
