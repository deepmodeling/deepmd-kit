// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "c_strings.h"
#include "deepmd.hpp"
#ifdef BUILD_PYTORCH
#include "deeppot_universal_test_common.h"
#endif

namespace {

using deepmd_test::read_string;

TEST(Summary, prefixes_each_line) {
  const std::string prefix = "rank 3 | ";
  const auto summary = read_string(DP_GetSummary(prefix.c_str()));
  EXPECT_EQ(summary, deepmd::hpp::get_summary(prefix));
  EXPECT_NE(summary.find("intra_op_parallelism_threads"), std::string::npos);
  EXPECT_NE(summary.find("inter_op_parallelism_threads"), std::string::npos);
  std::istringstream lines(summary);
  std::string line, unprefixed;
  while (std::getline(lines, line)) {
    ASSERT_EQ(line.find(prefix), 0u);
    unprefixed += line.substr(prefix.size()) + "\n";
  }
  EXPECT_EQ(unprefixed, read_string(DP_GetSummary(nullptr)));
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
  const auto message = read_string(DP_DeepPotCheckOK(dp.get()));
  EXPECT_NE(message.find("zero bytes"), std::string::npos) << message;
}

TEST(TestDeepmdException, null_handles_and_invalid_nlists_are_safe) {
  EXPECT_NE(read_string(DP_NlistCheckOK(nullptr)).find("null"),
            std::string::npos);
  EXPECT_NE(read_string(DP_DeepBaseModelCheckOK(nullptr)).find("null"),
            std::string::npos);
  EXPECT_NE(read_string(DP_DeepBaseModelDeviCheckOK(nullptr)).find("null"),
            std::string::npos);
  EXPECT_NE(read_string(DP_DeepPotCheckOK(nullptr)).find("null"),
            std::string::npos);
  EXPECT_NE(read_string(DP_DeepSpinCheckOK(nullptr)).find("null"),
            std::string::npos);
  EXPECT_NE(read_string(DP_DeepPotModelDeviCheckOK(nullptr)).find("null"),
            std::string::npos);
  EXPECT_NE(read_string(DP_DeepSpinModelDeviCheckOK(nullptr)).find("null"),
            std::string::npos);
  EXPECT_NE(read_string(DP_DeepTensorCheckOK(nullptr)).find("null"),
            std::string::npos);

  DP_NlistSetMask(nullptr, 0);
  DP_NlistSetMapping(nullptr, nullptr);
  EXPECT_DOUBLE_EQ(DP_DeepPotGetCutoff(nullptr), 0.0);
  EXPECT_EQ(DP_DeepBaseModelGetCitationKey(nullptr, 0), nullptr);
  EXPECT_EQ(DP_DeepSpinGetUseSpin(nullptr, nullptr, 0), -1);
  EXPECT_DOUBLE_EQ(DP_DeepTensorGetCutoff(nullptr), 0.0);
  EXPECT_EQ(DP_DeepTensorGetNumbTypes(nullptr), 0);
  EXPECT_EQ(DP_DeepTensorGetOutputDim(nullptr), 0);
  EXPECT_EQ(DP_DeepTensorGetNumbSelTypes(nullptr), 0);
  EXPECT_EQ(DP_DeepTensorGetSelTypes(nullptr), nullptr);
  EXPECT_EQ(DP_DeepTensorGetTypeMap(nullptr), nullptr);
  DP_DeepPotCompute2(nullptr, 1, 0, nullptr, nullptr, nullptr, nullptr, nullptr,
                     nullptr, nullptr, nullptr, nullptr, nullptr);
  double* atomic = reinterpret_cast<double*>(1);
  int size = 7;
  DP_DeepTensorComputeTensor(nullptr, 0, nullptr, nullptr, nullptr, &atomic,
                             &size);
  EXPECT_EQ(atomic, nullptr);
  EXPECT_EQ(size, 0);

  using NlistPtr = std::unique_ptr<DP_Nlist, decltype(&DP_DeleteNlist)>;
  NlistPtr neg(DP_NewNlist(-1, nullptr, nullptr, nullptr), DP_DeleteNlist);
  ASSERT_NE(neg, nullptr);
  EXPECT_FALSE(read_string(DP_NlistCheckOK(neg.get())).empty());
  NlistPtr missing(DP_NewNlist(2, nullptr, nullptr, nullptr), DP_DeleteNlist);
  ASSERT_NE(missing, nullptr);
  EXPECT_FALSE(read_string(DP_NlistCheckOK(missing.get())).empty());
  NlistPtr bad_comm(
      DP_NewNlist_comm(0, nullptr, nullptr, nullptr, 1, nullptr, nullptr,
                       nullptr, nullptr, nullptr, nullptr, nullptr, 1),
      DP_DeleteNlist);
  ASSERT_NE(bad_comm, nullptr);
  EXPECT_FALSE(read_string(DP_NlistCheckOK(bad_comm.get())).empty());
  NlistPtr bad_procs(
      DP_NewNlist_comm(0, nullptr, nullptr, nullptr, 0, nullptr, nullptr,
                       nullptr, nullptr, nullptr, nullptr, nullptr, 0),
      DP_DeleteNlist);
  ASSERT_NE(bad_procs, nullptr);
  EXPECT_FALSE(read_string(DP_NlistCheckOK(bad_procs.get())).empty());
  EXPECT_THROW(deepmd::hpp::InputNlist(2, nullptr, nullptr, nullptr),
               deepmd::hpp::deepmd_exception);
}

TEST(TestDeepmdException, failed_load_preserves_error_across_queries) {
  std::unique_ptr<DP_DeepPot, decltype(&DP_DeleteDeepPot)> dp(
      DP_NewDeepPot("_no_such_file.pt2"), DP_DeleteDeepPot);
  ASSERT_NE(dp, nullptr);
  const auto pot_err = read_string(DP_DeepPotCheckOK(dp.get()));
  ASSERT_FALSE(pot_err.empty());
  EXPECT_EQ(DP_DeepPotGetCanonicalSlab(dp.get()).hops, 0);
  EXPECT_EQ(DP_DeepBaseModelGetCitationKey(DP_DeepPotGetBase(dp.get()), 0),
            nullptr);
  EXPECT_EQ(read_string(DP_DeepPotCheckOK(dp.get())), pot_err);

  std::unique_ptr<DP_DeepSpin, decltype(&DP_DeleteDeepSpin)> ds(
      DP_NewDeepSpin("_no_such_file.pt2"), DP_DeleteDeepSpin);
  ASSERT_NE(ds, nullptr);
  const auto spin_err = read_string(DP_DeepSpinCheckOK(ds.get()));
  ASSERT_FALSE(spin_err.empty());
  EXPECT_EQ(DP_DeepSpinGetVirtualScale(ds.get()), nullptr);
  EXPECT_EQ(DP_DeepSpinGetUseSpin(ds.get(), nullptr, 0), 0);
  EXPECT_EQ(read_string(DP_DeepSpinCheckOK(ds.get())), spin_err);

  const char* models[] = {"_no_such_file.pt2"};
  std::unique_ptr<DP_DeepPotModelDevi, decltype(&DP_DeleteDeepPotModelDevi)>
      ens(DP_NewDeepPotModelDevi(models, 1), DP_DeleteDeepPotModelDevi);
  ASSERT_NE(ens, nullptr);
  const auto ens_err = read_string(DP_DeepPotModelDeviCheckOK(ens.get()));
  ASSERT_FALSE(ens_err.empty());
  EXPECT_FALSE(DP_DeepPotModelDeviHasLongRange(ens.get()));
  EXPECT_EQ(DP_DeepPotModelDeviGetDimChgSpin(ens.get()), 0);
  DP_DeepPotModelDeviSetChargeSpin(ens.get(), nullptr, 0);
  EXPECT_EQ(read_string(DP_DeepPotModelDeviCheckOK(ens.get())), ens_err);

  std::unique_ptr<DP_DeepTensor, decltype(&DP_DeleteDeepTensor)> dt(
      DP_NewDeepTensor("_no_such_file.pt2"), DP_DeleteDeepTensor);
  ASSERT_NE(dt, nullptr);
  const auto tensor_err = read_string(DP_DeepTensorCheckOK(dt.get()));
  ASSERT_FALSE(tensor_err.empty());
  EXPECT_EQ(read_string(DP_DeepTensorGetTypeMap(dt.get())), "");
  EXPECT_DOUBLE_EQ(DP_DeepTensorGetCutoff(dt.get()), 0.0);
  double* atomic = nullptr;
  int size = 0;
  DP_DeepTensorComputeTensor(dt.get(), 0, nullptr, nullptr, nullptr, &atomic,
                             &size);
  EXPECT_EQ(read_string(DP_DeepTensorCheckOK(dt.get())), tensor_err);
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
    const auto before = read_string(DP_DeepPotModelDeviCheckOK(dp.get()));
    ASSERT_FALSE(before.empty());
    DP_DeepPotModelDeviCompute2(dp.get(), frames, 1, nullptr, nullptr, nullptr,
                                nullptr, nullptr, nullptr, nullptr, nullptr,
                                nullptr, nullptr);
    const auto message = read_string(DP_DeepPotModelDeviCheckOK(dp.get()));
    EXPECT_NE(message, before);
    EXPECT_NE(message.find("exactly one frame"), std::string::npos) << message;
  }
  std::unique_ptr<DP_DeepSpinModelDevi, decltype(&DP_DeleteDeepSpinModelDevi)>
      spin(DP_NewDeepSpinModelDevi(models, 1), DP_DeleteDeepSpinModelDevi);
  ASSERT_NE(spin, nullptr);
  const auto before = read_string(DP_DeepSpinModelDeviCheckOK(spin.get()));
  ASSERT_FALSE(before.empty());
  DP_DeepSpinModelDeviComputeNListf2(
      spin.get(), 2, 1, nullptr, nullptr, nullptr, nullptr, 0, nullptr, 0,
      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
  const auto message = read_string(DP_DeepSpinModelDeviCheckOK(spin.get()));
  EXPECT_NE(message, before);
  EXPECT_NE(message.find("exactly one frame"), std::string::npos) << message;
}

#ifdef BUILD_PYTORCH
TEST(ChargeSpinHpp, base_views_follow_the_selected_model) {
  using namespace deepmd::hpp;
  const auto* path = DP_TEST_MODELS "/chg_spin.pt2";
  DeepPot target(DP_TEST_MODELS "/deeppot_sea.pt2");
  ASSERT_EQ(target.dim_chg_spin(), 0);
  DeepPot conditioned(path);
  static_cast<DeepBaseModel&>(target) = conditioned;
  EXPECT_EQ(target.dim_chg_spin(), 2);
  DeepPotModelDevi ensemble({path});
  EXPECT_EQ(static_cast<DeepBaseModelDevi&>(ensemble).dim_chg_spin(), 2);
}

TEST(ChargeSpinC, rejects_missing_values_for_a_conditioned_model) {
  std::unique_ptr<DP_DeepPot, decltype(&DP_DeleteDeepPot)> dp(
      DP_NewDeepPot(DP_TEST_MODELS "/chg_spin.pt2"), DP_DeleteDeepPot);
  ASSERT_NE(dp, nullptr);
  ASSERT_TRUE(read_string(DP_DeepPotCheckOK(dp.get())).empty());
  const int width = DP_DeepPotGetDimChgSpin(dp.get());
  ASSERT_GT(width, 0);
  DP_DeepPotSetChargeSpin(dp.get(), nullptr, width);
  const auto error = read_string(DP_DeepPotCheckOK(dp.get()));
  EXPECT_NE(error.find("null"), std::string::npos) << error;
  // Status inspection does not mutate the stored error; a later valid call
  // clears it.
  EXPECT_EQ(read_string(DP_DeepPotCheckOK(dp.get())), error);
  std::vector<double> condition(width, 0.0);
  if (width >= 2) {
    condition[1] = 1.0;
  }
  DP_DeepPotSetChargeSpin(dp.get(), condition.data(), width);
  EXPECT_EQ(read_string(DP_DeepPotCheckOK(dp.get())), "");

  deepmd::hpp::DeepPot wrapper(DP_TEST_MODELS "/chg_spin.pt2");
  EXPECT_THROW(wrapper.set_charge_spin({0.0}), deepmd::hpp::deepmd_exception);
  EXPECT_NO_THROW(wrapper.set_charge_spin(condition));
}

class ErrorLifecycleC : public ::testing::Test {
 protected:
  const std::vector<double>& coord = deepmd_test::deeppot_coord();
  const std::vector<int>& atype = deepmd_test::deeppot_atype();
  const std::vector<double>& box = deepmd_test::deeppot_box();
  std::unique_ptr<DP_Nlist, decltype(&DP_DeleteNlist)> failed_nl{
      DP_NewNlist(2, nullptr, nullptr, nullptr), DP_DeleteNlist};
};

TEST_F(ErrorLifecycleC, potential_recovers_after_invalid_list_and_output) {
  std::unique_ptr<DP_DeepPot, decltype(&DP_DeleteDeepPot)> dp(
      DP_NewDeepPot(DP_TEST_MODELS "/deeppot_sea_no_atomic_virial.pt2"),
      DP_DeleteDeepPot);
  ASSERT_EQ(read_string(DP_DeepPotCheckOK(dp.get())), "");

  double energy = 0.0;
  std::vector<double> force(18), virial(9), atom_virial(54);
  DP_DeepPotComputeNList2(dp.get(), 1, 6, coord.data(), atype.data(),
                          box.data(), 0, nullptr, 0, nullptr, nullptr, &energy,
                          force.data(), virial.data(), nullptr, nullptr);
  EXPECT_NE(read_string(DP_DeepPotCheckOK(dp.get())).find("neighbor list"),
            std::string::npos);

  ASSERT_NE(failed_nl, nullptr);
  const auto list_error = read_string(DP_NlistCheckOK(failed_nl.get()));
  ASSERT_FALSE(list_error.empty());
  DP_DeepPotComputeNList2(dp.get(), 1, 6, coord.data(), atype.data(),
                          box.data(), 0, failed_nl.get(), 0, nullptr, nullptr,
                          &energy, force.data(), virial.data(), nullptr,
                          nullptr);
  EXPECT_EQ(read_string(DP_DeepPotCheckOK(dp.get())), list_error);

  int ilist[1] = {0};
  int numneigh[1] = {1};
  int* firstneigh[1] = {nullptr};
  std::unique_ptr<DP_Nlist, decltype(&DP_DeleteNlist)> null_row(
      DP_NewNlist(1, ilist, numneigh, firstneigh), DP_DeleteNlist);
  ASSERT_EQ(read_string(DP_NlistCheckOK(null_row.get())), "");
  DP_DeepPotComputeNList2(dp.get(), 1, 6, coord.data(), atype.data(),
                          box.data(), 0, null_row.get(), 0, nullptr, nullptr,
                          &energy, force.data(), virial.data(), nullptr,
                          nullptr);
  EXPECT_NE(read_string(DP_DeepPotCheckOK(dp.get())).find("non-null"),
            std::string::npos);

  numneigh[0] = -1;
  DP_DeepPotComputeNList2(dp.get(), 1, 6, coord.data(), atype.data(),
                          box.data(), 0, null_row.get(), 0, nullptr, nullptr,
                          &energy, force.data(), virial.data(), nullptr,
                          nullptr);
  EXPECT_NE(read_string(DP_DeepPotCheckOK(dp.get())).find("nonnegative"),
            std::string::npos);

  DP_DeepPotCompute2(dp.get(), 1, 6, coord.data(), atype.data(), box.data(),
                     nullptr, nullptr, &energy, force.data(), virial.data(),
                     nullptr, atom_virial.data());
  EXPECT_NE(read_string(DP_DeepPotCheckOK(dp.get())).find("Atomic virial"),
            std::string::npos);

  energy = 0.0;
  DP_DeepPotCompute2(dp.get(), 1, 6, coord.data(), atype.data(), box.data(),
                     nullptr, nullptr, &energy, force.data(), virial.data(),
                     nullptr, nullptr);
  EXPECT_EQ(read_string(DP_DeepPotCheckOK(dp.get())), "");
  deepmd_test::universal::expect_reference(
      energy, force, virial, deepmd_test::sea_deeppot_ref(), 1e-10);
}

TEST(ErrorLifecycleSpin, recovers_after_short_query_buffer) {
  std::unique_ptr<DP_DeepSpin, decltype(&DP_DeleteDeepSpin)> ds(
      DP_NewDeepSpin(DP_TEST_MODELS "/deeppot_dpa_spin.pt2"),
      DP_DeleteDeepSpin);
  ASSERT_EQ(read_string(DP_DeepSpinCheckOK(ds.get())), "");
  int flags[3] = {};
  EXPECT_EQ(DP_DeepSpinGetUseSpin(ds.get(), flags, 0), -1);
  EXPECT_FALSE(read_string(DP_DeepSpinCheckOK(ds.get())).empty());
  EXPECT_EQ(DP_DeepSpinGetUseSpin(ds.get(), flags, 3), 3);
  EXPECT_EQ(read_string(DP_DeepSpinCheckOK(ds.get())), "");
}

TEST_F(ErrorLifecycleC, tensor_recovers_after_invalid_list) {
  const auto list_error = read_string(DP_NlistCheckOK(failed_nl.get()));
  ASSERT_FALSE(list_error.empty());
  std::unique_ptr<DP_DeepTensor, decltype(&DP_DeleteDeepTensor)> dt(
      DP_NewDeepTensor(DP_TEST_MODELS "/deeptensor_polar.pt2"),
      DP_DeleteDeepTensor);
  ASSERT_EQ(read_string(DP_DeepTensorCheckOK(dt.get())), "");
  double* atomic = nullptr;
  int size = 0;
  DP_DeepTensorComputeTensorNList(dt.get(), 6, coord.data(), atype.data(),
                                  box.data(), 0, nullptr, &atomic, &size);
  EXPECT_EQ(atomic, nullptr);
  EXPECT_EQ(size, 0);
  EXPECT_NE(read_string(DP_DeepTensorCheckOK(dt.get())).find("neighbor list"),
            std::string::npos);
  DP_DeepTensorComputeTensorNList(dt.get(), 6, coord.data(), atype.data(),
                                  box.data(), 0, failed_nl.get(), &atomic,
                                  &size);
  EXPECT_EQ(read_string(DP_DeepTensorCheckOK(dt.get())), list_error);
  DP_DeepTensorComputeTensor(dt.get(), 6, coord.data(), atype.data(),
                             box.data(), &atomic, &size);
  std::unique_ptr<double[], decltype(&DP_DeleteDouble)> owned_atomic(
      atomic, DP_DeleteDouble);
  EXPECT_EQ(read_string(DP_DeepTensorCheckOK(dt.get())), "");
  EXPECT_NE(atomic, nullptr);
  EXPECT_EQ(size, 54);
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
}

}  // namespace
