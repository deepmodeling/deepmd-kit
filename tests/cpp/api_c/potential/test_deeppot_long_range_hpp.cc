// SPDX-License-Identifier: LGPL-3.0-or-later
// The C API loads the latent-charge model from gen_dpa4c_long_range.py.
#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "deepmd.hpp"
#include "long_range_fixture.h"

namespace {
using namespace deepmd_test::long_range;
constexpr const char* kShortRangeModelPath = DP_TEST_MODELS "/deeppot_sea.pt2";

TEST(TestInferDeepPotLongRangeHPP, nopbc) {
  deepmd::hpp::DeepPot model(kModelPath);
  ASSERT_TRUE(model.has_long_range());
  EXPECT_EQ(model.canonical_slab().hops, 0);
  deepmd_test::ExpectedRef file;
  file.load(kRefPath);
  const auto expected = deepmd_test::universal::read_reference(file, "default");
  check_cluster<double>(model, expected);
  check_cluster<float>(model, expected);
}

TEST(TestInferDeepPotModelDeviLongRangeHPP, has_long_range) {
  using deepmd::hpp::DeepPotModelDevi;
  const DeepPotModelDevi short_range(
      {kShortRangeModelPath, kShortRangeModelPath});
  EXPECT_FALSE(short_range.has_long_range());

  // The long-range model has a 4 angstrom local cutoff. The shared list
  // must cover the 6 angstrom neighborhood of the short-range model.
  const std::vector<std::string> orders[] = {
      {kShortRangeModelPath, kModelPath}, {kModelPath, kShortRangeModelPath}};
  for (const auto& paths : orders) {
    const DeepPotModelDevi mixed(paths);
    EXPECT_TRUE(mixed.has_long_range());
    EXPECT_DOUBLE_EQ(mixed.cutoff(), short_range.cutoff());
  }
}

}  // namespace
