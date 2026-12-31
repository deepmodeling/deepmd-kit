// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <string>

#include "DeepPot.h"
#include "errors.h"
#include "file_sample.h"

#ifdef BUILD_PYTORCH
#include "model_test_utils.h"
#endif

using deepmd_test::FileSample;

TEST_F(FileSample, construction_failure_raises_deepmd_exception) {
  deepmd::DeepPot model;
  deepmd::DeepPotModelDevi ensemble;
#ifdef BUILD_PYTORCH
  const auto missing = "Cannot open .pt2 package: " + path;
  deepmd_test::expect_error([&] { model.init(path); }, missing);
  deepmd_test::expect_error(
      [&] { ensemble.init({DP_TEST_MODELS "/deeppot_sea.pt2", path}); },
      missing);
  EXPECT_THROW(ensemble.cutoff(), deepmd::deepmd_exception);
  ASSERT_NO_FATAL_FAILURE(write("not a zip file"));
  EXPECT_THROW(model.init(path), deepmd::deepmd_exception);
#else
  EXPECT_THROW(model.init(path), deepmd::deepmd_exception);
  EXPECT_THROW(ensemble.init({path}), deepmd::deepmd_exception);
#endif
}
