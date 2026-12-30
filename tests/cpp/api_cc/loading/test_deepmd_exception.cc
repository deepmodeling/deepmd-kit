// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <string>

#include "DeepPot.h"
#include "errors.h"
#include "file_sample.h"

TEST(TestDeepmdException, deepmdexception_nofile_deeppot) {
  ASSERT_THROW(deepmd::DeepPot("_no_such_file.pt2"), deepmd::deepmd_exception);
}

TEST(TestDeepmdException, deepmdexception_nofile_deeppotmodeldevi) {
  ASSERT_THROW(
      deepmd::DeepPotModelDevi({"_no_such_file.pt2", "_no_such_file.pt2"}),
      deepmd::deepmd_exception);
}

#ifdef BUILD_PYTORCH
using deepmd_test::FileSample;

TEST_F(FileSample, rejects_invalid_archives) {
  for (const auto* contents : {"not a zip file at all", "abc"}) {
    SCOPED_TRACE(contents);
    ASSERT_NO_FATAL_FAILURE(write(contents));
    deepmd::DeepPot dp;
    EXPECT_THROW(dp.init(path), deepmd::deepmd_exception);
  }
}
#endif
