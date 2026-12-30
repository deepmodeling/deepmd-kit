// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <string>

#include "DeepPot.h"
#include "errors.h"

TEST(TestDeepmdException, deepmdexception) {
  std::string expected_error_message = "DeePMD-kit Error: unittest";
  try {
    throw deepmd::deepmd_exception("unittest");
  } catch (deepmd::deepmd_exception& ex) {
    EXPECT_STREQ(expected_error_message.c_str(), ex.what());
  }
}

TEST(TestDeepmdException, deepmdexception_nofile_deeppot) {
  ASSERT_THROW(deepmd::DeepPot("_no_such_file.pt2"), deepmd::deepmd_exception);
}

TEST(TestDeepmdException, deepmdexception_nofile_deeppotmodeldevi) {
  ASSERT_THROW(
      deepmd::DeepPotModelDevi({"_no_such_file.pt2", "_no_such_file.pt2"}),
      deepmd::deepmd_exception);
}
