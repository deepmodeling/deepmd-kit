// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <cstdio>
#include <fstream>
#include <string>

#include "DeepPot.h"
#include "errors.h"

TEST(TestDeepmdException, deepmdexception_nofile_deeppot) {
  ASSERT_THROW(deepmd::DeepPot("_no_such_file.pt2"), deepmd::deepmd_exception);
}

TEST(TestDeepmdException, deepmdexception_nofile_deeppotmodeldevi) {
  ASSERT_THROW(
      deepmd::DeepPotModelDevi({"_no_such_file.pt2", "_no_such_file.pt2"}),
      deepmd::deepmd_exception);
}

#ifdef BUILD_PYTORCH
TEST(TestPotentialModelParser, load_nonexistent_file) {
  deepmd::DeepPot dp;
  EXPECT_THROW(dp.init("nonexistent_model.pt2"), deepmd::deepmd_exception);
}

TEST(TestPotentialModelParser, load_invalid_zip) {
  std::string tmpfile = "test_invalid.pt2";
  {
    std::ofstream ofs(tmpfile, std::ios::binary);
    ASSERT_TRUE(ofs.is_open()) << "Failed to create temp file";
    ofs << "not a zip file at all";
  }
  deepmd::DeepPot dp;
  EXPECT_THROW(dp.init(tmpfile), deepmd::deepmd_exception);
  std::remove(tmpfile.c_str());
}

TEST(TestPotentialModelParser, load_tiny_file) {
  std::string tmpfile = "test_tiny.pt2";
  {
    std::ofstream ofs(tmpfile, std::ios::binary);
    ASSERT_TRUE(ofs.is_open()) << "Failed to create temp file";
    ofs << "abc";
  }
  deepmd::DeepPot dp;
  EXPECT_THROW(dp.init(tmpfile), deepmd::deepmd_exception);
  std::remove(tmpfile.c_str());
}
#endif
