// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <filesystem>
#include <string>

#include "common.h"
#include "file_sample.h"

using deepmd_test::FileSample;

TEST_F(FileSample, preserves_embedded_null_and_trailing_whitespace) {
  ASSERT_NO_FATAL_FAILURE(write(bytes));
  std::string content;
  deepmd::read_file_to_string(path, content);
  EXPECT_EQ(content, bytes);
  ASSERT_TRUE(std::filesystem::remove(path));
  EXPECT_THROW(deepmd::read_file_to_string(path, content),
               deepmd::deepmd_exception);
}
