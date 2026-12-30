// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <filesystem>
#include <memory>
#include <string>

#include "c_api.h"
#include "deepmd.hpp"
#include "file_sample.h"

using deepmd_test::FileSample;

TEST_F(FileSample, c_api_preserves_exact_bytes) {
  ASSERT_NO_FATAL_FAILURE(write(bytes));
  int size = 0;
  std::unique_ptr<const char, decltype(&DP_DeleteChar)> content(
      DP_ReadFileToChar2(path.c_str(), &size), DP_DeleteChar);

  ASSERT_NE(content, nullptr);
  ASSERT_GE(size, 0);
  EXPECT_EQ(size, bytes.size());
  EXPECT_EQ(std::string(content.get(), size), bytes);
  std::string text;
  deepmd::hpp::read_file_to_string(path, text);
  EXPECT_EQ(text, bytes);
  ASSERT_NO_FATAL_FAILURE(write(""));
  deepmd::hpp::read_file_to_string(path, text);
  EXPECT_TRUE(text.empty());
  EXPECT_THROW(deepmd::hpp::read_file_to_string(directory.string(), text),
               deepmd::hpp::deepmd_exception);
  ASSERT_TRUE(std::filesystem::remove(path));
  EXPECT_THROW(deepmd::hpp::read_file_to_string(path, text),
               deepmd::hpp::deepmd_exception);
}

TEST_F(FileSample, legacy_c_api_preserves_trailing_whitespace) {
  const std::string text = "hello world \n";
  ASSERT_NO_FATAL_FAILURE(write(text));
  std::unique_ptr<const char, decltype(&DP_DeleteChar)> content(
      DP_ReadFileToChar(path.c_str()), DP_DeleteChar);

  ASSERT_NE(content, nullptr);
  EXPECT_EQ(std::string(content.get()), text);
}
