// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <cstdio>
#include <fstream>
#include <string>

#include "common.h"

TEST(TestReadFileToString, preserves_embedded_null_and_trailing_whitespace) {
  const std::string name = "test_read_file_to_string.bin";
  const std::string expected("a\0b \n", 5);
  {
    std::ofstream output(name, std::ios::binary);
    ASSERT_TRUE(output.write(expected.data(), expected.size()));
  }
  std::string content;
  deepmd::read_file_to_string(name, content);
  EXPECT_EQ(content, expected);
  ASSERT_EQ(std::remove(name.c_str()), 0);
  EXPECT_THROW(deepmd::read_file_to_string(name, content),
               deepmd::deepmd_exception);
}
