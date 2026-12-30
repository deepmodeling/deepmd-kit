// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <random>
#include <string>

namespace deepmd_test {

class FileSample : public ::testing::Test {
 protected:
  const std::string bytes{"hello\0world \n", 13};
  const std::filesystem::path directory =
      std::filesystem::temp_directory_path() /
      ("deepmd-" + std::to_string(std::random_device{}()));
  const std::string path = (directory / "sample.pt2").string();

  void SetUp() override {
    created = std::filesystem::create_directory(directory);
    ASSERT_TRUE(created);
  }

  void write(const std::string& contents) {
    std::ofstream out(path, std::ios::binary);
    out.write(contents.data(), contents.size());
    out.close();
    ASSERT_TRUE(out) << path;
  }

  void TearDown() override {
    if (created) {
      std::filesystem::remove(path);
      EXPECT_TRUE(std::filesystem::remove(directory));
    }
  }

 private:
  bool created = false;
};

}  // namespace deepmd_test
