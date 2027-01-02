// SPDX-License-Identifier: LGPL-3.0-or-later
#include <deepmd/deepmd.hpp>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
  if (argc == 2) {
    const char* expected = DP_BUILD_ID;
    std::string other = argv[1];
    if (!expected || other.size() != 40 || other != expected) {
      std::cerr << "SDK target and installed build record disagree\n";
      return 1;
    }
    other.front() = other.front() == '0' ? '1' : '0';
    if (dp_initialize(DP_ABI_VERSION, other.c_str(), nullptr) !=
            DP_BUILD_MISMATCH ||
        dp_initialize(DP_ABI_VERSION, expected, nullptr) != DP_OK) {
      std::cerr << "Loaded library failed SDK build identification\n";
      return 1;
    }
  }

  // The test executable is a readable non-archive, and cannot have children.
  const std::string file = argv[0];
  for (const auto& path : {file + "/missing.pt2", file}) {
    try {
      deepmd::Program program(path);
      std::cerr << "Unexpectedly opened " << path << '\n';
      return 1;
    } catch (const deepmd::Error& error) {
      if (error.status != DP_INVALID_PROGRAM || !*error.what()) {
        std::cerr << "Unexpected status " << error.status << " for " << path
                  << ": " << error.what() << '\n';
        return 1;
      }
    }
  }
  return 0;
}
