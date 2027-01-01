// SPDX-License-Identifier: LGPL-3.0-or-later
#include <deepmd/deepmd.hpp>
#include <iostream>
#include <string>

int main(int, char** argv) {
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
