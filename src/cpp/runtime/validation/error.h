// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <deepmd/c_api.h>

#include <stdexcept>
#include <string>

namespace deepmd {

struct Failure : std::runtime_error {
  Failure(DP_Status status, const std::string& message, uint64_t bytes = 0)
      : std::runtime_error(message), status(status), bytes(bytes) {}
  DP_Status status;
  uint64_t bytes;
};

inline void require(bool condition, const char* message) {
  if (!condition) {
    throw Failure(DP_INVALID_ARGUMENT, message);
  }
}

inline void verify(bool condition, const std::string& message) {
  if (!condition) {
    throw Failure(DP_INVALID_PROGRAM, message);
  }
}

}  // namespace deepmd
