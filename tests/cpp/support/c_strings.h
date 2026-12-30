// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <memory>
#include <stdexcept>
#include <string>

#include "c_api.h"

namespace deepmd_test {

inline std::string read_string(const char* value) {
  if (!value) {
    throw std::runtime_error("The C API returned a null string.");
  }
  const std::unique_ptr<const char, decltype(&DP_DeleteChar)> text(
      value, DP_DeleteChar);
  return std::string(text.get());
}

}  // namespace deepmd_test
