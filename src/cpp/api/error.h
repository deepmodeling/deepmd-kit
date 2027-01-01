// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <deepmd/c_api.h>

#include <algorithm>
#include <cstring>
#include <new>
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

inline DP_Status report(DP_Error* error,
                        DP_Status status,
                        const char* message,
                        uint64_t bytes = 0) noexcept {
  if (error) {
    error->required = std::strlen(message) + 1;
    error->required_bytes = bytes;
    if (error->message && error->capacity) {
      const auto n = std::min(error->capacity, error->required) - 1;
      std::memcpy(error->message, message, n);
      error->message[n] = '\0';
    }
  }
  return status;
}

// No C++ exception, including one from a third-party runner, crosses the ABI.
template <typename Function>
DP_Status checked(DP_Error* error,
                  Function operation,
                  DP_Status fallback = DP_RUNTIME_ERROR) noexcept {
  try {
    operation();
    return DP_OK;
  } catch (const Failure& failure) {
    return report(error, failure.status, failure.what(), failure.bytes);
  } catch (const std::bad_alloc& failure) {
    return report(error, DP_OUT_OF_MEMORY, failure.what());
  } catch (const std::exception& failure) {
    return report(error, fallback, failure.what());
  } catch (...) {
    return report(error, DP_RUNTIME_ERROR, "Unknown native runtime failure.");
  }
}

}  // namespace deepmd
