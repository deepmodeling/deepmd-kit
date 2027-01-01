// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cstdlib>
#include <fstream>
#include <string>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace deepmd {

// The producer, operator and replay owner append records to the same
// device trace. Sampling is restricted to geometry and policy transitions.
inline bool canonical_profiling() {
  const char* prefix = std::getenv("DP_PROFILER");
  return prefix && *prefix;
}

inline std::ofstream canonical_profile(int device) {
  const char* prefix = std::getenv("DP_PROFILER");
  if (!prefix || !*prefix) {
    return {};
  }
  // Different ranks can use the same CUDA ordinal on a shared filesystem.
#ifdef _WIN32
  const char* host = std::getenv("COMPUTERNAME");
  const int pid = _getpid();
#else
  char name[256]{};
  const char* host = gethostname(name, sizeof(name) - 1) == 0 ? name : nullptr;
  const auto pid = getpid();
#endif
  return std::ofstream(std::string(prefix) + "." + (host ? host : "unknown") +
                           "." + std::to_string(pid) + ".gpu" +
                           std::to_string(device) + ".log",
                       std::ios::app);
}

}  // namespace deepmd
