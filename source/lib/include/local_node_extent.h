// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cstdint>

namespace deepmd {
// A frozen AOT model passes the device count tensor through to the fused
// operator. Associate a host launch bound with that exact input for this call.
class LocalNodeExtent {
 public:
  LocalNodeExtent(const void* counts, std::int64_t rows);
  ~LocalNodeExtent();
  LocalNodeExtent(const LocalNodeExtent&) = delete;
  LocalNodeExtent& operator=(const LocalNodeExtent&) = delete;

  static std::int64_t lookup(const void* counts, std::int64_t fallback);

 private:
  struct Bound {
    const void* counts;
    std::int64_t rows;
  };
  const Bound previous_;
  static thread_local Bound current_;
};

// Request a second endpoint tally from the operator in a frozen graph.
// Match the exact edge buffer, including when models are called recursively.
class PairVirial {
 public:
  PairVirial(const void* edges, double* output);
  ~PairVirial();
  PairVirial(const PairVirial&) = delete;
  PairVirial& operator=(const PairVirial&) = delete;
  static PairVirial* lookup(const void* edges);

  double* const output;
  bool written = false;

 private:
  const void* const edges_;
  PairVirial* const previous_;
  static thread_local PairVirial* current_;
};
}  // namespace deepmd
