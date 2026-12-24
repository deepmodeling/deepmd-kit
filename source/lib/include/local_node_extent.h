// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "canonical_binding.h"

namespace deepmd {
// A frozen AOT model passes the device count tensor through to the fused
// operator. Associate a host launch bound with that exact input for this call.
class LocalNodeExtent {
 public:
  enum class Virial { None, Global, Atomic };

  // Immutable host facts for a frozen evaluation. Each model owns its
  // device tables. An empty mapping requests dynamic device dispatch.
  struct Species {
    std::vector<std::int64_t> types;
    std::int64_t generation = 0;
    struct Tables {
      virtual ~Tables() = default;
    };
    std::unique_ptr<Tables> tables;
  };

  LocalNodeExtent(const void* counts,
                  std::int64_t rows,
                  Virial virial = Virial::Atomic,
                  Species* species = nullptr);
  ~LocalNodeExtent();
  LocalNodeExtent(const LocalNodeExtent&) = delete;
  LocalNodeExtent& operator=(const LocalNodeExtent&) = delete;

  static std::int64_t lookup(const void* counts, std::int64_t fallback);

  static Virial virial(const void* counts);
  static Species* species(const void* counts);

 private:
  struct Bound {
    const void* counts;
    std::int64_t rows;
    Virial virial;
    Species* species;
  };
  const Bound previous_;
  static thread_local Bound current_;
};

// Canonical storage has an independent lifetime from the node bound.
// The binding borrows the model's workspace only for this call and only
// for the exact count tensor that enters the frozen operator.
struct CanonicalWorkspace {
  struct Storage {
    virtual ~Storage() = default;
  };
  std::unique_ptr<Storage> storage;
  std::int64_t panel_bytes = 0;
  std::int64_t row_bound = 0;
  // Replicas share one panel size across distinct workspace lifetimes.
  bool replicated = false;
  // A geometry change can reuse storage but invalidates its layout.
  bool ready = false;
  bool replayable = true;

  using Binding = CanonicalBinding<CanonicalWorkspace*>;
};
}  // namespace deepmd
