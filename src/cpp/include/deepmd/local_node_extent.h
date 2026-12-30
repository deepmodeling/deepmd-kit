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
  // The first three requests include forces. Energy-only evaluations have
  // no coordinate adjoints. An unbound caller receives the archive outputs.
  // None requests forces without virials.
  enum class Tally { None = 0, Global = 1, Atomic = 2, EnergyOnly = 3 };

  static constexpr bool forces(Tally request) {
    return request != Tally::EnergyOnly;
  }
  static constexpr bool stress(Tally request) {
    return request == Tally::Global || request == Tally::Atomic;
  }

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
                  Tally tally = Tally::Atomic,
                  Species* species = nullptr);
  ~LocalNodeExtent();
  LocalNodeExtent(const LocalNodeExtent&) = delete;
  LocalNodeExtent& operator=(const LocalNodeExtent&) = delete;

  static std::int64_t lookup(const void* counts, std::int64_t fallback);

  static Tally tally(const void* counts);
  static Species* species(const void* counts);

 private:
  struct Bound {
    std::int64_t rows;
    Tally tally;
    Species* species;
  };
  using Binding = detail::BindingScope<Bound>;
  Binding binding_;
};

// Canonical storage has an independent lifetime from the node bound.
// The binding borrows the model's workspace only for this call and only
// for the exact count tensor that enters the frozen operator.
struct CanonicalWorkspace {
  struct Storage {
    virtual ~Storage() = default;
  };
  // The descriptor and field solver share a session but have independent
  // memory budgets. A captured execution can borrow both allocations.
  std::unique_ptr<Storage> storage;
  std::unique_ptr<Storage> field;
  std::int64_t panel_bytes = 0;
  std::int64_t row_bound = 0;
  // Replicas share one panel size across distinct workspace lifetimes.
  bool replicated = false;
  // A geometry change can reuse storage but invalidates its layout.
  bool ready = false;
  bool replayable = true;

  bool allocated() const { return storage || field; }

  // Retain the allocation and its row bound across geometry changes.
  void invalidate_layout() {
    ready = false;
    panel_bytes = 0;
    replayable = true;
  }

  using Binding = CanonicalBinding<CanonicalWorkspace*>;
};
}  // namespace deepmd
