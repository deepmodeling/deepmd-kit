// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cstdint>

namespace deepmd {
namespace detail {

// Only the innermost binding is visible. Store the previous entry in the
// calling scope so nesting requires no allocation, including on an empty rank.
template <class Value>
class BindingScope {
 public:
  BindingScope(const void* key, Value value);
  ~BindingScope();
  BindingScope(const BindingScope&) = delete;
  BindingScope& operator=(const BindingScope&) = delete;

  static const Value* lookup(const void* key);

 private:
  struct Entry {
    const void* key;
    Value value;
  };
  const Entry previous_;
  static thread_local Entry current_;
};

}  // namespace detail

// A binding supplies host metadata for an argument during a single
// synchronous submission. Only an exact pointer match can use that value.
// The library owns the thread-local scope across producer and backend DSOs.
template <class Value>
class CanonicalBinding {
 public:
  CanonicalBinding(const void* key, Value value);
  ~CanonicalBinding();
  CanonicalBinding(const CanonicalBinding&) = delete;
  CanonicalBinding& operator=(const CanonicalBinding&) = delete;

  static Value lookup(const void* key);

 private:
  const Value value_;
  detail::BindingScope<const Value*> binding_;
};

// A zero limit denotes an arbitrary CSR. A producer with a proven
// maximum degree associates it with the destination row pointer.
using CanonicalRowBound = CanonicalBinding<std::int64_t>;

// A producer binds the immutable plan generation to the address of its
// DP_HaloExchange while all captured buffers, extents, callback arguments,
// mapped types and force return settings stay fixed. Before any of them
// changes, all participating ranks leave the fixed layout together.
// A zero generation requests per-step checks.
using CanonicalHaloEpoch = CanonicalBinding<std::uint64_t>;

// All participants bind the same decision to the DP_HaloExchange. When
// enabled, the step consumes only the owned prefix of the folded forces.
using CanonicalForceFold = CanonicalBinding<bool>;

// The positive number of owned entries in a DP_HaloExchange demand mask
// whose -1 entries certify receivers with only owned candidate sources.
using CanonicalInterior = CanonicalBinding<std::int32_t>;

// A transient batch can report its peak workspace fraction to the caller.
// Zero means no estimate. A full budget discourages further batch growth.
using CanonicalWorkspaceFraction = CanonicalBinding<double*>;

// One collective vote covers an attempted evaluation. Eager paths can
// validate before exchanging rows. A graph replay leaves the vote to its
// producer, which commits the buffered outputs only after all ranks agree.
class CanonicalRetry {
 public:
  using Binding = CanonicalBinding<CanonicalRetry*>;
  using Vote = bool (*)(void*, bool);

  CanonicalRetry(void* context, Vote vote) : context_(context), vote_(vote) {}

  bool overflow(bool stream_complete = false) {
    if (state_ == Pending) {
      state_ = vote_(context_, stream_complete) ? Rejected : Accepted;
    }
    return state_ == Rejected;
  }

  // The repeated submission uses a proven upper bound on every rank.
  void repeat() { state_ = Repeated; }
  bool repeated() const { return state_ == Repeated; }

 private:
  enum State { Pending, Accepted, Rejected, Repeated };
  void* context_;
  Vote vote_;
  State state_ = Pending;
};

}  // namespace deepmd
