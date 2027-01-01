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

// A bound demand mask uses -1 in its owned prefix for receivers that
// read only owned sources. The bound value is the length of this prefix.
using CanonicalInterior = CanonicalBinding<std::int32_t>;

// A transient batch can report its peak workspace fraction to the caller.
// Zero means no estimate. A full budget discourages further batch growth.
using CanonicalWorkspaceFraction = CanonicalBinding<double*>;

}  // namespace deepmd
