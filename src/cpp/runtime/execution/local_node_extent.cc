// SPDX-License-Identifier: LGPL-3.0-or-later
#include "local_node_extent.h"

#include <algorithm>

namespace deepmd {
namespace detail {

template <class Value>
thread_local
    typename BindingScope<Value>::Entry BindingScope<Value>::current_{};

template <class Value>
BindingScope<Value>::BindingScope(const void* key, Value value)
    : previous_(current_) {
  current_ = {key, value};
}

template <class Value>
BindingScope<Value>::~BindingScope() {
  current_ = previous_;
}

template <class Value>
const Value* BindingScope<Value>::lookup(const void* key) {
  return key && key == current_.key ? &current_.value : nullptr;
}

}  // namespace detail

LocalNodeExtent::LocalNodeExtent(const void* counts,
                                 std::int64_t rows,
                                 Tally tally,
                                 Species* species)
    : binding_(counts, {rows, tally, species}) {}

LocalNodeExtent::~LocalNodeExtent() = default;

std::int64_t LocalNodeExtent::lookup(const void* counts,
                                     std::int64_t fallback) {
  const auto* bound = Binding::lookup(counts);
  return bound ? std::min(bound->rows, fallback) : fallback;
}

LocalNodeExtent::Tally LocalNodeExtent::tally(const void* counts) {
  const auto* bound = Binding::lookup(counts);
  return bound ? bound->tally : Tally::Atomic;
}

LocalNodeExtent::Species* LocalNodeExtent::species(const void* counts) {
  const auto* bound = Binding::lookup(counts);
  return bound ? bound->species : nullptr;
}

template <class Value>
CanonicalBinding<Value>::CanonicalBinding(const void* key, Value value)
    : value_(value), binding_(key, &value_) {}

template <class Value>
CanonicalBinding<Value>::~CanonicalBinding() = default;

template <class Value>
Value CanonicalBinding<Value>::lookup(const void* key) {
  const auto* bound = detail::BindingScope<const Value*>::lookup(key);
  return bound ? **bound : Value{};
}

template class CanonicalBinding<std::int32_t>;
template class CanonicalBinding<std::int64_t>;
template class CanonicalBinding<std::uint64_t>;
template class CanonicalBinding<bool>;
template class CanonicalBinding<double*>;
template class CanonicalBinding<CanonicalRetry*>;
template class CanonicalBinding<CanonicalWorkspace*>;

}  // namespace deepmd
