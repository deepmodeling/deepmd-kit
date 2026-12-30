// SPDX-License-Identifier: LGPL-3.0-or-later
#include "local_node_extent.h"

#include <algorithm>

namespace deepmd {
thread_local LocalNodeExtent::Bound LocalNodeExtent::current_{};
LocalNodeExtent::LocalNodeExtent(const void* counts,
                                 std::int64_t rows,
                                 Tally tally,
                                 Species* species)
    : previous_(current_) {
  current_ = {counts, rows, tally, species};
}
LocalNodeExtent::~LocalNodeExtent() { current_ = previous_; }
std::int64_t LocalNodeExtent::lookup(const void* counts,
                                     std::int64_t fallback) {
  return current_.counts && current_.counts == counts
             ? std::min(current_.rows, fallback)
             : fallback;
}
LocalNodeExtent::Tally LocalNodeExtent::tally(const void* counts) {
  return counts && counts == current_.counts ? current_.tally : Tally::Atomic;
}
LocalNodeExtent::Species* LocalNodeExtent::species(const void* counts) {
  return counts && counts == current_.counts ? current_.species : nullptr;
}

template <class Value>
thread_local const CanonicalBinding<Value>* CanonicalBinding<Value>::current_ =
    nullptr;

template <class Value>
CanonicalBinding<Value>::CanonicalBinding(const void* key, Value value)
    : key_(key), value_(value), previous_(current_) {
  current_ = this;
}

template <class Value>
CanonicalBinding<Value>::~CanonicalBinding() {
  current_ = previous_;
}

template <class Value>
Value CanonicalBinding<Value>::lookup(const void* key) {
  return current_ && key && current_->key_ == key ? current_->value_ : Value{};
}

template class CanonicalBinding<std::int32_t>;
template class CanonicalBinding<std::int64_t>;
template class CanonicalBinding<std::uint64_t>;
template class CanonicalBinding<bool>;
template class CanonicalBinding<double*>;
template class CanonicalBinding<CanonicalRetry*>;
template class CanonicalBinding<CanonicalWorkspace*>;
template class CanonicalBinding<DirectEdges*>;
template class CanonicalBinding<PairVirial*>;

}  // namespace deepmd
