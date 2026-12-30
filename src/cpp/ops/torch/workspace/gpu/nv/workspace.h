// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace deepmd::workspace {

using Index = std::int64_t;

inline void require(bool condition, const char* message) {
  if (!condition) {
    throw std::invalid_argument(message);
  }
}

inline void check_cuda(cudaError_t status) {
  if (status != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(status));
  }
}

// A smaller layout can reuse a live allocation until more than half of
// the storage would remain idle. Device and host histories share the rule.
inline bool fits_allocation(Index capacity, Index bytes) {
  return bytes <= capacity && capacity - bytes <= bytes;
}

// The sizing pass assigns virtual byte offsets. The execution pass applies
// the identical layout to a single stream-owned device allocation.
template <class T>
inline T* offset(T* p, Index n) {
  return reinterpret_cast<T*>(reinterpret_cast<std::uintptr_t>(p) +
                              n * sizeof(T));
}

class WorkspaceArena {
 public:
  explicit WorkspaceArena(void* base = nullptr, Index bytes = 0)
      : base_(reinterpret_cast<std::uintptr_t>(base)), capacity_(bytes) {}

  bool live() const { return base_ != 0; }
  Index peak() const { return peak_; }
  Index mark() const { return top_; }
  void rewind(Index mark) { top_ = mark; }

  // A transfer can span several nested scopes. Its free suffix is
  // determined by the highest concurrent use over the entire interval.
  Index begin_interval() {
    const Index previous = peak_;
    peak_ = top_ + reserved_;
    return previous;
  }

  Index end_interval(Index previous) {
    const Index words = (capacity_ - peak_) / sizeof(float);
    peak_ = std::max(previous, peak_);
    return words;
  }

  template <class T = float>
  T* take(Index count) {
    const Index start = top_;
    top_ += extent<T>(count);
    // Non-null addresses distinguish optional fields in both passes.
    return reinterpret_cast<T*>((live() ? base_ : alignment) + start);
  }

  // Edge temporaries occupy the high end of the allocation. The terminal
  // node pass may use this region after every edge reader has finished.
  float* edge_scratch(Index count) {
    reserved_ += extent<float>(count);
    // Virtual offsets grow from opposite ends of the signed index range.
    const auto end = live() ? base_ + capacity_ : std::uintptr_t(max_size) + 1;
    return reinterpret_cast<float*>(end - reserved_);
  }

  // The launching stream consumes every temporary before its storage
  // returns to the enclosing scope. Persistent fields precede the mark.
  class Scope {
   public:
    explicit Scope(WorkspaceArena& a, bool nodes)
        : arena_(a), mark_(a.mark()), reserved_(a.reserved_) {
      if (nodes) {
        a.reserved_ = 0;
      }
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
    ~Scope() {
      arena_.rewind(mark_);
      arena_.reserved_ = reserved_;
    }

   private:
    WorkspaceArena& arena_;
    const Index mark_, reserved_;
  };

  Scope scope() { return Scope(*this, false); }
  Scope terminal_nodes() { return Scope(*this, true); }

 private:
  static constexpr Index alignment = 256;
  static constexpr Index max_size = std::numeric_limits<Index>::max();

  template <class T>
  Index extent(Index count) {
    const Index used = top_ + reserved_;
    const Index room = max_size - used - (alignment - 1);
    require(count >= 0 && count <= room / Index(sizeof(T)),
            "Invalid CUDA workspace extent");
    const Index bytes =
        (count * sizeof(T) + alignment - 1) / alignment * alignment;
    require(!live() || used + bytes <= capacity_,
            "CUDA workspace plan exceeded its capacity");
    peak_ = std::max(peak_, used + bytes);
    return bytes;
  }

  std::uintptr_t base_;
  Index capacity_, top_ = 0, peak_ = 0, reserved_ = 0;
};

}  // namespace deepmd::workspace
