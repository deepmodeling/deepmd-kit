// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <limits>
#include <utility>
#include <vector>

#include "runtime/validation/error.h"

namespace deepmd::runtime {

struct Span {
  uintptr_t begin;
  uintptr_t end;

  bool overlaps(Span other) const {
    return begin < other.end && other.begin < end;
  }
};

inline uint64_t element_bytes(int32_t dtype) {
  switch (dtype) {
    case DP_BOOL:
      return 1;
    case DP_INT32:
    case DP_FLOAT32:
      return 4;
    case DP_INT64:
    case DP_FLOAT64:
      return 8;
    default:
      throw Failure(DP_INVALID_ARGUMENT, "Unknown element type.");
  }
}

// Report the first shortage only after validating all output descriptors.
// A short buffer still owns its accessible prefix for overlap checks.
struct Shortage {
  const char* name = nullptr;
  uint64_t bytes = 0;

  void check() const {
    if (bytes) {
      throw Failure(DP_INSUFFICIENT_CAPACITY,
                    std::string(name) + " requires " + std::to_string(bytes) +
                        " accessible bytes.",
                    bytes);
    }
  }
};

inline Span validate_layout(const void* data,
                            const DP_Layout& layout,
                            const char* name,
                            bool writable,
                            Shortage* shortage = nullptr) {
  require(layout.rank <= 64, "Array rank exceeds the tensor runtime limit.");
  require(layout.rank == 0 || layout.shape, "A layout is missing its shape.");
  const auto itemsize = element_bytes(layout.dtype);
  bool empty = false;
  for (uint32_t i = 0; i < layout.rank; ++i) {
    require(layout.shape[i] >= 0, "Negative array extent.");
    require(!layout.strides || layout.strides[i] >= 0, "Negative stride.");
    empty |= layout.shape[i] == 0;
  }
  if (empty) {
    return {0, 0};
  }

  // Count elements through the last addressed byte. Keep all stride products
  // representable by the signed indices of the tensor runtime.
  const uint64_t limit = std::numeric_limits<int64_t>::max() / itemsize;
  uint64_t span = 1;
  uint64_t elements = 1;
  std::vector<std::pair<uint64_t, uint64_t>> axes;
  for (auto i = layout.rank; i-- > 0;) {
    const uint64_t n = layout.shape[i] - 1;
    require(elements <= limit / (n + 1), "Logical array size overflows.");
    elements *= n + 1;
    const uint64_t stride = layout.strides ? layout.strides[i] : span;
    require(!n || stride <= (limit - span) / n, "Array span overflows.");
    span += n * stride;
    if (writable && layout.strides && n) {
      axes.emplace_back(stride, n);
    }
  }
  // Each writable axis must separate the slabs spanned by faster axes.
  std::sort(axes.begin(), axes.end());
  uint64_t slab = 1;
  for (const auto& [stride, n] : axes) {
    require(stride >= slab, "Output layout does not guarantee unique writes.");
    slab += stride * n;
  }
  auto bytes = span * itemsize;
  if (bytes > layout.accessible_bytes) {
    if (!shortage) {
      Shortage{name, bytes}.check();
    } else if (!shortage->bytes) {
      *shortage = {name, bytes};
    }
    bytes = layout.accessible_bytes;
    if (!bytes) {
      return {0, 0};
    }
  }
  const auto begin = reinterpret_cast<uintptr_t>(data);
  require(begin && begin % itemsize == 0, "Null or misaligned array.");
  require(bytes <= UINTPTR_MAX - begin, "Array address overflows.");
  return {begin, begin + bytes};
}

inline Span validate(const DP_View& view, const char* name) {
  return validate_layout(view.data, view.layout, name, false);
}

inline Span validate(const DP_Buffer& buffer, const char* name) {
  return validate_layout(buffer.data, buffer.layout, name, true);
}

}  // namespace deepmd::runtime
