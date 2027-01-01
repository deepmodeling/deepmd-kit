// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <torch/types.h>

#include <algorithm>
#include <cstdint>

namespace deepmd::long_range {

// The intermediate buffers of one call, carved out of a single device
// allocation: ``reserve`` lays out a buffer of ``count`` elements and returns
// its byte offset, and ``at`` its address once ``allocate`` has made the
// allocation. Every buffer starts on a 256-byte boundary.
class Workspace {
 public:
  template <typename T>
  int64_t reserve(int64_t count) {
    bytes_ = (bytes_ + kAlignment - 1) / kAlignment * kAlignment;
    const int64_t offset = bytes_;
    bytes_ += count * static_cast<int64_t>(sizeof(T));
    return offset;
  }

  void allocate(const torch::Device& device) {
    storage_ = torch::empty(
        {std::max<int64_t>(bytes_, 1)},
        torch::TensorOptions().dtype(torch::kUInt8).device(device));
  }

  template <typename T>
  T* at(int64_t offset) const {
    return reinterpret_cast<T*>(storage_.data_ptr<uint8_t>() + offset);
  }

 private:
  static constexpr int64_t kAlignment = 256;
  int64_t bytes_ = 0;
  torch::Tensor storage_;
};

}  // namespace deepmd::long_range
