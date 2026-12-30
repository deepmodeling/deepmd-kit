// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <gtest/gtest.h>

#include <vector>

#include "device.h"

#if DEEPMD_USE_CUDA || DEEPMD_USE_ROCM
namespace deepmd_test {

// A size allocates uninitialized output storage. Only input buffers receive
// a host copy. Both are released when a fatal assertion ends the test.
template <typename T>
class DeviceBuffer {
 public:
  explicit DeviceBuffer(int size) { deepmd::malloc_device_memory(data_, size); }
  explicit DeviceBuffer(const std::vector<T>& values) {
    deepmd::malloc_device_memory_sync(data_, values);
  }

  ~DeviceBuffer() { EXPECT_NO_THROW(deepmd::delete_device_memory(data_)); }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  T* data() const { return data_; }

 private:
  T* data_ = nullptr;
};

}  // namespace deepmd_test
#endif
