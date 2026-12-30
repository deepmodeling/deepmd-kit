// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cassert>
#include <cstddef>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "errors.h"

// The platform headers supply the runtime types, status codes and entry points.
#define GPU_MAX_NBOR_SIZE 4096
#define DPErrcheck(res) DPAssert((res), __FILE__, __LINE__)
#define nborErrcheck(res) nborAssert((res), __FILE__, __LINE__)

namespace deepmd {
namespace detail {

inline void check_gpu_error(GpuError code,
                            const char* file,
                            int line,
                            bool abort,
                            const char* context) {
  if (code == kGpuSuccess) {
    return;
  }
  std::string message = std::string(context) + kGpuRuntime +
                        " error: " + gpuGetErrorString(code) + " at " + file +
                        ":" + std::to_string(line);
  if (code == kGpuOutOfMemory) {
    message +=
        ". Check available GPU memory and reduce the batch size, number of "
        "atoms, or model size.";
  }
  if (!abort) {
    std::fprintf(stderr, "%s\n", message.c_str());
    return;
  }
  if (code == kGpuOutOfMemory) {
    throw deepmd_exception_oom(message);
  }
  throw deepmd_exception(message);
}

}  // namespace detail
}  // namespace deepmd

inline void DPAssert(deepmd::detail::GpuError code,
                     const char* file,
                     int line,
                     bool abort = true) {
  deepmd::detail::check_gpu_error(code, file, line, abort, "");
}

inline void nborAssert(deepmd::detail::GpuError code,
                       const char* file,
                       int line,
                       bool abort = true) {
  deepmd::detail::check_gpu_error(code, file, line, abort,
                                  "Neighbor list sorting failed: ");
}

namespace deepmd {

inline void DPGetDeviceCount(int& gpu_num) {
  DPErrcheck(gpuGetDeviceCount(&gpu_num));
}

inline detail::GpuError DPSetDevice(int rank) { return gpuSetDevice(rank); }

namespace detail {

inline void copy_gpu_memory(void* dst,
                            const void* src,
                            std::size_t bytes,
                            decltype(gpuMemcpyHostToDevice) direction) {
  if (bytes != 0) {
    DPErrcheck(gpuMemcpy(dst, src, bytes, direction));
  }
}

template <typename T>
T* allocate_device(std::size_t count) {
  if (count == 0) {
    return nullptr;
  }
  void* ptr;
  DPErrcheck(gpuMalloc(&ptr, sizeof(T) * count));
  return static_cast<T*>(ptr);
}

template <typename T>
T* allocate_and_copy(const T* host, std::size_t count) {
  // Ownership passes to the caller only after the transfer succeeds.
  std::unique_ptr<T, decltype(&gpuFree)> ptr(allocate_device<T>(count),
                                             gpuFree);
  copy_gpu_memory(ptr.get(), host, sizeof(T) * count, gpuMemcpyHostToDevice);
  return ptr.release();
}

}  // namespace detail

template <typename T>
void memcpy_host_to_device(T* device, const std::vector<T>& host) {
  detail::copy_gpu_memory(device, host.data(), sizeof(T) * host.size(),
                          gpuMemcpyHostToDevice);
}

template <typename T>
void memcpy_host_to_device(T* device, const T* host, int size) {
  detail::copy_gpu_memory(device, host, sizeof(T) * size,
                          gpuMemcpyHostToDevice);
}

template <typename T>
void memcpy_device_to_host(const T* device, std::vector<T>& host) {
  detail::copy_gpu_memory(host.data(), device, sizeof(T) * host.size(),
                          gpuMemcpyDeviceToHost);
}

template <typename T>
void memcpy_device_to_host(const T* device, T* host, int size) {
  detail::copy_gpu_memory(host, device, sizeof(T) * size,
                          gpuMemcpyDeviceToHost);
}

template <typename T>
void malloc_device_memory(T*& device, const std::vector<T>& host) {
  device = detail::allocate_device<T>(host.size());
}

template <typename T>
void malloc_device_memory(T*& device, int size) {
  device = detail::allocate_device<T>(size);
}

template <typename T>
void malloc_device_memory_sync(T*& device, const std::vector<T>& host) {
  device = detail::allocate_and_copy(host.data(), host.size());
}

template <typename T>
void malloc_device_memory_sync(T*& device, const T* host, int size) {
  device = detail::allocate_and_copy(host, size);
}

template <typename T>
void delete_device_memory(T*& device) {
  if (device != nullptr) {
    DPErrcheck(gpuFree(device));
    device = nullptr;
  }
}

template <typename T>
void memset_device_memory(T* device, int var, int size) {
  if (size != 0) {
    DPErrcheck(gpuMemset(device, var, sizeof(T) * size));
  }
}

}  // namespace deepmd
