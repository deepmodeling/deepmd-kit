// SPDX-License-Identifier: LGPL-3.0-or-later
#include <cuda_runtime_api.h>
#include <dlfcn.h>

namespace {

// Keep the runtime loaded for the lifetime of every cached function pointer,
// including SDK calls from static destructors.
void* runtime() {
  static void* const handle = dlopen(DP_CUDART, RTLD_NOW | RTLD_LOCAL);
  return handle;
}

template <class Function>
Function* resolve(const char* name) {
  void* handle = runtime();
  return handle ? reinterpret_cast<Function*>(dlsym(handle, name)) : nullptr;
}

thread_local const char* missing_symbol = nullptr;

}  // namespace

// Each wrapper has the signature declared by the toolkit. A local static
// publishes its entry once, including when callers first arrive concurrently.
#define DP_CUDART_CALL(name, args)                                       \
  static const auto call = resolve<decltype(name)>(#name);               \
  if (!call) {                                                           \
    missing_symbol = runtime() ? DP_CUDART " does not provide " #name    \
                               : "Cannot load " DP_CUDART " for " #name; \
    return cudaErrorSharedObjectSymbolNotFound;                          \
  }                                                                      \
  return call args

cudaError_t cudaGetDeviceCount(int* count) {
  DP_CUDART_CALL(cudaGetDeviceCount, (count));
}

cudaError_t cudaSetDevice(int device) {
  DP_CUDART_CALL(cudaSetDevice, (device));
}

cudaError_t cudaGetLastError() { DP_CUDART_CALL(cudaGetLastError, ()); }

cudaError_t cudaDeviceSynchronize() {
  DP_CUDART_CALL(cudaDeviceSynchronize, ());
}

cudaError_t cudaMalloc(void** ptr, size_t bytes) {
  DP_CUDART_CALL(cudaMalloc, (ptr, bytes));
}

cudaError_t cudaFree(void* ptr) { DP_CUDART_CALL(cudaFree, (ptr)); }

cudaError_t cudaMemcpy(void* dst,
                       const void* src,
                       size_t bytes,
                       cudaMemcpyKind kind) {
  DP_CUDART_CALL(cudaMemcpy, (dst, src, bytes, kind));
}

cudaError_t cudaMemset(void* ptr, int value, size_t bytes) {
  DP_CUDART_CALL(cudaMemset, (ptr, value, bytes));
}

cudaError_t cudaMemsetAsync(void* ptr,
                            int value,
                            size_t bytes,
                            cudaStream_t stream) {
  DP_CUDART_CALL(cudaMemsetAsync, (ptr, value, bytes, stream));
}

const char* cudaGetErrorString(cudaError_t error) {
  if (error == cudaErrorSharedObjectSymbolNotFound && missing_symbol) {
    return missing_symbol;
  }
  static const auto call =
      resolve<decltype(cudaGetErrorString)>("cudaGetErrorString");
  return call ? call(error) : DP_CUDART " does not provide cudaGetErrorString";
}
