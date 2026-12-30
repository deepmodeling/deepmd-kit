// SPDX-License-Identifier: LGPL-3.0-or-later
#include "cuda_graph_workspace.h"

#include <map>
#include <mutex>

#include "device/cuda_device_profile.h"
#include "graph_replay.h"

namespace deepmd::workspace {
namespace {

c10::cuda::CUDAStream warmup_stream(c10::DeviceIndex device) {
  require(c10::cuda::current_device() == device,
          "CUDA workspace belongs to another device");
  const auto stream = c10::cuda::getCurrentCUDAStream(device);
  cudaStreamCaptureStatus status;
  check_cuda(cudaStreamIsCapturing(stream, &status));
  require(status == cudaStreamCaptureStatusNone,
          "CUDA workspace planning requires an eager warmup");
  return stream;
}

constexpr auto cache_limit = cudaLimitPersistingL2CacheSize;

// Under MPS the server controls the set-aside. Use an existing allowance
// if the runtime can report it but does not permit changing it.
bool supported_limit(cudaError_t status) {
  if (status == cudaErrorUnsupportedLimit || status == cudaErrorNotSupported) {
    const auto error = cudaGetLastError();
    if (error != status) {
      check_cuda(error);
    }
    return false;
  }
  check_cuda(status);
  return true;
}

struct CacheLimits {
  struct Entry {
    size_t original = 0, granted = 0, owners = 0;
  };
  std::mutex mutex;
  std::map<c10::DeviceIndex, Entry> devices;
};

CacheLimits& cache_limits() {
  // Sessions can be destroyed during process teardown.
  static auto* const limits = new CacheLimits;
  return *limits;
}

}  // namespace

// The set-aside belongs to the device context. A larger request can
// raise it while sessions overlap, provided it is still under our control.
struct GraphWorkspace::CacheReservation {
  const c10::DeviceIndex device;
  size_t window = 0;

  CacheReservation(c10::DeviceIndex device, size_t requested) : device(device) {
    const auto& caps = current_device_caps();
    if (caps.cc_major < 8 || caps.persisting_l2_bytes <= 0 ||
        caps.access_window_bytes <= 0) {
      return;
    }
    const auto maximum =
        std::min(caps.persisting_l2_bytes, caps.access_window_bytes);
    requested = std::min<size_t>(requested, maximum);
    auto& limits = cache_limits();
    const std::lock_guard<std::mutex> lock(limits.mutex);
    size_t actual;
    if (!supported_limit(cudaDeviceGetLimit(&actual, cache_limit))) {
      return;
    }
    auto& entry = limits.devices[device];
    if (!entry.owners) {
      entry.original = entry.granted = actual;
    }
    if (actual == entry.granted && requested > actual &&
        supported_limit(cudaDeviceSetLimit(cache_limit, requested))) {
      check_cuda(cudaDeviceGetLimit(&actual, cache_limit));
      entry.granted = actual;
    }
    window = std::min(requested, actual);
    if (window) {
      ++entry.owners;
    }
  }

  ~CacheReservation() {
    if (!window) {
      return;
    }
    auto& limits = cache_limits();
    const std::lock_guard<std::mutex> lock(limits.mutex);
    auto& entry = limits.devices.at(device);
    if (--entry.owners || entry.granted <= entry.original) {
      return;
    }
    const CleanupDeviceGuard guard(device);
    int active;
    size_t actual;
    if (cudaGetDevice(&active) == cudaSuccess && active == device &&
        cudaDeviceGetLimit(&actual, cache_limit) == cudaSuccess &&
        actual == entry.granted) {
      cudaDeviceSetLimit(cache_limit, entry.original);
    }
  }
};

GraphWorkspace::GraphWorkspace() : device_(c10::cuda::current_device()) {}
GraphWorkspace::~GraphWorkspace() = default;

WorkspaceArena GraphWorkspace::arena() const {
  return WorkspaceArena(buffer_ ? buffer_->data.data_ptr() : nullptr, bytes_);
}

Index GraphWorkspace::budget() const {
  warmup_stream(device_);
  const runtime::GraphMemoryBudget memory(device_);
  const Index extra =
      memory.available - std::min(memory.available, memory.margin);
  return extra + (buffer_ ? buffer_->data.numel() : 0);
}

void GraphWorkspace::reserve(Index bytes,
                             bool parallel,
                             size_t persisting_bytes) {
  require(bytes >= 0, "Negative CUDA workspace size");
  const auto stream = warmup_stream(device_);
  const auto capacity = buffer_ ? buffer_->data.numel() : 0;
  if (!fits_allocation(capacity, bytes)) {
    buffer_.reset();
    bytes_ = 0;
    if (bytes) {
      buffer_ = std::make_unique<runtime::PersistentAllocation>(stream, bytes);
    }
  }
  bytes_ = bytes;
  if (parallel && !branch_) {
    // CUDAEvent creates the underlying event on its first recording.
    ready_.record(stream);
    complete_.record(stream);
    branch_.emplace(device_);
  } else if (!parallel) {
    branch_.reset();
  }
  cache_ = persisting_bytes
               ? std::make_unique<CacheReservation>(device_, persisting_bytes)
               : nullptr;
}

void GraphWorkspace::persist_output(cudaStream_t stream,
                                    void* base,
                                    size_t bytes) const {
  if (!cache_ || !cache_->window || !bytes) {
    return;
  }
  cudaStreamCaptureStatus status;
  const cudaGraphNode_t* nodes;
  size_t count;
#if CUDART_VERSION >= 13000
  const cudaGraphEdgeData* edges;
  check_cuda(cudaStreamGetCaptureInfo(stream, &status, nullptr, nullptr, &nodes,
                                      &edges, &count));
#elif CUDART_VERSION >= 12000
  check_cuda(cudaStreamGetCaptureInfo(stream, &status, nullptr, nullptr, &nodes,
                                      &count));
#else
  check_cuda(cudaStreamGetCaptureInfo_v2(stream, &status, nullptr, nullptr,
                                         &nodes, &count));
#endif
  if (status != cudaStreamCaptureStatusActive || count != 1) {
    return;
  }
  cudaGraphNodeType type;
  check_cuda(cudaGraphNodeGetType(nodes[0], &type));
  if (type != cudaGraphNodeTypeKernel) {
    return;
  }
  cudaKernelNodeAttrValue attribute{};
  auto& window = attribute.accessPolicyWindow;
  window.base_ptr = base;
  window.num_bytes = std::min(cache_->window, bytes);
  window.hitRatio = 1.0f;
  window.hitProp = cudaAccessPropertyPersisting;
  window.missProp = cudaAccessPropertyNormal;
  check_cuda(cudaGraphKernelNodeSetAttribute(
      nodes[0], cudaKernelNodeAttributeAccessPolicyWindow, &attribute));
}

}  // namespace deepmd::workspace
