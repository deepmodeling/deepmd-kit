// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <c10/cuda/CUDAGraphsC10Utils.h>
#include <torch/types.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "device/nv/workspace/graph_resources.h"
#include "workspace/local_node_extent.h"

namespace deepmd::long_range {

namespace pme {
struct MeshPlans;
}

// The intermediate buffers of one call, carved out of a single device
// allocation: ``reserve`` lays out a buffer of ``count`` elements and returns
// its byte offset, and ``at`` its address once ``allocate`` has made the
// allocation. Every buffer starts on a 256-byte boundary.
class Workspace {
 public:
  // The session owns the mesh layout through warmup and capture. Its
  // transforms must remain available even when other sessions fill the
  // plan cache between these two calls.
  struct Field final : CanonicalWorkspace::Storage {
    explicit Field(const torch::Tensor& tensor) : buffer(tensor) {}
    torch::Tensor buffer;
    std::vector<std::shared_ptr<pme::MeshPlans>> plans;
  };

  template <typename T>
  int64_t reserve(int64_t count) {
    bytes_ = (bytes_ + kAlignment - 1) / kAlignment * kAlignment;
    const int64_t offset = bytes_;
    bytes_ += count * static_cast<int64_t>(sizeof(T));
    return offset;
  }

  // A canonical session serializes submissions and invalidates its graphs
  // before releasing the field buffer. The first eager evaluation owns the
  // allocation and receives the field to initialize its plan references.
  // A larger transient request must leave captured addresses intact and
  // uses storage local to that evaluation.
  Field* allocate(const torch::Device& device,
                  CanonicalWorkspace* owner = nullptr) {
    const int64_t bytes = std::max<int64_t>(bytes_, 1);
    if (owner && owner->field) {
      const auto& field = static_cast<const Field&>(*owner->field);
      if (field.buffer.device() == device && field.buffer.numel() >= bytes) {
        storage_ = field.buffer;
        return nullptr;
      }
    }
    const bool persist = owner && !owner->field &&
                         c10::cuda::currentStreamCaptureStatusMayInitCtx() ==
                             c10::cuda::CaptureStatus::None;
    {
      // Session-owned field buffers survive Pool::Retain and must allocate
      // from the public pool rather than a transient warmup CapturePool.
      std::optional<runtime::PublicPoolScope> public_pool;
      if (persist) {
        public_pool.emplace();
      }
      storage_ = torch::empty(
          {bytes}, torch::TensorOptions().dtype(torch::kUInt8).device(device));
    }
    if (persist) {
      owner->field = std::make_unique<Field>(storage_);
      return static_cast<Field*>(owner->field.get());
    }
    return nullptr;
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
