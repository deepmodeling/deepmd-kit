// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/ATen.h>

#include <limits>
#include <optional>

#include "csr.h"
#include "graph/edge_response.h"

namespace deepmd::training {

using at::Tensor;
using at::TensorList;
using Optional = std::optional<Tensor>;

enum Input {
  Type,
  Frame,
  Count,
  Vector,
  Weight,
  Charge,
  // Only the forward consumes the unsorted input edges. The pullback
  // addresses the retained geometry through the two CSR permutations.
  Saved,
  Endpoints = Saved,
  Mask,
  Size
};

inline void check_tensor(const Tensor& t, at::Device device) {
  TORCH_CHECK(t.device() == device && t.is_contiguous(),
              "CUDA training requires contiguous tensors on ", device);
}

inline void check_charge(const Tensor& state, at::Device device, Index frames) {
  if (state.numel()) {
    graph::check_tensor("CUDA training", "charge and spin", state, device,
                        at::kFloat, {frames, 2});
  } else {
    graph::check_tensor("CUDA training", "empty charge and spin", state, device,
                        at::kFloat, {0});
  }
}

struct Batch {
  Index n, e, real, frames;
  at::Device device;
  TensorList data;

  explicit Batch(TensorList tensors, Input extent = Size)
      : device(at::kCUDA), data(tensors) {
    TORCH_CHECK(data.size() == extent, "Invalid training graph");
    device = data[Type].device();
    n = data[Type].numel();
    e = data[Vector].numel() / 3;
    real = data[Weight].numel();
    frames = data[Count].numel();
    TORCH_CHECK(device.is_cuda() && n >= real && frame_count() >= 0 &&
                    (real > 0 || e == 0),
                "Invalid graph device or batch shape");
    const auto check = [&](Input slot, const char* name, at::ScalarType dtype,
                           at::IntArrayRef shape) {
      graph::check_tensor("CUDA training", name, data[slot], device, dtype,
                          shape);
    };
    check(Type, "type", at::kLong, {n});
    check(Frame, "frame", at::kLong, {n});
    check(Count, "count", at::kLong, {frames});
    check(Vector, "edge vector", at::kDouble, {e, 3});
    check(Weight, "weight", at::kFloat, {real});
    check_charge(data[Charge], device, frames);
    if (extent == Size) {
      check(Endpoints, "endpoints", at::kLong, {2, e});
      check(Mask, "edge mask", at::kBool, {e});
    }
  }

  Index frame_count() const { return frames - (n - real) - (n != real); }
  Index csr_size() const { return Csr<Index>::size(n, e); }

  Graph graph(const Tensor& csr) const {
    check_tensor(csr, device);
    TORCH_CHECK(csr.numel() == csr_size(), "Invalid CSR extent");
    return {
        {n, e, csr.const_data_ptr<Index>()},
        frames,
        real,
        data[Type].const_data_ptr<Index>(),
        data[Frame].const_data_ptr<Index>(),
        data[Count].const_data_ptr<Index>(),
        data[Charge].numel() ? data[Charge].const_data_ptr<float>() : nullptr};
  }

  Tensor allocate(Index count) const {
    // Ragged batches vary in both dimensions. A geometric set of allocation
    // sizes permits reuse across steps without changing the logical extent.
    Index quantum = 256;
    while (quantum < count / 128) {
      quantum *= 2;
    }
    TORCH_CHECK(count <= std::numeric_limits<Index>::max() - quantum,
                "CUDA buffer size overflow");
    const auto capacity = (count + quantum - 1) / quantum * quantum;
    return at::empty({capacity}, data[Type].options().dtype(at::kByte))
        .narrow(0, 0, count);
  }
};

template <class T>
const T* optional_data(const Optional& tensor,
                       const Batch& batch,
                       Index size,
                       const char* name) {
  if (!tensor) {
    return nullptr;
  }
  TORCH_CHECK(tensor->device() == batch.device && tensor->is_contiguous(),
              "Expected contiguous ", name, " on ", batch.device);
  TORCH_CHECK(tensor->numel() == size, "Expected ", size, " elements in ", name,
              ", got ", tensor->numel());
  return tensor->const_data_ptr<T>();
}

}  // namespace deepmd::training
