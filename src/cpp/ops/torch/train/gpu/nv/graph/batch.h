// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/ATen.h>

#include <limits>
#include <optional>

#include "train/gpu/nv/program.cuh"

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
    for (const auto& t : data) {
      check_tensor(t, device);
    }
    TORCH_CHECK(
        data[Vector].numel() == e * 3 &&
            (extent != Size ||
             (data[Endpoints].numel() == e * 2 && data[Mask].numel() == e)) &&
            data[Frame].numel() == n &&
            (!data[Charge].numel() || data[Charge].numel() == frames * 2),
        "Inconsistent training axes");
  }

  Index frame_count() const { return frames - (n - real) - (n != real); }
  Index csr_size() const { return 4 * e + 2 * (n + 1); }

  Graph graph(const Tensor& csr) const {
    check_tensor(csr, device);
    TORCH_CHECK(csr.numel() == csr_size(), "Invalid CSR extent");
    const Index* p = csr.const_data_ptr<Index>();
    return {
        n,
        e,
        frames,
        real,
        p,
        p + e,
        data[Type].const_data_ptr<Index>(),
        data[Frame].const_data_ptr<Index>(),
        data[Count].const_data_ptr<Index>(),
        p + 2 * e,
        p + 2 * e + n + 1,
        p + 2 * e + 2 * (n + 1),
        p + 3 * e + 2 * (n + 1),
        data.size() == Size ? data[Mask].const_data_ptr<bool>() : nullptr,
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

}  // namespace deepmd::training
