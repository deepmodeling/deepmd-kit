// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/ops/from_blob.h>

#ifdef DEEPMD_TORCH_HAS_CUDA
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime_api.h>
#endif

#include "runtime/validation/error.h"

namespace deepmd::runtime {

inline DP_View view(const at::Tensor& value, int32_t dtype) {
  return {value.const_data_ptr(),
          {{value.is_cuda() ? DP_CUDA : DP_CPU,
            value.is_cuda() ? value.get_device() : 0},
           dtype,
           static_cast<uint32_t>(value.dim()),
           value.sizes().data(),
           value.is_contiguous() ? nullptr : value.strides().data(),
           value.storage().nbytes() -
               value.storage_offset() * value.element_size()}};
}

inline at::ScalarType scalar_type(int32_t dtype) {
  switch (dtype) {
    case DP_BOOL:
      return at::kBool;
    case DP_INT32:
      return at::kInt;
    case DP_INT64:
      return at::kLong;
    case DP_FLOAT32:
      return at::kFloat;
    case DP_FLOAT64:
      return at::kDouble;
    default:
      throw Failure(DP_INVALID_ARGUMENT, "Unknown element type.");
  }
}

inline void check_device_address(const void* data,
                                 const DP_Layout& layout,
                                 c10::Device device) {
  const bool cuda = device.is_cuda();
  require(layout.device.kind == (cuda ? DP_CUDA : DP_CPU) &&
              layout.device.index == (cuda ? device.index() : 0),
          "Array must reside on the requested device.");
#ifdef DEEPMD_TORCH_HAS_CUDA
  if (cuda && data) {
    cudaPointerAttributes attributes{};
    C10_CUDA_CHECK(cudaPointerGetAttributes(&attributes, data));
    require(attributes.type == cudaMemoryTypeDevice &&
                attributes.device == device.index(),
            "CUDA array address does not belong to the session device.");
  }
#endif
}

inline at::Tensor borrow(void* data,
                         const DP_Layout& layout,
                         c10::Device device) {
  check_device_address(data, layout, device);
  const auto type =
      at::TensorOptions().dtype(scalar_type(layout.dtype)).device(device);
  // A zero-row partition may supply a null pointer. Its device is known
  // from the validated layout and cannot be inferred from the address.
  auto tensor = at::for_blob(data, {layout.shape, layout.rank});
  if (layout.strides) {
    tensor.strides(at::IntArrayRef(layout.strides, layout.rank));
  }
  return tensor.options(type).target_device(device).make_tensor();
}

}  // namespace deepmd::runtime
