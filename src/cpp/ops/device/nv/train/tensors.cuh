// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/ATen.h>
#include <ATen/cuda/EmptyTensor.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace deepmd {

inline at::Tensor empty_cuda_t(at::IntArrayRef sizes,
                               const at::TensorOptions& opts) {
  return at::Tensor(at::detail::empty_cuda(sizes, opts));
}

inline void zero_tensor_async(at::Tensor& t, cudaStream_t stream) {
  const size_t nbytes = t.nbytes();
  if (nbytes > 0) {
    C10_CUDA_CHECK(cudaMemsetAsync(t.data_ptr(), 0, nbytes, stream));
  }
}

inline at::Tensor fast_zeros(at::IntArrayRef sizes,
                             const at::TensorOptions& opts,
                             cudaStream_t stream) {
  at::Tensor out = empty_cuda_t(sizes, opts);
  zero_tensor_async(out, stream);
  return out;
}

template <typename T>
inline const T* contig_ptr(const at::Tensor& t, std::vector<at::Tensor>& keep) {
  if (t.is_contiguous()) {
    return t.data_ptr<T>();
  }
  keep.push_back(t.contiguous());
  return keep.back().data_ptr<T>();
}

inline const int64_t* i64_contig_ptr(const at::Tensor& t,
                                     std::vector<at::Tensor>& keep) {
  if (t.scalar_type() == at::kLong && t.is_contiguous()) {
    return t.data_ptr<int64_t>();
  }
  keep.push_back(t.to(at::kLong).contiguous());
  return keep.back().data_ptr<int64_t>();
}

inline void check_same_cuda_device(const at::Tensor& t,
                                   const at::Device& device,
                                   const char* name) {
  TORCH_CHECK(t.is_cuda() && t.device() == device, name,
              " must reside on the same CUDA device (", device, "), got ",
              t.device());
}

inline void check_same_dev_dtype(const at::Tensor& t,
                                 const at::Device& device,
                                 at::ScalarType dtype,
                                 const char* name) {
  check_same_cuda_device(t, device, name);
  TORCH_CHECK(t.scalar_type() == dtype, name, " dtype mismatch: expected ",
              dtype, ", got ", t.scalar_type());
}

inline void check_shape1(const at::Tensor& t, int64_t d0, const char* name) {
  TORCH_CHECK(t.dim() == 1 && t.size(0) == d0, name, " expected shape (", d0,
              "), got ", t.sizes());
}

inline void check_shape2(const at::Tensor& t,
                         int64_t d0,
                         int64_t d1,
                         const char* name) {
  TORCH_CHECK(t.dim() == 2 && t.size(0) == d0 && t.size(1) == d1, name,
              " expected shape (", d0, ", ", d1, "), got ", t.sizes());
}

}  // namespace deepmd
