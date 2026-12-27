// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Shared ATen/CUDA host tensor allocation, async zeroing, contiguity, dtype
// dispatch, and boundary validation helpers for CUDA training operators.

#pragma once

#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <ATen/cuda/EmptyTensor.h>
#include <c10/cuda/CUDAException.h>
#include <c10/util/Optional.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#ifndef DEEPMD_ENABLE_DPA4_FP64
#define DEEPMD_ENABLE_DPA4_FP64 0
#endif

namespace deepmd {

inline constexpr const char* kSupportedFloatingDtypes =
    DEEPMD_ENABLE_DPA4_FP64
        ? "float32 or float64"
        : "float32 (float64 requires a build with DEEPMD_ENABLE_DPA4_FP64=ON)";

inline at::Tensor empty_cuda_t(at::IntArrayRef sizes,
                               const at::TensorOptions& opts) {
  return at::Tensor(at::detail::empty_cuda(sizes, opts));
}

inline at::Tensor empty_0d_cuda(const at::TensorOptions& opts) {
  return at::Tensor(at::detail::empty_cuda({0}, opts));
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

inline at::Tensor ensure_contig(const at::Tensor& t) {
  return t.is_contiguous() ? t : t.contiguous();
}

inline at::Tensor ensure_i64_contig(const at::Tensor& t) {
  if (t.scalar_type() == at::kLong && t.is_contiguous()) {
    return t;
  }
  return t.to(at::kLong).contiguous();
}

template <typename T>
inline const T* contig_ptr(const at::Tensor& t, std::vector<at::Tensor>& keep) {
  if (t.is_contiguous()) {
    return t.data_ptr<T>();
  }
  keep.push_back(t.contiguous());
  return keep.back().data_ptr<T>();
}

template <typename T>
inline const T* opt_contig_ptr(const c10::optional<at::Tensor>& opt,
                               std::vector<at::Tensor>& keep) {
  if (!opt.has_value() || !opt->defined() || opt->numel() == 0) {
    return nullptr;
  }
  return contig_ptr<T>(*opt, keep);
}

inline const int64_t* i64_contig_ptr(const at::Tensor& t,
                                     std::vector<at::Tensor>& keep) {
  if (t.scalar_type() == at::kLong && t.is_contiguous()) {
    return t.data_ptr<int64_t>();
  }
  keep.push_back(t.to(at::kLong).contiguous());
  return keep.back().data_ptr<int64_t>();
}

inline const int64_t* opt_i64_contig_ptr(const c10::optional<at::Tensor>& opt,
                                         std::vector<at::Tensor>& keep) {
  if (!opt.has_value() || !opt->defined() || opt->numel() == 0) {
    return nullptr;
  }
  return i64_contig_ptr(*opt, keep);
}

inline const uint8_t* edge_mask_u8_ptr(const at::Tensor& edge_mask,
                                       std::vector<at::Tensor>& keep) {
  static_assert(sizeof(bool) == sizeof(uint8_t), "bool must be 1 byte");
  if ((edge_mask.scalar_type() == at::kBool ||
       edge_mask.scalar_type() == at::kByte) &&
      edge_mask.is_contiguous()) {
    return reinterpret_cast<const uint8_t*>(edge_mask.data_ptr());
  }
  keep.push_back(edge_mask.to(at::kBool).contiguous());
  return reinterpret_cast<const uint8_t*>(keep.back().data_ptr<bool>());
}

inline void check_floating_cuda(const at::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  const at::ScalarType dt = t.scalar_type();
  TORCH_CHECK(
      dt == at::kFloat || (DEEPMD_ENABLE_DPA4_FP64 && dt == at::kDouble), name,
      " must have dtype ", kSupportedFloatingDtypes, ", got ", dt);
}

inline void check_same_cuda_device(const at::Tensor& t,
                                   const at::Device& device,
                                   const char* name) {
  TORCH_CHECK(t.is_cuda() && t.device() == device, name,
              " must reside on the same CUDA device (", device, "), got ",
              t.device());
}

inline void check_opt_same_cuda_device(const c10::optional<at::Tensor>& opt,
                                       const at::Device& device,
                                       const char* name) {
  if (opt.has_value() && opt->defined()) {
    check_same_cuda_device(*opt, device, name);
  }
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

inline void check_shape3(
    const at::Tensor& t, int64_t d0, int64_t d1, int64_t d2, const char* name) {
  TORCH_CHECK(
      t.dim() == 3 && t.size(0) == d0 && t.size(1) == d1 && t.size(2) == d2,
      name, " expected shape (", d0, ", ", d1, ", ", d2, "), got ", t.sizes());
}

}  // namespace deepmd

#if DEEPMD_ENABLE_DPA4_FP64
#define DPA4_TRAIN_DISPATCH_FLOATING(SCALAR_TYPE, NAME, ...) \
  AT_DISPATCH_FLOATING_TYPES(SCALAR_TYPE, NAME, __VA_ARGS__)
#else
#define DPA4_TRAIN_DISPATCH_FLOATING(SCALAR_TYPE, NAME, ...)             \
  do {                                                                   \
    const auto _dpa4_st = (SCALAR_TYPE);                                 \
    TORCH_CHECK(_dpa4_st == at::kFloat, NAME, ": expected ",             \
                ::deepmd::kSupportedFloatingDtypes, ", got ", _dpa4_st); \
    using scalar_t = float;                                              \
    __VA_ARGS__();                                                       \
  } while (0)
#endif
