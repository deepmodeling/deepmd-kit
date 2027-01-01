// SPDX-License-Identifier: LGPL-3.0-or-later

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <torch/library.h>
#include <torch/types.h>

#include <tuple>

#include "device/nv/registration.h"

namespace {

// The skin graph retains the integer image of each directed pair.
// Subtracting the endpoints before the image translation makes reversed
// edges exact negatives, including at the cutoff of a triclinic cell.
template <typename T>
__global__ void verlet_displacements_kernel(const double* coord,
                                            const double* cell,
                                            const int64_t* center,
                                            const int64_t* source,
                                            const int64_t* shift,
                                            const int64_t* end,
                                            int64_t capacity,
                                            double cutoff2,
                                            T* vectors,
                                            bool* keep) {
  const int64_t e = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= capacity) {
    return;
  }
  const bool active = e < *end;
  double rr = 0;
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    double v = 0;
    if (active) {
      v = coord[3 * source[e] + k] - coord[3 * center[e] + k];
      if (cell) {
        double offset = 0;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
          offset += double(shift[3 * e + j]) * cell[3 * j + k];
        }
        v += offset;
      }
    }
    vectors[3 * e + k] = static_cast<T>(v);
    rr += __dmul_rn(v, v);
  }
  keep[e] = active && rr < cutoff2;
}

std::tuple<at::Tensor, at::Tensor> verlet_displacements_cuda(
    const at::Tensor& coord,
    const c10::optional<at::Tensor>& cell,
    const at::Tensor& center,
    const at::Tensor& source,
    const at::Tensor& shift,
    const at::Tensor& ptr,
    double cutoff,
    at::ScalarType dtype) {
  const int64_t capacity = center.numel();
  const auto valid = [&](const at::Tensor& t, at::ScalarType dtype) {
    return t.device() == coord.device() && t.scalar_type() == dtype &&
           t.is_contiguous();
  };
  TORCH_CHECK(
      coord.is_cuda() && valid(coord, at::kDouble) && coord.dim() == 2 &&
          coord.size(1) == 3 &&
          (!cell || (valid(*cell, at::kDouble) && cell->numel() == 9)),
      "Expected contiguous FP64 coordinates and cell on one CUDA device");
  TORCH_CHECK(valid(center, at::kLong) && valid(source, at::kLong) &&
                  valid(shift, at::kLong) && valid(ptr, at::kLong) &&
                  source.numel() == capacity && shift.numel() == 3 * capacity &&
                  ptr.numel() == coord.size(0) + 1,
              "Inconsistent Verlet candidate extents or index types");
  const c10::cuda::CUDAGuard guard(coord.device());
  TORCH_CHECK(dtype == at::kDouble || dtype == at::kFloat,
              "Expected float or double edge vectors");
  auto vectors = at::empty({capacity, 3}, coord.options().dtype(dtype));
  auto keep = at::empty({capacity}, coord.options().dtype(at::kBool));
  if (capacity) {
    constexpr int threads = 256;
    AT_DISPATCH_FLOATING_TYPES(dtype, "verlet_displacements", [&] {
      verlet_displacements_kernel<scalar_t>
          <<<(capacity + threads - 1) / threads, threads, 0,
             at::cuda::getCurrentCUDAStream()>>>(
              coord.data_ptr<double>(),
              cell ? cell->data_ptr<double>() : nullptr,
              center.data_ptr<int64_t>(), source.data_ptr<int64_t>(),
              shift.data_ptr<int64_t>(),
              ptr.data_ptr<int64_t>() + coord.size(0), capacity,
              cutoff * cutoff, vectors.data_ptr<scalar_t>(),
              keep.data_ptr<bool>());
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {vectors, keep};
}

}  // namespace

void deepmd::register_cuda_verlet(torch::Library& cuda) {
  cuda.impl("verlet_displacements", &verlet_displacements_cuda);
}
