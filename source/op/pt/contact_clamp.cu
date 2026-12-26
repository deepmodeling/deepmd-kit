// SPDX-License-Identifier: LGPL-3.0-or-later
// Sparse per-frame contact minima and distinct-bin order statistics.

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <limits>
#include <type_traits>

namespace {

using Word = unsigned long long;

struct Contact {
  int64_t center;
  int64_t neighbor;
  int64_t frame;

  __device__ int64_t pair(int64_t stride) const {
    return center < neighbor ? center * stride + neighbor
                             : neighbor * stride + center;
  }
};

struct EdgeColumns {
  const int64_t* center;
  const int64_t* neighbor;
  const int64_t* frame;

  __device__ Contact operator[](int64_t i) const {
    return {center[i], neighbor[i], frame[i]};
  }
};

struct GraphColumns {
  const int64_t* src;
  const int64_t* dst;
  const int64_t* type;
  const int64_t* frame;
  int64_t nodes;

  __device__ Contact operator[](int64_t i) const {
    const auto a = dst[i], b = src[i];
    CUDA_KERNEL_ASSERT(a >= 0 && a < nodes && b >= 0 && b < nodes);
    return {type[a], type[b], frame[a]};
  }
};

// Match the separately rounded products in sum(edge_vec * edge_vec).
// Contracting them with additions can move a contact across a bin boundary.
__device__ float square(float x) { return __fmul_rn(x, x); }
__device__ double square(double x) { return __dmul_rn(x, x); }

// Distances are nonnegative. Their unsigned IEEE representations have
// the same order as the values, including the +infinity padding.
__device__ double retain_minimum(double* address, double value) {
  const Word old = atomicMin(reinterpret_cast<Word*>(address),
                             static_cast<Word>(__double_as_longlong(value)));
  return __longlong_as_double(old);
}

template <typename T, typename Keys>
__global__ void frame_minima(Keys keys,
                             int64_t stride,
                             const T* data,
                             const bool* mask,
                             const double* start,
                             int64_t edges,
                             Word slots,
                             Word* owners,
                             double* minima) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= edges || !mask[i]) {
    return;
  }
  const Contact key = keys[i];
  if (key.center < 0 || key.neighbor < 0 || key.center >= stride - 1 ||
      key.neighbor >= stride - 1) {
    return;
  }
  const int64_t pair = key.pair(stride);
  T value;
  if constexpr (std::is_same_v<Keys, GraphColumns>) {
    const T* v = data + 3 * i;
    // ATen assigns a contiguous three-element row to two lanes. Lane
    // zero reduces x and z before adding lane one's contribution.
    value = sqrt(square(v[0]) + square(v[2]) + square(v[1]));
  } else {
    value = data[i];
  }
  if (!(value >= 0 && value < start[pair])) {
    return;
  }

  // A slot stores an index into immutable input arrays. Comparing both
  // fields avoids assumptions about the range or density of frame ids.
  Word hash = static_cast<Word>(key.frame) * 0x9e3779b97f4a7c15ULL + pair;
  hash = (hash ^ (hash >> 30)) * 0xbf58476d1ce4e5b9ULL;
  Word slot = (hash ^ (hash >> 27)) & (slots - 1);
  while (true) {
    const Word owner = atomicCAS(owners + slot, ~0ULL, static_cast<Word>(i));
    const Contact occupant = owner == ~0ULL ? key : keys[owner];
    if (occupant.frame == key.frame && occupant.pair(stride) == pair) {
      retain_minimum(minima + slot, fabs(value));
      return;
    }
    slot = (slot + 1) & (slots - 1);
  }
}

// Each slot keeps the least value it has seen. A larger value advances
// exactly when it belongs to a different bin. Thus each successive slot
// receives all remaining bins, independent of the atomic insertion order.
__device__ void insert_contact(double* row,
                               int64_t support,
                               double value,
                               double bin_scale) {
  for (int64_t j = 0; j < support; ++j) {
    const double prev = retain_minimum(row + j, value);
    // PyTorch divides a CUDA tensor by a scalar via its reciprocal.
    if (isinf(prev) || floor(prev * bin_scale) == floor(value * bin_scale)) {
      return;
    }
    value = fmax(value, prev);
  }
}

template <typename Keys>
__global__ void merge_minima(Keys keys,
                             int64_t stride,
                             const Word* owners,
                             const double* minima,
                             int64_t support,
                             double bin_scale,
                             double* contacts) {
  const Word slot = static_cast<Word>(blockIdx.x) * blockDim.x + threadIdx.x;
  const Word i = owners[slot];
  if (i == ~0ULL) {
    return;
  }
  const Contact key = keys[i];
  const int64_t a = key.center, b = key.neighbor;
  insert_contact(contacts + (a * stride + b) * support, support, minima[slot],
                 bin_scale);
  if (a != b) {
    insert_contact(contacts + (b * stride + a) * support, support, minima[slot],
                   bin_scale);
  }
}

template <bool Graph>
at::Tensor contact_record(const at::Tensor& data,
                          const at::Tensor& first,
                          const at::Tensor& second,
                          const at::Tensor& mask,
                          const at::Tensor& frame,
                          const at::Tensor& start,
                          const at::Tensor& contacts,
                          double bin_scale) {
  const auto n = mask.numel();
  const auto stride = start.size(0);
  TORCH_CHECK(data.is_cuda() && data.is_contiguous() &&
                  (data.scalar_type() == at::kFloat ||
                   data.scalar_type() == at::kDouble),
              "contact_record requires contiguous CUDA float or double input");
  for (const auto* t : {&first, &second, &mask, &frame, &start, &contacts}) {
    TORCH_CHECK(t->device() == data.device() && t->is_contiguous(),
                "contact_record requires contiguous inputs on the same device");
  }
  if constexpr (Graph) {
    TORCH_CHECK(
        data.dim() == 2 && data.size(0) == n && data.size(1) == 3 &&
            first.dim() == 2 && first.size(0) == 2 && first.size(1) == n &&
            second.numel() == frame.numel(),
        "expected (E, 3) vectors, (2, E) indices and one frame per node");
  } else {
    TORCH_CHECK(data.numel() == n && first.numel() == n &&
                    second.numel() == n && frame.numel() == n,
                "expected one distance, type pair, mask and frame per edge");
  }
  TORCH_CHECK(
      start.dim() == 2 && start.size(1) == stride && contacts.dim() == 3 &&
          contacts.size(0) == stride && contacts.size(1) == stride &&
          contacts.size(2) > 0 && bin_scale > 0,
      "contact_record expects square pair tables and positive resolution");
  c10::cuda::CUDAGuard guard(data.device());
  auto result = contacts.clone();
  if (n == 0) {
    return result;
  }
  const auto stream = at::cuda::getCurrentCUDAStream();
  constexpr int threads = 256;
  // At most one key per edge. A power of two at least twice that size
  // bounds the load factor and gives whole blocks for the merge.
  int64_t slots = threads;
  while (slots < 2 * n) {
    slots *= 2;
  }
  auto owners = at::full({slots}, -1, data.options().dtype(at::kLong));
  auto minima = at::full({slots}, std::numeric_limits<double>::infinity(),
                         data.options().dtype(at::kDouble));
  auto* ids = reinterpret_cast<Word*>(owners.data_ptr<int64_t>());
  const auto keys = [&] {
    if constexpr (Graph) {
      const auto* index = first.data_ptr<int64_t>();
      return GraphColumns{index, index + n, second.data_ptr<int64_t>(),
                          frame.data_ptr<int64_t>(), second.numel()};
    } else {
      return EdgeColumns{first.data_ptr<int64_t>(), second.data_ptr<int64_t>(),
                         frame.data_ptr<int64_t>()};
    }
  }();
  const int blocks = (n + threads - 1) / threads;
  AT_DISPATCH_FLOATING_TYPES(data.scalar_type(), "contact_record", [&] {
    frame_minima<<<blocks, threads, 0, stream>>>(
        keys, stride, data.data_ptr<scalar_t>(), mask.data_ptr<bool>(),
        start.data_ptr<double>(), n, slots, ids, minima.data_ptr<double>());
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  merge_minima<<<slots / threads, threads, 0, stream>>>(
      keys, stride, ids, minima.data_ptr<double>(), contacts.size(2), bin_scale,
      result.data_ptr<double>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return result;
}

}  // namespace

TORCH_LIBRARY_IMPL(deepmd, CUDA, library) {
  library.impl("contact_record", &contact_record<false>);
  library.impl("contact_record.graph", &contact_record<true>);
}
