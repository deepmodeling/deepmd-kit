// SPDX-License-Identifier: LGPL-3.0-or-later
// Sparse per-frame contact minima and distinct-bin order statistics.

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <limits>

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

// Match the separately rounded products in sum(edge_vec * edge_vec).
// Contracting them with additions can move a contact across a bin boundary.
__device__ float square(float x) { return __fmul_rn(x, x); }
__device__ double square(double x) { return __dmul_rn(x, x); }

struct EdgeColumns {
  const int64_t* center;
  const int64_t* neighbor;
  const int64_t* frame;

  __device__ Contact operator[](int64_t i) const {
    return {center[i], neighbor[i], frame[i]};
  }

  template <class T>
  __device__ T distance(const T* values, int64_t i) const {
    return values[i];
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

  template <class T>
  __device__ T distance(const T* vectors, int64_t i) const {
    const T* v = vectors + 3 * i;
    // ATen assigns a contiguous three-element row to two lanes. Lane
    // zero reduces x and z before adding lane one's contribution.
    return sqrt(square(v[0]) + square(v[2]) + square(v[1]));
  }
};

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
  const T value = keys.distance(data, i);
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

void check_column(const at::Tensor& column,
                  const char* name,
                  at::Device device) {
  TORCH_CHECK(column.device() == device && column.is_contiguous(),
              "contact_record expected contiguous ", name, " on ", device,
              ", got ", column.device(), " with strides ", column.strides());
}

template <typename Keys>
at::Tensor record_minima(Keys keys,
                         const at::Tensor& data,
                         const at::Tensor& mask,
                         const at::Tensor& start,
                         const at::Tensor& contacts,
                         double bin_scale,
                         int64_t frame_rows) {
  const auto n = mask.numel();
  TORCH_CHECK(data.is_cuda() && data.is_contiguous() &&
                  (data.scalar_type() == at::kFloat ||
                   data.scalar_type() == at::kDouble),
              "contact_record requires contiguous CUDA float or double input");
  check_column(mask, "mask", data.device());
  check_column(start, "start", data.device());
  check_column(contacts, "contacts", data.device());
  TORCH_CHECK(start.dim() == 2 && contacts.dim() == 3 &&
                  start.size(1) == start.size(0) &&
                  contacts.size(0) == start.size(0) &&
                  contacts.size(1) == start.size(0),
              "Expected start (T, T) and contacts (T, T, K), got ",
              start.sizes(), " and ", contacts.sizes(), ".");
  const auto stride = start.size(0);
  const auto support = contacts.size(2);
  TORCH_CHECK(support > 0 && bin_scale > 0,
              "K and bin_scale must be positive, got ", support, " and ",
              bin_scale, ".");
  c10::cuda::CUDAGuard guard(data.device());
  auto result = contacts.clone();
  if (n == 0) {
    return result;
  }
  const auto stream = at::cuda::getCurrentCUDAStream();
  constexpr int threads = 256;
  // A frame identifier comes from a single row of the supplied frame
  // column. Its distinct count cannot exceed that column's length, even
  // for sparse or unordered identifiers. Guard the product before forming it.
  const auto pairs = stride * (stride - 1) / 2;
  const auto entries =
      pairs && frame_rows <= n / pairs ? frame_rows * pairs : n;
  int64_t slots = threads;
  while (slots < 2 * entries) {
    slots *= 2;
  }
  auto owners = at::full({slots}, -1, data.options().dtype(at::kLong));
  auto minima = at::full({slots}, std::numeric_limits<double>::infinity(),
                         data.options().dtype(at::kDouble));
  auto* ids = reinterpret_cast<Word*>(owners.data_ptr<int64_t>());
  const int blocks = (n + threads - 1) / threads;
  AT_DISPATCH_FLOATING_TYPES(data.scalar_type(), "contact_record", [&] {
    frame_minima<<<blocks, threads, 0, stream>>>(
        keys, stride, data.data_ptr<scalar_t>(), mask.data_ptr<bool>(),
        start.data_ptr<double>(), n, slots, ids, minima.data_ptr<double>());
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  merge_minima<<<slots / threads, threads, 0, stream>>>(
      keys, stride, ids, minima.data_ptr<double>(), support, bin_scale,
      result.data_ptr<double>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return result;
}

at::Tensor contact_record(const at::Tensor& distance,
                          const at::Tensor& center,
                          const at::Tensor& neighbor,
                          const at::Tensor& mask,
                          const at::Tensor& frame,
                          const at::Tensor& start,
                          const at::Tensor& contacts,
                          double bin_scale) {
  const auto n = mask.numel();
  TORCH_CHECK(distance.numel() == n && center.numel() == n &&
                  neighbor.numel() == n && frame.numel() == n,
              "Expected one distance, type pair, mask and frame per edge");
  check_column(center, "center", distance.device());
  check_column(neighbor, "neighbor", distance.device());
  check_column(frame, "frame", distance.device());
  const EdgeColumns keys{center.data_ptr<int64_t>(),
                         neighbor.data_ptr<int64_t>(),
                         frame.data_ptr<int64_t>()};
  return record_minima(keys, distance, mask, start, contacts, bin_scale,
                       frame.numel());
}

at::Tensor graph_contact_record(const at::Tensor& edge_vec,
                                const at::Tensor& edge_index,
                                const at::Tensor& atype,
                                const at::Tensor& mask,
                                const at::Tensor& node_frame,
                                const at::Tensor& start,
                                const at::Tensor& contacts,
                                double bin_scale) {
  const auto n = mask.numel();
  TORCH_CHECK(edge_vec.dim() == 2 && edge_vec.size(0) == n &&
                  edge_vec.size(1) == 3 && edge_index.dim() == 2 &&
                  edge_index.size(0) == 2 && edge_index.size(1) == n &&
                  atype.numel() == node_frame.numel(),
              "Expected (E, 3) vectors, (2, E) indices and one frame per node");
  check_column(edge_index, "edge_index", edge_vec.device());
  check_column(atype, "atype", edge_vec.device());
  check_column(node_frame, "node_frame", edge_vec.device());
  const auto* index = edge_index.data_ptr<int64_t>();
  const GraphColumns keys{index, index + n, atype.data_ptr<int64_t>(),
                          node_frame.data_ptr<int64_t>(), atype.numel()};
  return record_minima(keys, edge_vec, mask, start, contacts, bin_scale,
                       node_frame.numel());
}

}  // namespace

TORCH_LIBRARY_IMPL(deepmd, CUDA, library) {
  library.impl("contact_record", &contact_record);
  library.impl("contact_record.graph", &graph_contact_record);
}
