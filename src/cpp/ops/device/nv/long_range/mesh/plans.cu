// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Host geometry, device cells and cached cuFFT plans for particle meshes.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <list>
#include <utility>
#include <vector>

#include "device/nv/workspace/graph_resources.h"
#include "fft.cuh"
#include "long_range/mesh_size.h"
#include "mesh.cuh"
#include "replay.h"

namespace deepmd::long_range::pme {
namespace {

// The weights M_p(1), ..., M_p(p - 1) of the assignment factor.
struct IntegerWeights {
  double value[kMaxOrder - 1];
};

// The inverse squared assignment factor |D_d(m)|^-2 along every axis of the
// half spectrum of a mesh: n1 entries, then n2, then n3 / 2 + 1. It depends
// only on the shape of the mesh and the order of the B-splines, so the plans
// of a shape hold it (create_mesh_plans).
template <typename Real>
__global__ void assignment_factor(MeshShape mesh,
                                  int order,
                                  IntegerWeights integer_weight,
                                  Real* __restrict__ factor) {
  const int half = mesh.n[2] / 2 + 1;
  const int total = mesh.n[0] + mesh.n[1] + half;
  for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < total;
       index += gridDim.x * blockDim.x) {
    int axis = 0;
    int m = index;
    if (m >= mesh.n[0]) {
      m -= mesh.n[0];
      axis = 1;
      if (m >= mesh.n[1]) {
        m -= mesh.n[1];
        axis = 2;
      }
    }
    const double theta = 2.0 * kPi * m / mesh.n[axis];
    double re = 0.0;
    double im = 0.0;
    for (int l = 0; l < order - 1; ++l) {
      double s;
      double c;
      sincos(theta * l, &s, &c);
      re += integer_weight.value[l] * c;
      im += integer_weight.value[l] * s;
    }
    factor[index] = static_cast<Real>(1.0 / (re * re + im * im));
  }
}

IntegerWeights integer_bspline_weights(int order) {
  IntegerWeights weight{};
  for (int l = 0; l < order - 1; ++l) {
    const double x = l + 1.0;
    double value = 0.0;
    double binomial = 1.0;
    for (int j = 0; j <= order; ++j) {
      if (j > 0) {
        binomial = binomial * (order - j + 1) / j;
      }
      const double base = std::max(x - j, 0.0);
      value += (j % 2 == 0 ? 1.0 : -1.0) * binomial * std::pow(base, order - 1);
    }
    double factorial = 1.0;
    for (int k = 2; k < order; ++k) {
      factorial *= k;
    }
    weight.value[l] = value / factorial;
  }
  return weight;
}

// cuFFT consumes and produces the packed array without a phase rotation.
template <int Sign>
__global__ void rotate_grid(int64_t entries,
                            double2* grid,
                            const double2* phase) {
  for (int64_t j = int64_t{blockIdx.x} * blockDim.x + threadIdx.x; j < entries;
       j += int64_t{gridDim.x} * blockDim.x) {
    const auto p = phase[j / 2];
    const auto x = grid[j];
    grid[j] = {p.x * x.x - Sign * p.y * x.y, p.x * x.y + Sign * p.y * x.x};
  }
}

void check_cufft(cufftResult result, const char* operation) {
  TORCH_CHECK(result == CUFFT_SUCCESS, "PME: cuFFT ", operation,
              " failed with error ", static_cast<int>(result));
}

// The plans of the meshes of ``mesh`` with ``channels`` channels on the
// current device, with the assignment factors of B-splines of order
// ``order``, formed on ``stream``, which the creation waits for so that calls
// on every stream read them.
std::shared_ptr<MeshPlans> create_mesh_plans(const MeshShape& mesh,
                                             int channels,
                                             int order,
                                             cudaStream_t stream,
                                             cufftType type,
                                             int axes) {
  const bool packed = type == CUFFT_Z2Z;
  auto plans = std::make_shared<MeshPlans>();
  plans->device = c10::cuda::current_device();
  const auto grid = mesh.subgrid(axes);
  long long shape[3] = {grid.n[0], grid.n[1], grid.n[2]};
  const long long points = shape[0] * shape[1] * shape[2];
  const long long modes =
      packed ? points : shape[0] * shape[1] * (shape[2] / 2 + 1);
  if (packed) {
    plans->packed_entries = points * channels;
    auto fft = std::make_unique<fft::Plan>();
    if (fft->init(grid.n, channels)) {
      plans->factored = std::move(fft);
    }
  }
  if (!plans->factored) {
    size_t forward_bytes = 0;
    size_t inverse_bytes = 0;
    check_cufft(cufftCreate(&plans->forward), "plan creation");
    check_cufft(cufftSetAutoAllocation(plans->forward, 0), "plan setup");
    auto* embed = packed ? shape : nullptr;
    const long long stride = packed ? channels : 1;
    check_cufft(
        cufftMakePlanMany64(plans->forward, 3, shape, embed, stride,
                            packed ? 1 : points, embed, stride,
                            packed ? 1 : modes, type, channels, &forward_bytes),
        "plan creation");
    // A complex plan serves both directions of a transform in place.
    if (!packed) {
      check_cufft(cufftCreate(&plans->inverse), "plan creation");
      check_cufft(cufftSetAutoAllocation(plans->inverse, 0), "plan setup");
      check_cufft(cufftMakePlanMany64(plans->inverse, 3, shape, nullptr, 1,
                                      modes, nullptr, 1, points, CUFFT_C2R,
                                      channels, &inverse_bytes),
                  "plan creation");
    }
    plans->work_bytes = std::max(forward_bytes, inverse_bytes);
  }
  const int64_t factor_count =
      int64_t{mesh.n[0]} + mesh.n[1] + mesh.n[2] / 2 + 1;
  auto options = torch::TensorOptions()
                     .dtype(packed ? torch::kFloat64 : torch::kFloat32)
                     .device(torch::kCUDA, plans->device);
  plans->factor = torch::empty({factor_count}, options);
  const Float64Launch launch = float64_launch(factor_count);
  const auto weights = integer_bspline_weights(order);
  if (packed) {
    assignment_factor<<<launch.blocks, launch.threads, 0, stream>>>(
        mesh, order, weights, plans->factor.data_ptr<double>());
  } else {
    assignment_factor<<<launch.blocks, launch.threads, 0, stream>>>(
        mesh, order, weights, plans->factor.data_ptr<float>());
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  C10_CUDA_CHECK(cudaStreamSynchronize(stream));
  return plans;
}

// Ends the hold of a graph on the plans it captured. CUDA runs it on a thread
// of its own, from which no CUDA call may be made, so the hold is a count
// that the cache reads rather than an owner that would release the plans.
void CUDART_CB release_graph_hold(void* plans) {
  static_cast<MeshPlans*>(plans)->graphs.fetch_sub(1);
}

// Makes ``graph``, which a capture is recording, hold ``plans`` until it and
// every graph instantiated from it are destroyed.
void hold_in_graph(MeshPlans& plans, cudaGraph_t graph) {
  cudaUserObject_t hold = nullptr;
  C10_CUDA_CHECK(cudaUserObjectCreate(&hold, &plans, release_graph_hold, 1,
                                      cudaUserObjectNoDestructorSync));
  plans.graphs.fetch_add(1);
  const cudaError_t moved =
      cudaGraphRetainUserObject(graph, hold, 1, cudaGraphUserObjectMove);
  if (moved != cudaSuccess) {
    // The reference stays with this call, whose release ends the hold.
    cudaUserObjectRelease(hold, 1);
  }
  C10_CUDA_CHECK(moved);
}

}  // namespace

// The mesh of the cell ``cell`` at a spacing of at most ``spacing``, sized
// along every lattice vector; store_frame_mesh adds the geometry of the cell
// on the device.
MeshShape frame_mesh_size(const double* cell, double spacing) {
  MeshShape mesh{};
  const double a = cell[0], b = cell[1], c = cell[2];
  const double d = cell[3], e = cell[4], f = cell[5];
  const double g = cell[6], h = cell[7], i = cell[8];
  const double det =
      a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
  // A volume that is a vanishing fraction of the product of the lengths of
  // the lattice vectors, or not finite, spans no lattice.
  const double lengths = std::sqrt(a * a + b * b + c * c) *
                         std::sqrt(d * d + e * e + f * f) *
                         std::sqrt(g * g + h * h + i * i);
  TORCH_CHECK(std::abs(det) > 1e-6 * lengths,
              "PME: a periodic cell is singular");
  for (int axis = 0; axis < 3; ++axis) {
    mesh.n[axis] = mesh_axis_size(cell + 3 * axis, spacing,
                                  [](const std::string& message) {
                                    TORCH_CHECK(false, "PME: ", message);
                                  });
  }
  TORCH_CHECK(int64_t{mesh.n[0]} * mesh.n[1] * mesh.n[2] <
                  std::numeric_limits<int>::max(),
              "PME: the mesh of a cell exceeds 2^31 points");
  return mesh;
}

const double* device_cells(const torch::Tensor& box, double* copy) {
  if (!copy) {
    void* mapped = nullptr;
    C10_CUDA_CHECK(
        cudaHostGetDevicePointer(&mapped, box.data_ptr<double>(), 0));
    return static_cast<const double*>(mapped);
  }
  // The pinned allocator keeps the staging buffer alive until the stream
  // has completed its asynchronous copy.
  auto staged = torch::empty(box.sizes(), box.options().pinned_memory(true));
  std::memcpy(staged.data_ptr<double>(), box.data_ptr<double>(), box.nbytes());
  auto options =
      box.options().device(torch::kCUDA, c10::cuda::current_device());
  torch::from_blob(copy, box.sizes(), options)
      .copy_(staged, /*non_blocking=*/true);
  return copy;
}

Float64Launch float64_launch(int64_t work) {
  const int64_t multiprocessors =
      at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  const int64_t warps = (work + kWarp - 1) / kWarp;
  const int64_t warps_per_block = std::clamp<int64_t>(
      (warps + multiprocessors - 1) / multiprocessors, 1, kThreads / kWarp);
  const int threads = static_cast<int>(warps_per_block * kWarp);
  return {static_cast<int>(std::max<int64_t>(
              1, std::min<int64_t>((work + threads - 1) / threads, 65535))),
          threads};
}

// Blocks of the influence function of a mesh: a few per multiprocessor fill
// the device, and no more blocks than the rows of the half spectrum fill, a
// row to a warp, so that the block sums stay few. The count depends on the
// mesh and the device alone, so that the modes of a frame are summed in the
// same order whatever the other frames of its call.
int influence_blocks(const MeshShape& mesh) {
  constexpr int64_t kWarps = kThreads / kWarp;
  const int64_t rows = int64_t{mesh.n[0]} * mesh.n[1];
  return static_cast<int>(std::clamp<int64_t>(
      (rows + kWarps - 1) / kWarps, 1,
      4 * at::cuda::getCurrentDeviceProperties()->multiProcessorCount));
}

int blocks_for(int64_t work) {
  return static_cast<int>(std::max<int64_t>(
      1, std::min<int64_t>((work + kThreads - 1) / kThreads, 65535)));
}

// Blocks of a stencil kernel over ``nodes`` nodes, one warp each.
int stencil_blocks_for(int64_t nodes) {
  return static_cast<int>(std::max<int64_t>(
      1, std::min<int64_t>((nodes + kStencilWarps - 1) / kStencilWarps,
                           int64_t{1} << 20)));
}

// Plans leave the cache only past kPlanCacheSize shapes and once no graph
// holds them; the transforms of eager calls may still be in flight, so the
// device finishes them first. The destructor reports no error.
MeshPlans::~MeshPlans() {
  int current = 0;
  cudaGetDevice(&current);
  cudaSetDevice(device);
  cudaDeviceSynchronize();
  if (forward != 0) {
    cufftDestroy(forward);
  }
  if (inverse != 0) {
    cufftDestroy(inverse);
  }
  cudaSetDevice(current);
}

void MeshPlans::transform(cudaStream_t stream,
                          void* work,
                          float* grid,
                          float2* modes) {
  const std::lock_guard<std::mutex> lock(mutex);
  check_cufft(cufftSetStream(forward, stream), "stream setup");
  check_cufft(cufftSetWorkArea(forward, work), "work area setup");
  check_cufft(cufftExecR2C(forward, grid, modes), "transform");
}

void MeshPlans::reconstruct(cudaStream_t stream,
                            void* work,
                            float2* modes,
                            float* grid) {
  const std::lock_guard<std::mutex> lock(mutex);
  check_cufft(cufftSetStream(inverse, stream), "stream setup");
  check_cufft(cufftSetWorkArea(inverse, work), "work area setup");
  check_cufft(cufftExecC2R(inverse, modes, grid), "transform");
}

void MeshPlans::complex_transform(cudaStream_t stream,
                                  void* work,
                                  double2* grid,
                                  int direction,
                                  const double2* phase) {
  if (factored) {
    factored->transform(grid, direction, phase, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  if (phase && direction == CUFFT_FORWARD) {
    rotate_grid<-1><<<blocks_for(packed_entries), kThreads, 0, stream>>>(
        packed_entries, grid, phase);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  const std::lock_guard<std::mutex> lock(mutex);
  check_cufft(cufftSetStream(forward, stream), "stream setup");
  check_cufft(cufftSetWorkArea(forward, work), "work area setup");
  check_cufft(cufftExecZ2Z(forward, grid, grid, direction), "transform");
  if (phase && direction == CUFFT_INVERSE) {
    rotate_grid<1><<<blocks_for(packed_entries), kThreads, 0, stream>>>(
        packed_entries, grid, phase);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

StreamCapture stream_capture(cudaStream_t stream) {
  StreamCapture capture;
  C10_CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &capture.status, nullptr,
                                          &capture.graph));
  return capture;
}

bool pinned_cells(const torch::Tensor& box, const StreamCapture& capture) {
  const bool pinned = box.is_pinned();
  TORCH_CHECK(capture.status == cudaStreamCaptureStatusNone || pinned,
              "PME: CUDA graph capture requires a pinned CPU box. Keep it "
              "alive through the last replay.");
  return pinned;
}

// Only eager calls can create or retire plans. Both operations synchronize
// CUDA work. Each batch holds its entire working set through the last lookup
// so an immediately following capture finds all its plans, even if the batch
// alone exceeds the cache target. The cache outlives the CUDA runtime.
constexpr size_t kPlanCacheSize = 16;

void prepare_mesh_plans(MeshTransform* batch,
                        size_t count,
                        int channels,
                        int order,
                        const StreamCapture& capture,
                        cudaStream_t stream,
                        cufftType type) {
  using Key = std::array<int, 8>;
  using Cache = std::list<std::pair<Key, std::shared_ptr<MeshPlans>>>;
  static std::mutex cache_mutex;
  static Cache& cache = *new Cache();
  // Plan destruction waits for the device. Release the cache lock first
  // and keep the capture lock until all retired plans have been destroyed.
  std::unique_lock<std::mutex> retirement;
  std::vector<std::shared_ptr<MeshPlans>> evicted;
  std::unique_lock<std::mutex> lock(cache_mutex);
  const auto device = c10::cuda::current_device();
  for (size_t i = 0; i < count; ++i) {
    auto& [mesh, axes, plan] = batch[i];
    const Key key = {device,
                     mesh.n[0],
                     mesh.n[1],
                     mesh.n[2],
                     channels,
                     order,
                     static_cast<int>(type),
                     axes};
    const auto find = [&] {
      return std::find_if(cache.begin(), cache.end(), [&](const auto& entry) {
        return entry.first == key;
      });
    };
    auto found = find();
    if (found == cache.end()) {
      TORCH_CHECK(capture.status == cudaStreamCaptureStatusNone,
                  "PME: no cached FFT plan for this CUDA graph. Run an eager "
                  "evaluation "
                  "before capture with the same device ",
                  key[0], ", mesh ", mesh.n[0], " x ", mesh.n[1], " x ",
                  mesh.n[2], ", channels ", channels, ", spline order ", order,
                  ", transform ", static_cast<int>(type), " and split axes ",
                  axes, ".");
      // Plan creation waits for the submitting stream. Serialize misses
      // per device so hits on other streams can use published plans.
      lock.unlock();
      static std::vector<std::mutex> creators(c10::cuda::device_count());
      const std::lock_guard<std::mutex> creating(creators[device]);
      lock.lock();
      found = find();
      if (found == cache.end()) {
        lock.unlock();
        auto created =
            create_mesh_plans(mesh, channels, order, stream, type, axes);
        lock.lock();
        cache.emplace_front(key, std::move(created));
        found = cache.begin();
      }
    }
    cache.splice(cache.begin(), cache, found);
    plan = cache.front().second;
    if (capture.status == cudaStreamCaptureStatusActive) {
      hold_in_graph(*plan, capture.graph);
    }
  }
  if (capture.status == cudaStreamCaptureStatusNone &&
      cache.size() > kPlanCacheSize) {
    // A capture may itself need the cache. Defer eviction to the next
    // eager call when its lock is busy.
    retirement = std::unique_lock<std::mutex>(runtime::device_wide_mutex(),
                                              std::try_to_lock);
    if (!retirement) {
      return;
    }
    // Release idle entries in LRU order. Calls hold shared references,
    // while graphs retain their plans through the CUDA user object.
    auto entry = cache.end();
    while (cache.size() > kPlanCacheSize && --entry != cache.begin()) {
      if (entry->second.use_count() == 1 && entry->second->graphs.load() == 0) {
        evicted.push_back(std::move(entry->second));
        entry = cache.erase(entry);
      }
    }
  }
}

std::function<bool(const at::Tensor&)> charge_meshes(double spacing,
                                                     int64_t order) {
  check_spacing(spacing);
  return
      [spacing, spline = spline_order(order),
       plans = std::vector<MeshTransform>{}](const at::Tensor& cell) mutable {
        const auto* values = cell.const_data_ptr<double>();
        std::vector<MeshTransform> batch(cell.size(0));
        bool same = batch.size() == plans.size();
        for (size_t f = 0; f < batch.size(); ++f) {
          auto& shape = batch[f].shape;
          shape = frame_mesh_size(values + 9 * f, spacing);
          same = same && std::equal(shape.n, shape.n + 3, plans[f].shape.n);
        }
        if (!same) {
          // Keep the plans between eager warmup and capture, even if another
          // session fills the cache. The graph retains its own references.
          prepare_mesh_plans(batch.data(), batch.size(), 1, spline, {},
                             at::cuda::getCurrentCUDAStream(), CUFFT_R2C);
          plans = std::move(batch);
        }
        return same;
      };
}

}  // namespace deepmd::long_range::pme
