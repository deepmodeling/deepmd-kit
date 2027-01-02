// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Cell geometry, cardinal B-splines, Fourier kernels and transform plans
// shared by particle-mesh Ewald evaluations.

#pragma once

#include <cuda_runtime.h>
#include <cufft.h>
#include <torch/types.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <type_traits>

#include "device/nv/long_range/field/fourier.cuh"
#include "order.h"

namespace deepmd::long_range::pme {

constexpr int kThreads = 256;
struct MeshShape {
  int n[3];
  // The first point of the meshes of the frame, channel-major, in the mesh
  // buffer of the call.
  int64_t offset;

  // Every decimated axis stores one of two Fourier residue classes.
  MeshShape subgrid(int axes) const {
    MeshShape out = *this;
    for (int d = 0; d < 3; ++d) {
      out.n[d] >>= (axes >> d) & 1;
    }
    return out;
  }
};

MeshShape frame_mesh_size(const double* cell, double spacing);

__host__ __device__ inline int64_t mesh_points(const MeshShape& mesh) {
  return int64_t{mesh.n[0]} * mesh.n[1] * mesh.n[2];
}

// A rank evaluates one residue class of each split Fourier axis.
// For n = 2m and b in {0,1}, the full transform at 2k+b equals a
// length-m transform of (x[j] + (-1)^b x[j+m]) exp(-i pi b j / m).
// The adjoint uses the conjugate phase and the same signed stencil.
// For odd m a real transform can instead multiply x[j] by (-1)^(b j)
// before folding. The result at k represents frequency 2k+b m modulo n.
// Negation preserves parity, so conjugate partners stay on one rank.
struct FrequencyPartition {
  int axes, parity;
  MeshShape grid;

  __host__ __device__ const MeshShape& local(const MeshShape& mesh) const {
    return axes ? grid : mesh;
  }

  __device__ int bit(int d) const { return (parity >> d) & 1; }

  __device__ int frequency(int d, int i) const {
    return (i << ((axes >> d) & 1)) + bit(d);
  }

  __device__ int real_frequency(int d, int i) const {
    if (!(axes & (1 << d))) {
      return i;
    }
    const int n = 2 * grid.n[d];
    const int index = 2 * i + bit(d) * grid.n[d];
    return index < n ? index : index - n;
  }

  __device__ int mirror(int d, int i) const {
    const int shift = i + bit(d);
    return shift == 0 ? 0 : grid.n[d] - shift;
  }
};

// The cell of one frame and its mesh. The host sizes the mesh, which fixes
// the buffers and the launches of a call, and the device derives the
// geometry from the cell and the prefactor of the call, so that a CUDA graph
// capturing a call evaluates the cell of every replay on the meshes of the
// capture.
template <typename Real>
struct FrameMesh : MeshShape {
  // B^-1, row-major: s_d = sum_j r_j inverse[3 j + d].
  double inverse[9];
  // 2 pi B^-1, row-major like inverse: the wave vector of the mode
  // m is k_a = sum_d reciprocal[3 a + d] m_d.
  Real reciprocal[9];
  // Influence scale prefactor / V for the cell volume V.
  Real influence_scale;
  // -n_d (B^-1)_jd, row-major in (j, d): the force at fixed charges from the
  // derivatives of the energy with respect to the scaled coordinates u_d.
  Real gradient_to_force[9];
};

// Pinned cells remain mapped across CUDA graph replays. The stream reads
// pageable cells from a copy in the caller's device workspace.
const double* device_cells(const torch::Tensor& box, double* copy);

// A cofactor is one component of a cross product of two cell rows.
__device__ inline double cofactor(const double* a, const double* b, int j) {
  const int u = (j + 1) % 3, v = (j + 2) % 3;
  return __fma_rn(a[u], b[v], -__dmul_rn(a[v], b[u]));
}

// Each block stores one frame of a shared mesh shape. Thread k = 3 j + d
// forms the entry (B^-1)_jd = C_dj / det B of the inverse of the cell B, C
// its cofactors, and the wave-vector and force factors of that entry. The
// first thread forms the influence scale prefactor / V from the supplied
// topology volume or the cell determinant.
constexpr int kGeometryThreads = 9;

template <typename Real>
__global__ void store_frame_mesh(MeshShape mesh,
                                 const double* __restrict__ cells,
                                 double prefactor,
                                 FrameMesh<Real>* __restrict__ frames,
                                 const double* volume = nullptr) {
  const auto* cell = cells + 9LL * blockIdx.x;
  auto* out = frames + blockIdx.x;
  const int k = threadIdx.x;
  const int j = k / 3;
  const int d = k % 3;
  // Match the CUDA scalar triple product: reduce the three rounded
  // products in lane order (0, 2, 1). A change of one ulp in the inverse
  // can select the opposite derivative of a linear spline at a knot.
  const double x = __dmul_rn(cell[0], cofactor(cell + 3, cell + 6, 0));
  const double y = __dmul_rn(cell[1], cofactor(cell + 3, cell + 6, 1));
  const double z = __dmul_rn(cell[2], cofactor(cell + 3, cell + 6, 2));
  const double det = (x + z) + y;
  const double* row1 = cell + 3 * ((d + 1) % 3);
  const double* row2 = cell + 3 * ((d + 2) % 3);
  const double inverse = cofactor(row1, row2, j) / det;
  out->inverse[k] = inverse;
  out->reciprocal[k] = static_cast<Real>(2.0 * kPi * inverse);
  out->gradient_to_force[k] = static_cast<Real>(-mesh.n[d] * inverse);
  if (k == 0) {
    const double v = volume ? volume[blockIdx.x] : fabs(det);
    out->influence_scale = static_cast<Real>(prefactor / v);
    for (int axis = 0; axis < 3; ++axis) {
      out->n[axis] = mesh.n[axis];
    }
    out->offset = mesh.offset;
  }
}

// Nodes per block of the kernels that spread and interpolate, one warp each.
constexpr int kStencilWarps = 4;

// The stencil of one node along one axis of its mesh: for each of its p
// points on the axis, its offset on the flat mesh of a frame along that axis,
// the index of the point times the stride of the axis, and its B-spline
// weight and slope, evaluated in float64 before rounding to the precision
// of the transforms to avoid bias in the sum of the weights.
template <int kOrder, typename Real>
struct AxisStencil {
  int offset[kOrder];
  Real value[kOrder];
  Real slope[kOrder];
};

// The stencil of a node along axis ``d``. The scaled coordinate u = n_d s_d
// of the fractional coordinate s_d reaches the points floor(u) - p + 1 + k,
// k = 0, ..., p - 1, with the weights value[k] = M_p(t + p - 1 - k), t the
// fractional part of u, and slope[k] their derivative with respect to u. The
// recursion M_n(t + j) = ((t + j) M_{n-1}(t + j) + (n - t - j) M_{n-1}(t + j -
// 1)) / (n - 1) builds a_j = M_n(t + j) from M_2; the slope follows from
// M_p'(x) = M_{p-1}(x) - M_{p-1}(x - 1).
template <int kOrder, cufftType Transform, typename Real>
__device__ void axis_stencil(const double* coord,
                             const FrameMesh<Real>& mesh,
                             int d,
                             const FrequencyPartition& partition,
                             AxisStencil<kOrder, Real>& stencil) {
  // The fractional coordinate sums separately rounded products along
  // the Cartesian axis. Fusing a product and sum may cross a spline knot.
  double s = __dmul_rn(coord[0], mesh.inverse[d]) +
             __dmul_rn(coord[1], mesh.inverse[3 + d]) +
             __dmul_rn(coord[2], mesh.inverse[6 + d]);
  s -= floor(s);
  const double u = s * mesh.n[d];
  const double base = floor(u);
  const double t = u - base;
  double a[kOrder];
  a[0] = t;
  a[1] = 1.0 - t;
#pragma unroll
  for (int n = 3; n <= kOrder; ++n) {
    if (n == kOrder) {
      // The weights of order p - 1 give the slopes.
#pragma unroll
      for (int j = 0; j < kOrder; ++j) {
        const double high = j < kOrder - 1 ? a[j] : 0.0;
        const double low = j > 0 ? a[j - 1] : 0.0;
        stencil.slope[kOrder - 1 - j] = static_cast<Real>(high - low);
      }
    }
    const double scale = 1.0 / (n - 1);
    a[n - 1] = scale * (1.0 - t) * a[n - 2];
#pragma unroll
    for (int j = n - 2; j > 0; --j) {
      a[j] = scale * ((t + j) * a[j] + (n - t - j) * a[j - 1]);
    }
    a[0] = scale * t * a[0];
  }
  if constexpr (kOrder == 2) {
    // The active interval [base, base+1) defines the right derivative
    // at a knot. The weights 1-t and t sum to one everywhere.
    stencil.slope[0] = -1;
    stencil.slope[1] = 1;
  }
  const int n = mesh.n[d];
  const auto* local = partition.local(mesh).n;
  const int stride = d == 0 ? local[1] * local[2] : d == 1 ? local[2] : 1;
  // A stencil wider than the axis wraps more than once.
  const int first = ((static_cast<int>(base) - kOrder + 1) % n + n) % n;
#pragma unroll
  for (int k = 0; k < kOrder; ++k) {
    stencil.value[k] = static_cast<Real>(a[kOrder - 1 - k]);
    const int point = (first + k) % n;
    const bool upper = point >= local[d];
    const bool negate = Transform == CUFFT_R2C ? (point & 1) : upper;
    if (partition.bit(d) && negate) {
      stencil.value[k] = -stencil.value[k];
      stencil.slope[k] = -stencil.slope[k];
    }
    stencil.offset[k] = (upper ? point - local[d] : point) * stride;
  }
}

// Copies the stencils of a node along its three axes to the shared memory of
// its warp.
template <int kOrder, typename Real>
__device__ __forceinline__ void load_stencil(
    const AxisStencil<kOrder, Real>* __restrict__ stencils,
    int64_t node,
    int lane,
    AxisStencil<kOrder, Real>* shared) {
  constexpr int kWords = 3 * sizeof(AxisStencil<kOrder, Real>) / sizeof(int);
  const int* source = reinterpret_cast<const int*>(stencils + 3 * node);
  int* target = reinterpret_cast<int*>(shared);
  for (int word = lane; word < kWords; word += kWarp) {
    target[word] = source[word];
  }
  __syncwarp();
}

// The launch of a kernel of float64 work, one item per thread. The float64
// pipe of a multiprocessor serves every warp on it, so few items spread over
// as many multiprocessors as there are warps of them, in blocks of a few
// warps, and many items fill blocks of kThreads.
struct Float64Launch {
  int blocks;
  int threads;
};

Float64Launch float64_launch(int64_t work);
int influence_blocks(const MeshShape& mesh);
int blocks_for(int64_t work);
int stencil_blocks_for(int64_t nodes);

// Calls ``launch`` with the B-spline order as a compile-time constant, for
// which the stencil kernels unroll their loops.
template <typename Launch>
decltype(auto) dispatch_order(int64_t order, const Launch& launch) {
  static_assert(kMinOrder == 2 && kMaxOrder == 12);
  switch (order) {
    case 2:
      return launch(std::integral_constant<int, 2>{});
    case 3:
      return launch(std::integral_constant<int, 3>{});
    case 4:
      return launch(std::integral_constant<int, 4>{});
    case 5:
      return launch(std::integral_constant<int, 5>{});
    case 6:
      return launch(std::integral_constant<int, 6>{});
    case 7:
      return launch(std::integral_constant<int, 7>{});
    case 8:
      return launch(std::integral_constant<int, 8>{});
    case 9:
      return launch(std::integral_constant<int, 9>{});
    case 10:
      return launch(std::integral_constant<int, 10>{});
    case 11:
      return launch(std::integral_constant<int, 11>{});
    case 12:
      return launch(std::integral_constant<int, 12>{});
    default:
      TORCH_CHECK(false, "PME: unsupported B-spline order ", order);
  }
}

template <typename Real>
int64_t stencil_bytes(int64_t order) {
  return dispatch_order(order, [](auto p) {
    return static_cast<int64_t>(sizeof(AxisStencil<decltype(p)::value, Real>));
  });
}

// Whether a CUDA graph captures the stream of a call, and that graph.
struct StreamCapture {
  cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
  cudaGraph_t graph = nullptr;
};

StreamCapture stream_capture(cudaStream_t stream);
bool pinned_cells(const torch::Tensor& box, const StreamCapture& capture);

// The transforms of real or packed complex meshes of one
// shape, batched over the channels, and the inverse squared assignment
// factors of the shape at one B-spline order, which depend on nothing else
// and are formed once. The plans allocate no work area: every transform runs
// on a work area of the workspace of its call, set with the stream under
// ``mutex`` just before the transform is enqueued, so that concurrent calls
// never share one. A CUDA graph that captures a transform runs it on these
// plans at every replay, so it holds them while it lives: ``graphs`` counts
// the graphs that hold them.
namespace fft {
struct Plan;
}

struct MeshPlans {
  std::unique_ptr<fft::Plan> factored;
  cufftHandle forward = 0;
  cufftHandle inverse = 0;
  size_t work_bytes = 0;
  int64_t packed_entries = 0;
  // n1 + n2 + n3 / 2 + 1 entries in the precision of the transforms.
  torch::Tensor factor;
  c10::DeviceIndex device = 0;
  std::mutex mutex;
  std::atomic<int> graphs{0};

  MeshPlans() = default;
  MeshPlans(const MeshPlans&) = delete;
  MeshPlans& operator=(const MeshPlans&) = delete;
  ~MeshPlans();

  void transform(cudaStream_t stream, void* work, float* grid, float2* modes);
  void reconstruct(cudaStream_t stream, void* work, float2* modes, float* grid);
  // A split frame carries two complex fields per grid point. Its optional
  // phase rotates them before the forward and after the inverse transform.
  void complex_transform(cudaStream_t stream,
                         void* work,
                         double2* grid,
                         int direction,
                         const double2* phase);
};

// One batch can require a different transform for each cell. Bind every
// plan before retiring entries from the preceding evaluation.
struct MeshTransform {
  MeshShape shape;
  int axes = 0;
  std::shared_ptr<MeshPlans> plan;
};

void prepare_mesh_plans(MeshTransform* batch,
                        size_t count,
                        int channels,
                        int order,
                        const StreamCapture& capture,
                        cudaStream_t stream,
                        cufftType type);

}  // namespace deepmd::long_range::pme
