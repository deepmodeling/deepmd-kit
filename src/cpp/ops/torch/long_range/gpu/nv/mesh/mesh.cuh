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

#include "long_range/gpu/nv/charge_sum.h"

namespace deepmd::long_range::pme {

constexpr int kThreads = 256;
constexpr int kMaxOrder = 12;

constexpr double kPi = 3.14159265358979323846;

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
constexpr int kWarp = 32;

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

// The assignment of the p^3 points of a stencil to the lanes of a warp: the
// lanes take the (k2, k3) pairs, k3 running fastest, so that a warp touches
// contiguous runs of the mesh, and every lane walks the k1 axis for its
// pairs; while the pairs are fewer than the lanes, groups of lanes split the
// k1 axis.
template <int kOrder>
struct LaneSlots {
  static constexpr int kPairs = kOrder * kOrder;
  static constexpr int kGroups = kPairs >= kWarp ? 1 : kWarp / kPairs;
  static constexpr int kSlots = kGroups * kPairs;
  static constexpr int kRounds = (kSlots + kWarp - 1) / kWarp;
};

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

// Visit the points of one channel in the same order as interpolation.
// The writer selects a floating-point or fixed-point accumulation.
template <int kOrder, typename Real, typename Add>
__device__ __forceinline__ void spread(const AxisStencil<kOrder, Real>* axes,
                                       Real q,
                                       int lane,
                                       Add add) {
  using Slots = LaneSlots<kOrder>;
#pragma unroll
  for (int round = 0; round < Slots::kRounds; ++round) {
    const int slot = lane + kWarp * round;
    if (slot < Slots::kSlots) {
      const int group = slot / Slots::kPairs;
      const int pair = slot - group * Slots::kPairs;
      const int k2 = pair / kOrder;
      const int k3 = pair - k2 * kOrder;
      const Real weight = q * axes[1].value[k2] * axes[2].value[k3];
      const int column = axes[1].offset[k2] + axes[2].offset[k3];
#pragma unroll
      for (int k1 = group; k1 < kOrder; k1 += Slots::kGroups) {
        add(axes[0].offset[k1] + column, weight * axes[0].value[k1]);
      }
    }
  }
}

// The butterfly sums lanes of the same interleaved component. Each
// component occupies one residue class of the lane index modulo Channels.
template <int Channels = 1, typename Real>
__device__ __forceinline__ Real warp_sum(Real value) {
  static_assert(Channels > 0 && kWarp % Channels == 0);
#pragma unroll
  for (int stride = kWarp / 2; stride >= Channels; stride /= 2) {
    value += __shfl_xor_sync(0xffffffffu, value, stride);
  }
  return value;
}

// One warp interpolates a scalar field and its derivatives with respect
// to the three scaled fractional coordinates.
template <int Stride = 1, int kOrder, typename Real>
__device__ __forceinline__ Real
interpolate(const AxisStencil<kOrder, Real>* axes,
            const Real* channel_mesh,
            int lane,
            Real (&slope)[3]) {
  using Slots = LaneSlots<kOrder>;
  Real phi = 0;
#pragma unroll
  for (int round = 0; round < Slots::kRounds; ++round) {
    const int slot = lane + kWarp * round;
    if (slot < Slots::kSlots) {
      const int group = slot / Slots::kPairs;
      const int pair = slot - group * Slots::kPairs;
      const int k2 = pair / kOrder;
      const int k3 = pair - k2 * kOrder;
      const Real v2 = axes[1].value[k2];
      const Real v3 = axes[2].value[k3];
      const Real v23 = v2 * v3;
      const Real s2v3 = axes[1].slope[k2] * v3;
      const Real v2s3 = v2 * axes[2].slope[k3];
      const int column = axes[1].offset[k2] + axes[2].offset[k3];
#pragma unroll
      for (int k1 = group; k1 < kOrder; k1 += Slots::kGroups) {
        const int point = axes[0].offset[k1] + column;
        const Real value = channel_mesh[int64_t{Stride} * point];
        const Real v1_value = axes[0].value[k1] * value;
        phi += v1_value * v23;
        slope[0] += axes[0].slope[k1] * value * v23;
        slope[1] += v1_value * s2v3;
        slope[2] += v1_value * v2s3;
      }
    }
  }
#pragma unroll
  for (int d = 0; d < 3; ++d) {
    slope[d] = warp_sum(slope[d]);
  }
  return warp_sum(phi);
}

// The terms of the transform of the kernel in the precision of the
// transforms: 1 / (4 alpha^2) of the les kernel, or, for every Gaussian of the
// sog kernel, its weight a_g (2 pi)^(3/2) sigma_g^3 and half its squared
// width, from ``coefficient``, which holds alpha, or the amplitudes and then
// the rates c_g = log2(e) / (2 sigma_g^2).
template <typename Real>
struct KernelTerms {
  Real inv_four_alpha_sq;
  Real weight[kMaxGaussians];
  Real half_width_sq[kMaxGaussians];
};

template <typename Real>
__device__ void load_kernel_terms(int kernel,
                                  const double* __restrict__ coefficient,
                                  int gaussians,
                                  KernelTerms<Real>& terms) {
  if (threadIdx.x == 0) {
    const double alpha = coefficient[0];
    terms.inv_four_alpha_sq =
        kernel == kLes ? static_cast<Real>(0.25 / (alpha * alpha)) : Real(0);
  }
  // (2 pi)^{3/2}
  constexpr double kGaussianNorm = 15.749609945722419;
  for (int g = threadIdx.x; g < gaussians; g += blockDim.x) {
    // sigma^2 = log2(e) / (2 c) = 1 / (2 c ln 2)
    const double width_sq = 0.72134752044448170 / coefficient[gaussians + g];
    terms.weight[g] = static_cast<Real>(coefficient[g] * kGaussianNorm *
                                        width_sq * sqrt(width_sq));
    terms.half_width_sq[g] = static_cast<Real>(0.5 * width_sq);
  }
}

// The transform of the kernel at k^2 and its derivative with respect to k^2.
template <typename Real>
__device__ __forceinline__ void kernel_transform(int kernel,
                                                 const KernelTerms<Real>& terms,
                                                 int gaussians,
                                                 Real k_sq,
                                                 Real& value,
                                                 Real& slope) {
  if (kernel == kLes) {
    value = 4.f * static_cast<Real>(kPi) *
            ::exp(-k_sq * terms.inv_four_alpha_sq) / k_sq;
    slope = value * (-terms.inv_four_alpha_sq - 1.f / k_sq);
    return;
  }
  value = 0.f;
  slope = 0.f;
  for (int g = 0; g < gaussians; ++g) {
    // The virial reuses the rounded product in the slope. Preserve this
    // rounding when only the value survives dead-code elimination.
    const Real factor = ::exp(-terms.half_width_sq[g] * k_sq);
    Real term;
    if constexpr (std::is_same_v<Real, float>) {
      term = __fmul_rn(terms.weight[g], factor);
    } else {
      term = terms.weight[g] * factor;
    }
    value += term;
    slope -= terms.half_width_sq[g] * term;
  }
}

// The contact value K(0) of the kernel.
__device__ inline double contact_value(int kernel,
                                       const double* __restrict__ coefficient,
                                       int gaussians) {
  if (kernel == kLes) {
    return 1.1283791670955126 * coefficient[0];
  }
  double value = 0.0;
  for (int g = 0; g < gaussians; ++g) {
    value += coefficient[g];
  }
  return value;
}

// The contact correction has diagonal (K(0), D, D, D), with D the
// negative radial slope K'(r)/r at contact.
__device__ inline double dipole_contact(int kernel,
                                        const double* coefficient,
                                        int gaussians) {
  if (kernel == kLes) {
    const double alpha = coefficient[0];
    return (4.0 / (3.0 * sqrt(kPi))) * alpha * alpha * alpha;
  }
  double value = 0.0;
  for (int g = 0; g < gaussians; ++g) {
    value += coefficient[g] * coefficient[gaussians + g];
  }
  return (2.0 * log(2.0)) * value;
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
void dispatch_order(int64_t order, const Launch& launch) {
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

// The value of ``evaluate`` at the B-spline order as a compile-time constant.
template <typename Evaluate>
auto dispatch_order_value(int64_t order, const Evaluate& evaluate) {
  decltype(evaluate(std::integral_constant<int, 2>{})) value{};
  dispatch_order(
      order, [&](auto order_constant) { value = evaluate(order_constant); });
  return value;
}

// Whether a CUDA graph captures the stream of a call, and that graph.
struct StreamCapture {
  cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
  cudaGraph_t graph = nullptr;
};

StreamCapture stream_capture(cudaStream_t stream);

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

std::shared_ptr<MeshPlans> mesh_plans(const MeshShape& mesh,
                                      int channels,
                                      int order,
                                      const StreamCapture& capture,
                                      cudaStream_t stream,
                                      cufftType type = CUFFT_R2C,
                                      int axes = 0);

}  // namespace deepmd::long_range::pme
