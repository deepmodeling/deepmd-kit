// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Packed charge and dipole grids for smooth particle-mesh Ewald sums.

#pragma once

#include <c10/cuda/CUDAException.h>

#include "device/nv/long_range/field/workspace.h"
#include "mesh.cuh"

namespace deepmd::long_range::pme {

struct Mode {
  double k[3];
  double influence, slope;
  int index, mirror;
};

// The mode sum counts only representatives, including on the zero plane.
// The factor of two from the conjugate partner cancels the factor of one
// half for a quadratic energy. A bilinear energy retains both partners.
__device__ inline void add_stress(const Mode& mode,
                                  double2 rho,
                                  const double2* left,
                                  int64_t i,
                                  double* virial) {
  const auto other = left ? left[i] : rho;
  const double product = rho.x * other.x + rho.y * other.y;
  const double power = left ? 2.0 * product : product;
  const double slope = 2.0 * power * mode.slope;
#pragma unroll
  for (int a = 0; a < 3; ++a) {
    virial[4 * a] += power * mode.influence;
#pragma unroll
    for (int b = 0; b < 3; ++b) {
      virial[3 * a + b] += slope * mode.k[a] * mode.k[b];
    }
  }
}

struct Sample {
  double value;
  double slope[3];
};

template <int Order, class Rows>
__global__ void prepare_stencils(Rows nodes,
                                 const double* coord,
                                 const FrameMesh<double>* frames,
                                 FrequencyPartition partition,
                                 AxisStencil<Order, double>* stencils) {
  for (int64_t i = int64_t{blockIdx.x} * blockDim.x + threadIdx.x;
       i < 3 * nodes.size; i += int64_t{gridDim.x} * blockDim.x) {
    const auto node = i / 3;
    if (nodes.mask[node]) {
      axis_stencil<Order, CUFFT_Z2Z>(coord + 3 * node,
                                     frames[nodes.frame(node)], i % 3,
                                     partition, stencils[i]);
    }
  }
}

// One representative of each conjugate pair owns both entries. An
// excluded pair still owns its entries and writes zero potential there.
__device__ inline double mode_geometry(const FrameMesh<double>& frame,
                                       FrequencyPartition partition,
                                       int i,
                                       const double* factor,
                                       Mode& mode,
                                       double& k_sq) {
  const int n1 = frame.n[0], n2 = frame.n[1], n3 = frame.n[2];
  const int* dims = partition.grid.n;
  const int half = dims[2] / 2 + 1;
  const int row = i / half;
  const int a = row / dims[1], b = row % dims[1], c = i % half;
  const int u = partition.frequency(0, a), v = partition.frequency(1, b),
            w = partition.frequency(2, c);
  mode.index = row * dims[2] + c;
  const int opposite =
      partition.mirror(0, a) * dims[1] + partition.mirror(1, b);
  mode.mirror = opposite * dims[2] + partition.mirror(2, c);
  // An odd residue can put the last local plane past the physical half.
  if (2 * w > n3 || ((w == 0 || 2 * w == n3) && mode.mirror < mode.index)) {
    mode.index = -1;
  }
  // The zero mode and the three Nyquist planes have zero influence.
  if (mode.index >= 0 && (u || v || w) && 2 * u != n1 && 2 * v != n2 &&
      2 * w != n3) {
    const int m1 = u > n1 / 2 ? u - n1 : u;
    const int m2 = v > n2 / 2 ? v - n2 : v;
    k_sq = 0.0;
#pragma unroll
    for (int axis = 0; axis < 3; ++axis) {
      const double* basis = frame.reciprocal + 3 * axis;
      mode.k[axis] = basis[0] * m1 + basis[1] * m2 + basis[2] * w;
      k_sq += mode.k[axis] * mode.k[axis];
    }
    return frame.influence_scale * factor[u] * factor[n1 + v] *
           factor[n1 + n2 + w];
  }
  return 0.0;
}

// Kernel gradients need the unweighted k^2 and geometric scale even
// when the mode's weighted transform vanishes by cancellation.
static __global__ void prepare_modes(const FrameMesh<double>* frames,
                                     int modes,
                                     int kernel,
                                     const double* coefficient,
                                     int gaussians,
                                     const double* factor,
                                     FrequencyPartition partition,
                                     Mode* geometry,
                                     double2* contact,
                                     double2* metric = nullptr) {
  __shared__ KernelTerms<double> terms;
  load_kernel_terms(kernel, coefficient, gaussians, terms);
  __syncthreads();
  if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
    *contact = {contact_value(kernel, coefficient, gaussians),
                dipole_contact(kernel, coefficient, gaussians)};
  }
  const auto& frame = frames[blockIdx.x];
  for (int64_t i = int64_t{blockIdx.y} * blockDim.x + threadIdx.x; i < modes;
       i += int64_t{gridDim.y} * blockDim.x) {
    Mode mode{};
    double k_sq = 0.0;
    const double weight =
        mode_geometry(frame, partition, i, factor, mode, k_sq);
    if (weight != 0.0) {
      kernel_transform(kernel, terms, gaussians, k_sq, mode.influence,
                       mode.slope);
      mode.influence *= weight;
      mode.slope *= weight;
    }
    const auto index = int64_t{blockIdx.x} * modes + i;
    geometry[index] = mode;
    if (metric) {
      metric[index] = {k_sq, weight};
    }
  }
}

inline int modes_per_frame(const MeshShape& grid) {
  return grid.n[0] * grid.n[1] * (grid.n[2] / 2 + 1);
}

// The cell, assignment stencils, mode table and contact coefficients
// remain live for all applications at one geometry. A training sweep may
// also retain the metric needed for kernel gradients.
struct MultipoleGeometry {
  FrameMesh<double>* frames = nullptr;
  void* stencils = nullptr;
  Mode* modes = nullptr;
  double2* contact = nullptr;
  double2* metric = nullptr;

  // Callers reserve any cell staging and phase storage before allocation.
  template <class Rows>
  void allocate(Workspace& storage,
                const torch::Device& device,
                const Rows& rows,
                int order,
                int width,
                bool gradients = false) {
    const auto count = int64_t{rows.frames} * width;
    const auto frames_at = storage.reserve<FrameMesh<double>>(rows.frames);
    const auto stencil_at =
        storage.reserve<uint8_t>(3 * rows.size * stencil_bytes<double>(order));
    const auto modes_at = storage.reserve<Mode>(count);
    const auto metric_at = storage.reserve<double2>(gradients ? count : 0);
    const auto contact_at = storage.reserve<double2>(1);
    storage.allocate(device);
    frames = storage.at<FrameMesh<double>>(frames_at);
    stencils = storage.at<uint8_t>(stencil_at);
    modes = storage.at<Mode>(modes_at);
    contact = storage.at<double2>(contact_at);
    metric = gradients ? storage.at<double2>(metric_at) : nullptr;
  }

  template <class System, class Rows>
  void prepare(const System& system,
               const Rows& rows,
               const double* coord,
               const double* cells,
               MeshShape shape,
               FrequencyPartition partition,
               const MeshPlans& plans,
               const double* volume = nullptr) const {
    const auto stream = system.stream;
    store_frame_mesh<<<rows.frames, kGeometryThreads, 0, stream>>>(
        shape, cells, 1.0, frames, volume);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    const int width = modes_per_frame(partition.grid);
    prepare_modes<<<dim3(rows.frames, blocks_for(width)), kThreads, 0,
                    stream>>>(frames, width, system.kernel,
                              system.coefficient.template data_ptr<double>(),
                              system.gaussians, plans.factor.data_ptr<double>(),
                              partition, modes, contact, metric);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    const auto launch = float64_launch(3 * rows.size);
    dispatch_order(system.order, [&](auto order) {
      using Stencil = AxisStencil<decltype(order)::value, double>;
      prepare_stencils<<<launch.blocks, launch.threads, 0, stream>>>(
          rows, coord, frames, partition, static_cast<Stencil*>(stencils));
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
};

// The complex fields q + i p_x and p_y + i p_z occupy one 32-byte sector.
// Consecutive lanes update that sector together. Each lane contracts x
// and y first, then reduces its partial interpolants with the other lanes
// of its component. Wrapping changes the offsets, never the term count.
enum class Transfer { Spread, SpreadTangent, Field, Slopes };

template <int Order, Transfer Kind>
__device__ __forceinline__ void transfer_fields(
    const AxisStencil<Order, double>* axes,
    int lane,
    int64_t stride,
    double* grid,
    const double* source,
    double* output,
    Sample* samples,
    const double* tangent,
    double* tangent_grid,
    const double* du) {
  constexpr bool Tangent = Kind == Transfer::SpreadTangent;
  constexpr bool Assign = Kind == Transfer::Spread || Tangent;
  constexpr bool Slopes = Kind == Transfer::Slopes;
  constexpr int kChannels = 4;
  constexpr int kColumns = kWarp / kChannels;
  // A full z row occupies up to eight columns. Longer rows split across
  // two y values to keep the final pass over z populated.
  constexpr int kRows = Order <= kColumns ? kColumns / Order : 2;
  constexpr int kWidth = kColumns / kRows;
  const int c = lane % kChannels;
  const int column = lane / kChannels;
  const double q = Assign ? source[c] : 0.0;
  Sample field{};
#pragma unroll
  for (int z = column % kWidth; z < Order; z += kWidth) {
    const double wz = axes[2].value[z];
    double value = 0.0, dx = 0.0, dy = 0.0;
#pragma unroll
    for (int y = column / kWidth; y < Order; y += kRows) {
      const int offset = axes[1].offset[y] + axes[2].offset[z];
      const double wy = axes[1].value[y];
      const double weight = q * wz * wy;
      // d(q W) = dq W + q (grad W . du) for the product stencil W.
      double dw = 0.0;
      if constexpr (Tangent) {
        dw = tangent[c] * wz * wy + q * (wz * axes[1].slope[y] * du[1] +
                                         wy * axes[2].slope[z] * du[2]);
      }
      double row = 0.0, slope = 0.0;
#pragma unroll
      for (int x = 0; x < Order; ++x) {
        const int64_t index = stride * (axes[0].offset[x] + offset) + c;
        double* point = grid + index;
        if constexpr (Assign) {
          atomicAdd(point, weight * axes[0].value[x]);
          if constexpr (Tangent) {
            const double delta =
                dw * axes[0].value[x] + weight * axes[0].slope[x] * du[0];
            atomicAdd(tangent_grid + index, delta);
          }
        } else {
          const double v = *point;
          row += axes[0].value[x] * v;
          if constexpr (Slopes) {
            slope += axes[0].slope[x] * v;
          }
        }
      }
      if constexpr (!Assign) {
        value += wy * row;
        if constexpr (Slopes) {
          dx += wy * slope;
          dy += axes[1].slope[y] * row;
        }
      }
    }
    if constexpr (!Assign) {
      field.value += wz * value;
      if constexpr (Slopes) {
        field.slope[0] += wz * dx;
        field.slope[1] += wz * dy;
        field.slope[2] += axes[2].slope[z] * value;
      }
    }
  }
  if constexpr (!Assign) {
    field.value = warp_reduce<kWarp, kChannels>(field.value);
    if constexpr (Slopes) {
#pragma unroll
      for (int d = 0; d < 3; ++d) {
        field.slope[d] = warp_reduce<kWarp, kChannels>(field.slope[d]);
      }
      if (lane < kChannels) {
        samples[c] = field;
      }
    } else if (lane < kChannels) {
      output[c] = field.value;
    }
  }
}

template <int Order, Transfer Kind, class Rows>
__global__ void transfer(Rows nodes,
                         const AxisStencil<Order, double>* stencils,
                         const double* source,
                         double* grid,
                         double* output,
                         Sample* samples,
                         const double* tangent = nullptr,
                         double* tangent_grid = nullptr) {
  __shared__ AxisStencil<Order, double> shared[kStencilWarps][3];
  const int lane = threadIdx.x % kWarp;
  const int warp = threadIdx.x / kWarp;
  const int64_t stride = 4LL * nodes.frames;
  for (int64_t node = int64_t{blockIdx.x} * kStencilWarps + warp;
       node < nodes.size; node += int64_t{gridDim.x} * kStencilWarps) {
    if (!nodes.mask[node]) {
      continue;
    }
    load_stencil(stencils, node, lane, shared[warp]);
    const int64_t base = 4LL * nodes.frame(node);
    double du[3] = {};
    if constexpr (Kind == Transfer::SpreadTangent) {
      nodes.displacement(node, du);
    }
    transfer_fields<Order, Kind>(shared[warp], lane, stride, grid + base,
                                 source ? source + 4 * node : nullptr,
                                 output ? output + 4 * node : nullptr,
                                 samples ? samples + 4 * node : nullptr,
                                 tangent ? tangent + 4 * node : nullptr,
                                 tangent_grid ? tangent_grid + base : nullptr,
                                 du);
    __syncwarp();
  }
}

// For a packed transform A = Q + i P_x, conj(A(-k)) = Q - i P_x.
// Taking its sum and difference with A recovers Q and P_x. Likewise
// B = P_y + i P_z. The output transforms pack (V, i k V) in the same
// order. One thread reads and writes both modes, including both halves
// of the k3=0 plane. Each nonzero representative accounts for its mirror.
struct PackedPair {
  int64_t j, m;

  __device__ PackedPair(const Mode& mode, int frames, int f)
      : j(2LL * (int64_t{frames} * mode.index + f)),
        m(2LL * (int64_t{frames} * mode.mirror + f)) {}

  // The derivatives with respect to k are the three spectra -i P.
  __device__ double2 density(const double2* grid,
                             const double* k,
                             double2* derivative = nullptr) const {
    const double2 a = grid[j], ar = grid[m];
    const double2 b = grid[j + 1], br = grid[m + 1];
    const double kx = k[0], ky = k[1], kz = k[2];
    if (derivative) {
      derivative[0] = {0.5 * (ar.x - a.x), -0.5 * (ar.y + a.y)};
      derivative[1] = {0.5 * (b.y - br.y), -0.5 * (b.x + br.x)};
      derivative[2] = {0.5 * (br.x - b.x), -0.5 * (b.y + br.y)};
    }
    return {0.5 * ((1 - kx) * a.x + (1 + kx) * ar.x + ky * (b.y - br.y) -
                   kz * (b.x - br.x)),
            0.5 * ((1 - kx) * a.y - (1 + kx) * ar.y - ky * (b.x + br.x) -
                   kz * (b.y + br.y))};
  }

  // For a tangent potential the dipole components include i k' V.
  __device__ void potential(double2* grid,
                            const double* k,
                            double2 v,
                            const double* dk = nullptr,
                            double2 base = {}) const {
    const double kx = k[0], ky = k[1], kz = k[2];
    double2 a = {(1 - kx) * v.x, (1 - kx) * v.y};
    double2 ar = {(1 + kx) * v.x, -(1 + kx) * v.y};
    double2 b = {-kz * v.x - ky * v.y, ky * v.x - kz * v.y};
    double2 br = {kz * v.x - ky * v.y, -ky * v.x - kz * v.y};
    if (dk) {
      a.x -= dk[0] * base.x;
      a.y -= dk[0] * base.y;
      ar.x += dk[0] * base.x;
      ar.y -= dk[0] * base.y;
      b.x -= dk[2] * base.x + dk[1] * base.y;
      b.y += dk[1] * base.x - dk[2] * base.y;
      br.x += dk[2] * base.x - dk[1] * base.y;
      br.y -= dk[1] * base.x + dk[2] * base.y;
    }
    grid[j] = a;
    grid[m] = ar;
    grid[j + 1] = b;
    grid[m + 1] = br;
  }
};

}  // namespace deepmd::long_range::pme
