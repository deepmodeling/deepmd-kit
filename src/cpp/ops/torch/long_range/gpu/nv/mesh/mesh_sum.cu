// SPDX-License-Identifier: LGPL-3.0-or-later
//
// CUDA kernels of the latent-charge long range of periodic frames, by the
// smooth particle-mesh Ewald method (schema and formulas in ops.cc, the
// evaluation in deepmd.dpmodel.long_range.reciprocal).
//
// Every frame owns a mesh of n1 x n2 x n3 points spanning its cell. The
// charges spread to the mesh with cardinal B-splines of order p along the
// fractional coordinates s = r B^-1, the lattice vectors being the rows of the
// cell B: the scaled coordinate u_d = n_d s_d reaches the p points
// floor(u_d) - p + 1, ..., floor(u_d) with the weights M_p(u_d - m). A real
// FFT gives the half spectrum Q(m) of the charge mesh, and the influence
// function
//
//   G(m) = prefactor * K^(k_m) / V * prod_d |D_d(m_d)|^-2,  k_m = 2 pi B^-1 m,
//
// with the Fourier transform K^ of the kernel and the assignment factor
// D_d(m) = sum_l M_p(l + 1) exp(2 pi i m l / n_d), turns it into the
// potential mesh, the unnormalized inverse transform of G Q. The potential at
// a node is its interpolation by the B-splines of the node, less the potential
// prefactor * K(0) q of the charge at itself, and the force at fixed charges
// the negative gradient of that interpolation times the charges. The zero mode
// and the modes at the Nyquist frequency of an axis, which have no unique wave
// number, carry no weight.
//
// The virial of a frame is that of the strain of its cell, under which the
// fractional coordinates stay put while k_m and the volume change:
//
//   W = sum_m e_m (1 + 2 dln K^ / d(k^2) k_m (x) k_m),  e_m = G |Q|^2 / 2,
//
// the sum over the full spectrum, every interior plane of the half spectrum
// counting twice. Its per-node share is F_i (x) r_i, the force index first,
// plus the rest of W shared evenly over the charged nodes.
//
// The charges spread in 64-bit fixed point, so that the mesh, and every
// output, does not depend on the order of the atomic additions. The sums over
// the modes and over the nodes of a frame add float64 sums in a fixed order.
// The meshes, the transforms and the influence function are float32, against
// a float64 throughput of a small fraction of the float32 one on many
// devices; the B-spline weights are evaluated in float64, whose rounding to
// float32 leaves their sum unbiased. The forces then carry the rounding of
// float32, and the energy of a frame that of the reciprocal sum including the
// interaction of every charge with itself, which the self term cancels: a few
// 1e-7 of the self energy.
//
// The nodes whose outputs a call evaluates, its owners, are either every node
// or, across the domains of a decomposed system, the charged nodes of one MPI
// rank, whose frame then holds the charged nodes of every rank. Each rank
// interpolates a replicated mesh only at its owners. With partitioned
// transforms it interpolates its modes at all nodes and returns partial
// potentials and forces to their owners. The self correction and the
// charge-gradient projection act on the combined potential.

#include <ATen/cuda/CUDAContext.h>
#include <torch/types.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "long_range/gpu/nv/charge_sum.h"
#include "long_range/gpu/nv/frame_sums.cuh"
#include "mesh.cuh"

namespace {

using namespace deepmd::long_range::pme;
using deepmd::long_range::kSog;

// Resolution of the fixed-point charge mesh: 2^-40 e, far below the float32
// precision of the raw charges, for a sum of at most 2^23 e at a point.
constexpr float kFixedScaleFloat = 1099511627776.f;  // 2^40

// Writes, one thread per node and axis, the stencils of the charged nodes
// along the three axes of their meshes, and, on the thread of the first axis,
// the charges of every node, shifted in the constrained channel and zero on
// the nodes that carry none. Every float64 warp instruction occupies the
// float64 pipe of the device whatever the number of its active lanes, so the
// float64 work of a node runs here with every lane busy rather than in the
// warps of the kernels that spread and interpolate.
template <int kOrder>
__global__ void __launch_bounds__(kThreads)
    node_stencils(const double* __restrict__ coord,
                  const float* __restrict__ charge,
                  const bool* __restrict__ node_mask,
                  const int64_t* __restrict__ frame_ptr,
                  const FrameMesh<float>* __restrict__ frames,
                  const double* __restrict__ frame_stat,
                  int frame_count,
                  int64_t node_count,
                  int channels,
                  int channel,
                  FrequencyPartition partition,
                  AxisStencil<kOrder, float>* __restrict__ stencils,
                  float* __restrict__ node_charge) {
  for (int64_t index = blockIdx.x * int64_t{blockDim.x} + threadIdx.x;
       index < 3 * node_count; index += int64_t{gridDim.x} * blockDim.x) {
    const int64_t node = index / 3;
    const int axis = static_cast<int>(index - 3 * node);
    const int f = frame_of(frame_ptr, frame_count, node);
    const bool charged = f >= 0 && node_mask[node];
    if (charged) {
      axis_stencil<kOrder, CUFFT_R2C>(coord + 3 * node, frames[f], axis,
                                      partition, stencils[index]);
    }
    if (axis == 0) {
      const double shift = charged && channel >= 0
                               ? frame_stat[f * kStatWidth + kStatShift]
                               : 0.0;
      for (int c = 0; c < channels; ++c) {
        const double raw = charged ? charge[node * channels + c] : 0.0;
        node_charge[node * channels + c] =
            static_cast<float>(c == channel ? raw - shift : raw);
      }
    }
  }
}

// Rounds ``x`` to the nearest integer, ties to even, as __float2ll_rn does,
// without occupying the float64 pipe. Magnitudes below 2^23 fit a signed
// 32-bit conversion. Larger finite values are exact integers, a 24-bit
// significand times 2^exponent. Magnitudes of 2^63 and beyond, infinities
// and NaN saturate.
__device__ __forceinline__ long long float_to_fixed(float x) {
  const unsigned bits = __float_as_uint(x);
  const int biased = static_cast<int>((bits >> 23) & 0xffu);
  const int exponent = biased - 150;
  if (exponent < 0) {
    return __float2int_rn(x);
  }
  if (exponent >= 40) {
    return bits >> 31 ? std::numeric_limits<long long>::min()
                      : std::numeric_limits<long long>::max();
  }
  const long long significand = (bits & 0x7fffffu) | 0x800000u;
  const long long magnitude = significand << exponent;
  return bits >> 31 ? -magnitude : magnitude;
}

// Spreads the charges of the charged nodes to the meshes of their frames, one
// warp per node, one pass per channel.
template <int kOrder>
__global__ void __launch_bounds__(kStencilWarps* kWarp)
    spread_charges(const bool* __restrict__ node_mask,
                   const int64_t* __restrict__ frame_ptr,
                   const FrameMesh<float>* __restrict__ frames,
                   const AxisStencil<kOrder, float>* __restrict__ stencils,
                   const float* __restrict__ node_charge,
                   int frame_count,
                   int64_t node_count,
                   int channels,
                   FrequencyPartition partition,
                   unsigned long long* __restrict__ mesh) {
  __shared__ AxisStencil<kOrder, float> shared[kStencilWarps][3];
  const int warp = threadIdx.x / kWarp;
  const int lane = threadIdx.x % kWarp;
  const AxisStencil<kOrder, float>* axes = shared[warp];
  for (int64_t node = int64_t{blockIdx.x} * kStencilWarps + warp;
       node < node_count; node += int64_t{gridDim.x} * kStencilWarps) {
    const int f = frame_of(frame_ptr, frame_count, node);
    if (f < 0 || !node_mask[node]) {
      continue;
    }
    load_stencil<kOrder>(stencils, node, lane, shared[warp]);
    const FrameMesh<float>& grid = frames[f];
    for (int c = 0; c < channels; ++c) {
      const float q = node_charge[node * channels + c] * kFixedScaleFloat;
      unsigned long long* channel_mesh =
          mesh + grid.offset + c * mesh_points(partition.local(grid));
      spread(axes, q, lane, [=](int index, float value) {
        atomicAdd(channel_mesh + index,
                  static_cast<unsigned long long>(float_to_fixed(value)));
      });
    }
    // The stencil of the next node of the warp overwrites this one.
    __syncwarp();
  }
}

// Converts the fixed-point mesh to the float32 mesh that the transforms read.
__global__ void fixed_to_float(int64_t count,
                               const unsigned long long* __restrict__ fixed,
                               float* __restrict__ mesh) {
  constexpr float kFixedInverse = 1.f / kFixedScaleFloat;
  for (int64_t index = blockIdx.x * int64_t{blockDim.x} + threadIdx.x;
       index < count; index += int64_t{gridDim.x} * blockDim.x) {
    mesh[index] =
        __ll2float_rn(static_cast<long long>(fixed[index])) * kFixedInverse;
  }
}

// The influence function of one frame on its half spectrum: multiplies every
// mode of the spectra of the channels by G in place and sums, per block, the
// requested virial, xx yy zz xy xz yz. The modes are
// evaluated in float32, the precision of the transforms, summed in float32
// over the modes of a row that a lane takes, and in float64 over the rows.
constexpr int kModeSums = 6;

// One lane for each independent tensor component reads the block total.
__device__ __forceinline__ double sum_modes(const double (&value)[kModeSums]) {
  __shared__ double partial[kModeSums][kThreads];
#pragma unroll
  for (int s = 0; s < kModeSums; ++s) {
    partial[s][threadIdx.x] = value[s];
  }
  __syncthreads();
  // Each component occupies one warp. Reduce the high thread bits
  // in registers, then the low bits by shuffling, in the same tree.
  constexpr int warps = kThreads / kWarp;
  static_assert(warps >= kModeSums && (warps & (warps - 1)) == 0);
  const int component = threadIdx.x / kWarp;
  const int lane = threadIdx.x % kWarp;
  if (component < kModeSums) {
    double row[warps];
#pragma unroll
    for (int w = 0; w < warps; ++w) {
      row[w] = partial[component][w * kWarp + lane];
    }
#pragma unroll
    for (int stride = warps / 2; stride; stride /= 2) {
#pragma unroll
      for (int w = 0; w < stride; ++w) {
        row[w] += row[w + stride];
      }
    }
    const double total = warp_sum(row[0]);
    if (lane == 0) {
      partial[component][0] = total;
    }
  }
  __syncthreads();
  return threadIdx.x < kModeSums ? partial[threadIdx.x][0] : 0.;
}

template <bool kStress, bool kSplit = false>
__global__ void __launch_bounds__(kThreads)
    apply_influence(const FrameMesh<float>* __restrict__ frame,
                    FrequencyPartition partition,
                    int channels,
                    int kernel,
                    const double* __restrict__ coefficient,
                    int gaussians,
                    const float* __restrict__ factor,
                    float2* __restrict__ spectrum,
                    double* __restrict__ block_sum) {
  __shared__ KernelTerms<float> terms;
  load_kernel_terms(kernel, coefficient, gaussians, terms);
  __syncthreads();
  const FrameMesh<float>& mesh = *frame;
  const int n1 = mesh.n[0];
  const int n2 = mesh.n[1];
  const int n3 = mesh.n[2];
  const auto* dims = kSplit ? partition.grid.n : mesh.n;
  const int half = dims[2] / 2 + 1;
  const int rows = dims[0] * dims[1];
  const int modes = rows * half;
  // k_a = sum_d reciprocal[3 a + d] m_d = 2 pi sum_d (B^-1)_ad m_d
  float reciprocal[9];
#pragma unroll
  for (int k = 0; k < 9; ++k) {
    reciprocal[k] = mesh.reciprocal[k];
  }
  const float scale = mesh.influence_scale;
  // Every warp takes rows (i1, i2) of the half spectrum, its lanes the modes
  // of a row, which lie contiguously.
  const int lane = threadIdx.x % kWarp;
  const int warps = gridDim.x * (kThreads / kWarp);
  double sum[kModeSums] = {};
  for (int row = blockIdx.x * (kThreads / kWarp) + threadIdx.x / kWarp;
       row < rows; row += warps) {
    float row_sum[kModeSums] = {};
    const int u = row / dims[1];
    const int v = row - u * dims[1];
    const int i1 = kSplit ? partition.real_frequency(0, u) : u;
    const int i2 = kSplit ? partition.real_frequency(1, v) : v;
    const int m1 = i1 <= n1 / 2 ? i1 : i1 - n1;
    const int m2 = i2 <= n2 / 2 ? i2 : i2 - n2;
    const bool row_weightless = 2 * m1 == n1 || 2 * m2 == n2;
    float k_row[3];
#pragma unroll
    for (int a = 0; a < 3; ++a) {
      k_row[a] = reciprocal[3 * a] * m1 + reciprocal[3 * a + 1] * m2;
    }
    const float row_factor = scale * factor[i1] * factor[n1 + i2];
    for (int i3 = lane; i3 < half; i3 += kWarp) {
      // A split last axis can represent negative physical frequencies.
      const int w = kSplit ? partition.real_frequency(2, i3) : i3;
      const int m3 = kSplit && w > n3 / 2 ? w - n3 : w;
      const int factor3 = n1 + n2 + (kSplit ? abs(m3) : i3);
      const bool weightless =
          row_weightless || 2 * m3 == n3 || (m1 == 0 && m2 == 0 && m3 == 0);
      float influence = 0.f;
      float influence_slope = 0.f;
      float k[3] = {0.f, 0.f, 0.f};
      if (!weightless) {
#pragma unroll
        for (int a = 0; a < 3; ++a) {
          k[a] = k_row[a] + reciprocal[3 * a + 2] * m3;
        }
        const float k_sq = k[0] * k[0] + k[1] * k[1] + k[2] * k[2];
        float transform;
        float slope;
        kernel_transform(kernel, terms, gaussians, k_sq, transform, slope);
        influence = row_factor * transform * factor[factor3];
        influence_slope = row_factor * slope * factor[factor3];
      }
      // An interior plane of the half spectrum stands for its mirror as well.
      const float multiplicity = i3 == 0 ? 1.f : 2.f;
      const int index = row * half + i3;
      float power = 0.f;
      for (int c = 0; c < channels; ++c) {
        float2& value = spectrum[int64_t{c} * modes + index];
        power += value.x * value.x + value.y * value.y;
        value.x *= influence;
        value.y *= influence;
      }
      if constexpr (kStress) {
        const float energy = power * (0.5f * multiplicity * influence);
        // Twice the derivative of the energy of the mode with respect to k^2,
        // formed from the derivative of the transform, which stays defined
        // where the transform vanishes.
        const float twice = power * (multiplicity * influence_slope);
        row_sum[0] += energy + twice * k[0] * k[0];
        row_sum[1] += energy + twice * k[1] * k[1];
        row_sum[2] += energy + twice * k[2] * k[2];
        row_sum[3] += twice * k[0] * k[1];
        row_sum[4] += twice * k[0] * k[2];
        row_sum[5] += twice * k[1] * k[2];
      }
    }
#pragma unroll
    for (int s = 0; s < kModeSums; ++s) {
      sum[s] += row_sum[s];
    }
  }
  if constexpr (kStress) {
    const double result = sum_modes(sum);
    if (threadIdx.x < kModeSums) {
      block_sum[blockIdx.x * kModeSums + threadIdx.x] = result;
    }
  }
}

// Adds the block sums of apply_influence into the virial of the frame,
// row-major: every thread sums a fixed strided subset of the blocks, and the
// block adds the thread sums in a fixed order.
__global__ void __launch_bounds__(kThreads)
    mode_virial(const double* __restrict__ block_sum,
                int block_count,
                double* __restrict__ virial) {
  double value[kModeSums] = {};
  for (int block = threadIdx.x; block < block_count; block += kThreads) {
#pragma unroll
    for (int s = 0; s < kModeSums; ++s) {
      value[s] += block_sum[block * kModeSums + s];
    }
  }
  const double result = sum_modes(value);
  constexpr int kEntry[kModeSums][2] = {{0, 0}, {4, 4}, {8, 8},
                                        {1, 3}, {2, 6}, {5, 7}};
  if (threadIdx.x < kModeSums) {
    virial[kEntry[threadIdx.x][0]] = result;
    virial[kEntry[threadIdx.x][1]] = result;
  }
}

// Interpolates at the local owners or at every node for a partitioned mesh,
// one warp per node and one pass per channel. The mesh potential phi^rec_c
// includes the response of the charge at itself. The force holds charges
// fixed. Uncharged nodes get zeros. Every lane sums its points in float32, the
// precision of the meshes, and the warp adds the lane sums.
template <int kOrder, bool kForces>
__global__ void __launch_bounds__(kStencilWarps* kWarp)
    interpolate_owners(const bool* __restrict__ node_mask,
                       const int64_t* __restrict__ frame_ptr,
                       const FrameMesh<float>* __restrict__ frames,
                       const AxisStencil<kOrder, float>* __restrict__ stencils,
                       const float* __restrict__ node_charge,
                       const float* __restrict__ potential_mesh,
                       int frame_count,
                       int owner_begin,
                       int owner_count,
                       int channels,
                       FrequencyPartition partition,
                       int packet_width,
                       float* __restrict__ potential,
                       float* __restrict__ force) {
  __shared__ AxisStencil<kOrder, float> shared[kStencilWarps][3];
  const int warp = threadIdx.x / kWarp;
  const int lane = threadIdx.x % kWarp;
  const AxisStencil<kOrder, float>* axes = shared[warp];
  const bool split = partition.axes != 0;
  for (int64_t owner = int64_t{blockIdx.x} * kStencilWarps + warp;
       owner < owner_count; owner += gridDim.x * kStencilWarps) {
    const int64_t node = owner_begin + owner;
    auto* phi_out = potential + owner * (split ? packet_width : channels);
    auto* force_out =
        kForces ? (split ? phi_out + channels : force + 3 * owner) : nullptr;
    if (split && channels + 3 < packet_width && lane == 0) {
      phi_out[channels + 3] = 0.f;
    }
    const int f = frame_of(frame_ptr, frame_count, node);
    if (f < 0 || !node_mask[node]) {
      for (int c = lane; c < channels; c += kWarp) {
        phi_out[c] = 0.f;
      }
      if (kForces && lane < 3) {
        force_out[lane] = 0.f;
      }
      continue;
    }
    load_stencil<kOrder>(stencils, node, lane, shared[warp]);
    const FrameMesh<float>& grid = frames[f];
    // The derivative of sum_c q_c phi_c with respect to u_d.
    float gradient[3] = {0.f, 0.f, 0.f};
    for (int c = 0; c < channels; ++c) {
      const float* channel_mesh =
          potential_mesh + grid.offset + c * mesh_points(partition.local(grid));
      float slope[3] = {};
      const float phi = interpolate(axes, channel_mesh, lane, slope);
      const float q = node_charge[node * channels + c];
#pragma unroll
      for (int d = 0; d < 3; ++d) {
        gradient[d] += q * slope[d];
      }
      if (lane == 0) {
        phi_out[c] = phi;
      }
    }
    if (kForces && lane < 3) {
      // F_j = -sum_d dE/du_d n_d (B^-1)_jd
      force_out[lane] = gradient[0] * grid.gradient_to_force[3 * lane] +
                        gradient[1] * grid.gradient_to_force[3 * lane + 1] +
                        gradient[2] * grid.gradient_to_force[3 * lane + 2];
    }
    // The stencil of the next node of the warp overwrites this one.
    __syncwarp();
  }
}

// Add the even and odd partials in rank order and unpack owner fields.
__global__ void collect_fields(const float* __restrict__ incoming,
                               int64_t owners,
                               int channels,
                               int width,
                               float* __restrict__ potential,
                               float* __restrict__ force) {
  for (int64_t i = int64_t{blockIdx.x} * blockDim.x + threadIdx.x; i < owners;
       i += int64_t{gridDim.x} * blockDim.x) {
    const float* first = incoming + i * width;
    const float* second = first + owners * width;
    for (int c = 0; c < channels; ++c) {
      potential[i * channels + c] = first[c] + second[c];
    }
#pragma unroll
    for (int a = 0; a < 3; ++a) {
      force[3 * i + a] = first[channels + a] + second[channels + a];
    }
  }
}

// The potential prefactor * K(0) of a unit charge at itself, which the
// potential mesh holds and the potential of a node excludes, for every thread
// of the block.
__device__ double self_potential(int kernel,
                                 const double* __restrict__ coefficient,
                                 int gaussians,
                                 double prefactor) {
  __shared__ double self;
  if (threadIdx.x == 0) {
    self = prefactor * contact_value(kernel, coefficient, gaussians);
  }
  __syncthreads();
  return self;
}

// Per-frame sums over one slice of the owners: the potential of the charged
// owners in the constrained channel, the number of charged owners and the
// nine components of sum_i F_i (x) r_i.
constexpr int kOwnerSums = 11;

template <bool kMoments>
__global__ void __launch_bounds__(kFrameThreads)
    owner_slices(const float* __restrict__ potential,
                 const float* __restrict__ force,
                 const double* __restrict__ owner_coord,
                 const float* __restrict__ owner_charge,
                 const bool* __restrict__ owner_mask,
                 const int64_t* __restrict__ owner_frame_ptr,
                 int channels,
                 int channel,
                 int kernel,
                 const double* __restrict__ coefficient,
                 int gaussians,
                 double prefactor,
                 double* __restrict__ slice_sum) {
  const double self = self_potential(kernel, coefficient, gaussians, prefactor);
  const NodeRange slice = slice_of_frame(owner_frame_ptr);
  constexpr int kWidth = kMoments ? kOwnerSums : 1;
  double value[kWidth] = {};
  for (int64_t owner = slice.begin + threadIdx.x; owner < slice.end;
       owner += kFrameThreads) {
    if (!owner_mask[owner]) {
      continue;
    }
    if (channel >= 0) {
      value[0] += double{potential[owner * channels + channel]} -
                  self * owner_charge[owner * channels + channel];
    }
    if constexpr (kMoments) {
      value[1] += 1.0;
      for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
          value[2 + 3 * a + b] +=
              double{force[owner * 3 + a]} * owner_coord[owner * 3 + b];
        }
      }
    }
  }
  write_slice_sum<kWidth>(value, slice_sum);
}

// Adds the slice sums of owner_slices of every frame in slice order.
__global__ void owner_totals(const double* __restrict__ slice_sum,
                             int slice_count,
                             int width,
                             double* __restrict__ total) {
  if (threadIdx.x >= width) {
    return;
  }
  double value = 0.0;
  for (int slice = 0; slice < slice_count; ++slice) {
    value += slice_sum[(int64_t{blockIdx.x} * slice_count + slice) * width +
                       threadIdx.x];
  }
  total[blockIdx.x * width + threadIdx.x] = value;
}

// Writes the outputs of every owner: the atomic energy q . phi / 2 with phi =
// phi^rec - prefactor K(0) q, the charge gradient w (phi - [c = ch] mean), and
// the virial F (x) r plus the share of the rest of the virial W of the frame
// over its charged nodes. The first threads write the share of the virial of
// every frame held by the owners, sum_i F_i (x) r_i + n (W - sum_j F_j (x)
// r_j) / N over the n charged owners of the N charged nodes of the frame.
// ``owner_local`` holds the owner sums of this domain, ``owner_total`` those
// of every domain.
__global__ void finish_owners(const float* __restrict__ potential,
                              const float* __restrict__ force,
                              const double* __restrict__ owner_coord,
                              const float* __restrict__ owner_charge,
                              const bool* __restrict__ owner_mask,
                              const int64_t* __restrict__ owner_frame_ptr,
                              const double* __restrict__ frame_virial,
                              const double* __restrict__ owner_local,
                              const double* __restrict__ owner_total,
                              int owner_width,
                              const double* __restrict__ frame_stat,
                              int frame_count,
                              int owner_count,
                              int channels,
                              int channel,
                              int kernel,
                              const double* __restrict__ coefficient,
                              int gaussians,
                              double prefactor,
                              double* __restrict__ atom_energy,
                              float* __restrict__ charge_gradient,
                              float* __restrict__ atom_virial,
                              double* __restrict__ domain_virial) {
  const double self = self_potential(kernel, coefficient, gaussians, prefactor);
  const int start = blockIdx.x * blockDim.x + threadIdx.x;
  const int threads = gridDim.x * blockDim.x;
  const int entries = domain_virial ? 9 * frame_count : 0;
  for (int index = start; index < entries; index += threads) {
    const int f = index / 9;
    const int k = index - 9 * f;
    const double count = owner_total[f * kOwnerSums + 1];
    const double* local = owner_local + f * kOwnerSums;
    const double rest =
        count > 0.0
            ? (frame_virial[index] - owner_total[f * kOwnerSums + 2 + k]) /
                  count
            : 0.0;
    domain_virial[index] = local[2 + k] + local[1] * rest;
  }
  for (int owner = start; owner < owner_count; owner += threads) {
    const int f = frame_of(owner_frame_ptr, frame_count, owner);
    const bool charged = f >= 0 && owner_mask[owner];
    const double mean = charged && channel >= 0 && charge_gradient
                            ? owner_total[f * owner_width] /
                                  frame_stat[f * kStatWidth + kStatCount]
                            : 0.0;
    double energy = 0.0;
    for (int c = 0; c < channels; ++c) {
      const int64_t entry = int64_t{owner} * channels + c;
      const double q = owner_charge[entry];
      const double phi = charged ? potential[entry] - self * q : 0.0;
      energy += q * phi;
      if (charge_gradient) {
        charge_gradient[entry] =
            static_cast<float>(c == channel ? phi - mean : phi);
      }
    }
    atom_energy[owner] = 0.5 * energy;
    if (!atom_virial) {
      continue;
    }
    const double count = charged ? owner_total[f * kOwnerSums + 1] : 1.0;
    for (int a = 0; a < 3; ++a) {
      for (int b = 0; b < 3; ++b) {
        const int k = 3 * a + b;
        const double moment = charged ? double{force[int64_t{owner} * 3 + a]} *
                                            owner_coord[int64_t{owner} * 3 + b]
                                      : 0.0;
        const double rest = charged ? (frame_virial[f * 9 + k] -
                                       owner_total[f * kOwnerSums + 2 + k]) /
                                          count
                                    : 0.0;
        atom_virial[int64_t{owner} * 9 + k] = static_cast<float>(moment + rest);
      }
    }
  }
}

}  // namespace

namespace deepmd {
namespace long_range {

// A two-rank return exchanges one potential per channel and a force per
// node. Only large, sparsely occupied meshes amortize this exchange and the
// extra interpolation. The decision uses the common mesh and gathered rows,
// independent of local occupancy, output requests and device properties.
static pme::FrequencyPartition partition_mesh(const pme::MeshShape& mesh,
                                              int64_t nodes,
                                              const torch::Tensor& comm) {
  const auto points = pme::mesh_points(mesh);
  if (points >= (1 << 22) && points / 128 >= nodes &&
      domain_extent(comm) == nodes && domain_count(comm) == 2) {
    for (int d = 0; d < 3; ++d) {
      if (mesh.n[d] % 4 == 2) {
        const int axis = 1 << d;
        return {axis, domain_rank(comm) << d, mesh.subgrid(axis)};
      }
    }
  }
  return {};
}

ChargeSumOutputs mesh_sum(const torch::Tensor& coord,
                          const torch::Tensor& charge,
                          const torch::Tensor& node_mask,
                          const torch::Tensor& n_node_per_frame,
                          const torch::Tensor& total_charge,
                          const torch::Tensor& box,
                          const torch::Tensor& coefficient,
                          int64_t kernel,
                          int64_t channel,
                          double prefactor,
                          int64_t order,
                          double spacing,
                          int owner_begin,
                          int owner_count,
                          const torch::Tensor* communicator,
                          LocalNodeExtent::Tally tally,
                          CanonicalWorkspace* storage) {
  using namespace pme;

  TORCH_CHECK(order >= 2 && order <= kMaxOrder,
              "latent_charge_sum: the B-spline order must lie in [2, ",
              kMaxOrder, "], got ", order);
  TORCH_CHECK(std::isfinite(spacing) && spacing > 0.0,
              "latent_charge_sum: the mesh spacing must be positive, got ",
              spacing);
  const int64_t node_count = coord.size(0);
  TORCH_CHECK(node_count < std::numeric_limits<int>::max(),
              "latent_charge_sum: too many nodes");
  const int frame_count = static_cast<int>(n_node_per_frame.size(0));
  const int channels = static_cast<int>(charge.size(1));
  const int gaussians =
      kernel == kSog ? static_cast<int>(coefficient.numel() / 2) : 0;
  const auto double_options = coord.options();
  const bool every_node = owner_begin == 0 && owner_count == node_count;
  const bool forces = LocalNodeExtent::forces(tally);
  const bool stress = LocalNodeExtent::stress(tally);
  const bool atomic = tally == LocalNodeExtent::Tally::Atomic;
  // One rank can request atomic virials while another omits its tally.
  // Every domain contributes all force moments in the same collective.
  // A full-frame global virial on one device is already the mode sum.
  const bool moments = atomic || communicator;
  const bool interpolate_force = forces || moments;
  const int owner_width =
      moments ? kOwnerSums : (forces && channel >= 0 ? 1 : 0);
  const auto stream = at::cuda::getCurrentCUDAStream();
  // The device reads pinned cells in place, and a copy of pageable ones; a
  // CUDA graph that captures the call reads the cells again at every replay,
  // which only pinned memory allows.
  const StreamCapture capture = stream_capture(stream);
  const bool pinned = box.is_pinned();
  TORCH_CHECK(capture.status == cudaStreamCaptureStatusNone || pinned,
              "latent_charge_sum: a CUDA graph that captures periodic frames "
              "reads their cells at every replay, from box in pinned memory");

  // === Step 1. The meshes of the frames, sized on the host ===
  std::vector<MeshShape> frames(frame_count);
  std::vector<std::shared_ptr<MeshPlans>> plans(frame_count);
  const double* cells = box.data_ptr<double>();
  int64_t mesh_total = 0;
  int64_t spectrum_size = 0;
  int mode_blocks = 1;
  size_t work_bytes = 0;
  FrequencyPartition partition{};
  for (int f = 0; f < frame_count; ++f) {
    frames[f] = frame_mesh_size(cells + 9 * f, spacing);
    frames[f].offset = mesh_total;
    const auto plan_for = [&](int axes) {
      return mesh_plans(frames[f], channels, static_cast<int>(order), capture,
                        stream, CUFFT_R2C, axes);
    };
    if (communicator) {
      // A distributed call contains one frame. A warm transport can switch
      // directly from MPI to capture, even for a different mesh. Prepare the
      // split plan on the eager stream without allocating a second workspace.
      partition = partition_mesh(frames[f], node_count, *communicator);
      if (partition.axes && !has_domain_transpose(*communicator)) {
        plan_for(partition.axes);
        partition = {};
      }
    }
    const auto& grid = partition.local(frames[f]);
    mesh_total += channels * mesh_points(grid);
    const int half = grid.n[2] / 2 + 1;
    spectrum_size = std::max(spectrum_size,
                             int64_t{channels} * grid.n[0] * grid.n[1] * half);
    mode_blocks = std::max(mode_blocks, influence_blocks(grid));
    plans[f] = plan_for(partition.axes);
    work_bytes = std::max(work_bytes, plans[f]->work_bytes);
  }

  // A peer may request a virial even when the local tally omits it.
  const bool split = partition.axes != 0;
  const bool mode_stress = split || stress;
  // The domain transpose moves eight-byte words without arithmetic. Each
  // packet holds C potentials and three forces, padded to a whole word.
  const int packet_width = split ? (channels + 4) / 2 * 2 : 0;

  // === Step 2. The buffers of the call ===
  const int slice_count = frame_slices(node_count, frame_count);
  // Eleven double accumulators per owner make this reduction bandwidth
  // limited only when enough independent slices can run concurrently.
  const int owner_slice_count =
      frame_slices(owner_count, frame_count, kFrameThreads);
  const int64_t stencil_bytes = dispatch_order_value(order, [](auto constant) {
    using Stencil = AxisStencil<decltype(constant)::value, float>;
    return static_cast<int64_t>(sizeof(Stencil));
  });
  auto [atom_energy, charge_gradient, force, atom_virial, virial] =
      charge_outputs(charge, owner_count, frame_count, tally);
  Workspace workspace;
  const int64_t frames_at =
      workspace.reserve<uint8_t>(sizeof(FrameMesh<float>) * frame_count);
  const int64_t cells_at =
      workspace.reserve<double>(pinned ? 0 : int64_t{frame_count} * 9);
  const int64_t frame_ptr_at = workspace.reserve<int64_t>(frame_count + 1);
  const int64_t slice_charge_at =
      workspace.reserve<double>(int64_t{frame_count} * slice_count * 2);
  const int64_t frame_stat_at =
      workspace.reserve<double>(int64_t{frame_count} * kStatWidth);
  const int64_t stencils_at =
      workspace.reserve<uint8_t>(3 * node_count * stencil_bytes);
  const int64_t node_charge_at =
      workspace.reserve<float>(node_count * channels);
  // The potential mesh of a frame overwrites its charge mesh, which its
  // forward transform has consumed.
  // After interpolation the two mesh buffers serve as the outgoing and
  // incoming packets. Either domain can own the entire frame.
  const auto packet_size = node_count * packet_width;
  const int64_t mesh_at =
      workspace.reserve<float>(std::max(mesh_total, 2 * packet_size));
  // Once the fixed-point mesh has been converted, the transform can reuse
  // its storage for the half spectrum and cuFFT scratch. The spectrum and
  // fixed mesh both have eight-byte entries. The former spans at most one
  // frame, whereas the latter spans every frame of the batch.
  const int64_t spectrum_at =
      workspace.reserve<float2>(std::max(spectrum_size, packet_size / 2));
  const size_t tail_bytes = sizeof(int64_t) * (mesh_total - spectrum_size);
  const int64_t work_at =
      workspace.reserve<uint8_t>(std::max(work_bytes, tail_bytes));
  const int64_t block_sum_at =
      workspace.reserve<double>(int64_t{mode_blocks} * kModeSums);
  // A split frame appends its mode virial to the existing owner reduction.
  const int64_t owner_terms = int64_t{frame_count} * kOwnerSums;
  const int64_t reduction_terms = owner_terms + (split ? 9 : 0);
  const int64_t owner_local_at =
      workspace.reserve<double>(owner_terms + int64_t{frame_count} * 9);
  const int64_t owner_total_at =
      workspace.reserve<double>(communicator ? reduction_terms : 0);
  // A session can change ownership while retaining the same global frame.
  const auto capacity = storage && communicator ? node_count : owner_count;
  const int64_t force_at =
      workspace.reserve<float>(moments && !forces ? 3 * capacity : 0);
  const int64_t potential_at = workspace.reserve<float>(capacity * channels);
  const int64_t owner_slice_at = workspace.reserve<double>(
      int64_t{frame_count} *
      frame_slices(capacity, frame_count, kFrameThreads) * kOwnerSums);
  workspace.allocate(coord.device(), storage);
  auto* frames_ptr = workspace.at<FrameMesh<float>>(frames_at);
  auto* frame_ptr = workspace.at<int64_t>(frame_ptr_at);
  auto* slice_charge = workspace.at<double>(slice_charge_at);
  auto* frame_stat = workspace.at<double>(frame_stat_at);
  auto* node_charge = workspace.at<float>(node_charge_at);
  auto* fixed_mesh = workspace.at<unsigned long long>(spectrum_at);
  auto* charge_mesh = workspace.at<float>(mesh_at);
  float* potential_mesh = charge_mesh;
  auto* spectrum = workspace.at<float2>(spectrum_at);
  void* work = workspace.at<uint8_t>(work_at);
  auto* block_sum = workspace.at<double>(block_sum_at);
  auto* owner_local = workspace.at<double>(owner_local_at);
  auto* frame_virial = stress && !communicator ? virial.data_ptr<double>()
                                               : owner_local + owner_terms;
  auto* potential = workspace.at<float>(potential_at);
  auto* owner_slice = workspace.at<double>(owner_slice_at);
  const double* cell_data =
      device_cells(box, pinned ? nullptr : workspace.at<double>(cells_at));
  for (int f = 0; f < frame_count; ++f) {
    store_frame_mesh<<<1, kGeometryThreads, 0, stream>>>(
        frames[f], cell_data + 9 * f, prefactor, frames_ptr + f);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  C10_CUDA_CHECK(
      cudaMemsetAsync(fixed_mesh, 0, sizeof(int64_t) * mesh_total, stream));

  // === Step 3. The constraint, and the stencils and charges of the nodes ===
  const auto counts = n_node_per_frame.to(torch::kInt64).contiguous();
  frame_offsets<<<1, kOffsetThreads, 0, stream>>>(counts.data_ptr<int64_t>(),
                                                  frame_count, frame_ptr);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  // With no constraint the moment sum supplies the charged count.
  if (channel >= 0) {
    charge_slices<<<dim3(frame_count, slice_count), kFrameThreads, 0, stream>>>(
        charge.data_ptr<float>(), node_mask.data_ptr<bool>(), frame_ptr,
        channels, static_cast<int>(channel), slice_charge);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    charge_shift<<<(frame_count + kFrameThreads - 1) / kFrameThreads,
                   kFrameThreads, 0, stream>>>(
        slice_charge, slice_count, frame_count, total_charge.data_ptr<double>(),
        frame_stat);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  dispatch_order(order, [&](auto order_constant) {
    constexpr int kOrder = decltype(order_constant)::value;
    auto* node_stencil = workspace.at<AxisStencil<kOrder, float>>(stencils_at);
    // A short block spreads independent axes across the float64 pipes
    // even when the last wave contains only a few blocks.
    const int blocks = static_cast<int>(
        std::min<int64_t>((3 * node_count + kWarp - 1) / kWarp, 65535));
    node_stencils<kOrder><<<blocks, kWarp, 0, stream>>>(
        coord.data_ptr<double>(), charge.data_ptr<float>(),
        node_mask.data_ptr<bool>(), frame_ptr, frames_ptr, frame_stat,
        frame_count, node_count, channels, static_cast<int>(channel), partition,
        node_stencil, node_charge);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    // === Step 4. The charge meshes ===
    spread_charges<kOrder>
        <<<stencil_blocks_for(node_count), kStencilWarps * kWarp, 0, stream>>>(
            node_mask.data_ptr<bool>(), frame_ptr, frames_ptr, node_stencil,
            node_charge, frame_count, node_count, channels, partition,
            fixed_mesh);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  });
  fixed_to_float<<<blocks_for(mesh_total), kThreads, 0, stream>>>(
      mesh_total, fixed_mesh, charge_mesh);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  // === Step 5. Influence function and potential meshes, frame by frame ===
  for (int f = 0; f < frame_count; ++f) {
    const MeshShape& grid = frames[f];
    MeshPlans& plan = *plans[f];
    plan.transform(stream, work, charge_mesh + grid.offset, spectrum);
    const int blocks = influence_blocks(partition.local(grid));
    const auto apply = split    ? apply_influence<true, true>
                       : stress ? apply_influence<true>
                                : apply_influence<false>;
    apply<<<blocks, kThreads, 0, stream>>>(
        frames_ptr + f, partition, channels, static_cast<int>(kernel),
        coefficient.data_ptr<double>(), gaussians,
        plan.factor.data_ptr<float>(), spectrum, block_sum);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (mode_stress) {
      mode_virial<<<1, kThreads, 0, stream>>>(block_sum, blocks,
                                              frame_virial + 9 * f);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    plan.reconstruct(stream, work, spectrum, potential_mesh + grid.offset);
  }

  // === Step 6. Potential, force and virial of the owners ===
  // An energy-only domain retains the forces only through the moment sum.
  auto* force_data = forces    ? force.data_ptr<float>()
                     : moments ? workspace.at<float>(force_at)
                               : nullptr;
  const auto receivers = split ? node_count : owner_count;
  auto* partial = reinterpret_cast<float*>(spectrum);
  if (receivers) {
    dispatch_order(order, [&](auto order_constant) {
      constexpr int kOrder = decltype(order_constant)::value;
      const auto gather = interpolate_force ? interpolate_owners<kOrder, true>
                                            : interpolate_owners<kOrder, false>;
      gather<<<stencil_blocks_for(receivers), kStencilWarps * kWarp, 0,
               stream>>>(node_mask.data_ptr<bool>(), frame_ptr, frames_ptr,
                         workspace.at<AxisStencil<kOrder, float>>(stencils_at),
                         node_charge, potential_mesh, frame_count,
                         split ? 0 : owner_begin, receivers, channels,
                         partition, packet_width, split ? partial : potential,
                         force_data);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  if (split) {
    auto* incoming = potential_mesh;
    TORCH_CHECK(return_domain_rows(
                    *communicator, reinterpret_cast<const double*>(partial),
                    reinterpret_cast<double*>(incoming), packet_width / 2),
                "PME: the prepared device transpose is unavailable");
    if (owner_count) {
      collect_fields<<<blocks_for(owner_count), kThreads, 0, stream>>>(
          incoming, owner_count, channels, packet_width, potential, force_data);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  }
  torch::Tensor owner_frame_storage;
  const int64_t* owner_frame_ptr =
      owner_frame_offsets(every_node, frame_ptr, owner_count, counts.options(),
                          owner_frame_storage);
  const bool* owner_mask = node_mask.data_ptr<bool>() + owner_begin;
  const double* owner_coord = coord.data_ptr<double>() + 3 * owner_begin;
  const float* owner_charge = node_charge + int64_t{owner_begin} * channels;
  const double* owner_total = owner_local;
  if (owner_width) {
    const auto sum = moments ? owner_slices<true> : owner_slices<false>;
    sum<<<dim3(frame_count, owner_slice_count), kFrameThreads, 0, stream>>>(
        potential, force_data, owner_coord, owner_charge, owner_mask,
        owner_frame_ptr, channels, static_cast<int>(channel),
        static_cast<int>(kernel), coefficient.data_ptr<double>(), gaussians,
        prefactor, owner_slice);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    owner_totals<<<frame_count, 32, 0, stream>>>(owner_slice, owner_slice_count,
                                                 owner_width, owner_local);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (communicator) {
      auto* total = workspace.at<double>(owner_total_at);
      sum_over_domains(
          *communicator,
          torch::from_blob(owner_local, {reduction_terms}, double_options),
          torch::from_blob(total, {reduction_terms}, double_options));
      owner_total = total;
      if (split) {
        frame_virial = total + owner_terms;
      }
    }
  }
  const Float64Launch owner_launch =
      float64_launch(std::max<int64_t>(owner_count, 9 * frame_count));
  finish_owners<<<owner_launch.blocks, owner_launch.threads, 0, stream>>>(
      potential, force_data, owner_coord, owner_charge, owner_mask,
      owner_frame_ptr, frame_virial, owner_local, owner_total, owner_width,
      frame_stat, frame_count, owner_count, channels, static_cast<int>(channel),
      static_cast<int>(kernel), coefficient.data_ptr<double>(), gaussians,
      prefactor, atom_energy.data_ptr<double>(),
      forces ? charge_gradient.data_ptr<float>() : nullptr,
      atomic ? atom_virial.data_ptr<float>() : nullptr,
      stress && communicator ? virial.data_ptr<double>() : nullptr);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {atom_energy, charge_gradient, force, atom_virial, virial};
}

}  // namespace long_range
}  // namespace deepmd
