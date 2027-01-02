// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Device templates for the compressed degree-wise DPA4C descriptor.
//
// A destination row is scanned by one warp, by several warps of one block in
// a system too small to fill the device, or in bond-length windows by the
// warps of a co-scheduled block (graph_compress_kernel.cuh). The forward scan
// evaluates the tabulated radial branch and its shared mode profiles, applies
// the ordered PairFiLM amplitude -- per edge, or once per node in the folded
// scans of a single-type system -- and reduces both envelope masses together
// with every degree-wise moment over the destination CSR row; the readout
// follows as a launch of its own. The analytical backward runs one
// node-readout VJP followed by one edge recomputation scan that reproduces
// the amplitude instead of storing it.
//
// Degrees one and two carry the wide channel blocks and are contracted in
// closed form. Degrees three and four carry a single channel each, so their
// couplings run through a compact sparse Cartesian Gaunt table supplied as a
// compression artifact.

#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "device/nv/dpa4c/first/launch.h"
#include "device/nv/graph/contact/contact_clamp.cuh"
#include "dpa4c/harmonics.h"

namespace deepmd_dpa4c {

using deepmd::clamp_parameter;
using deepmd::clamp_slope;
using deepmd::clamped_separation;

constexpr unsigned kWarpMask = 0xffffffffu;
constexpr float kSqrtTwo = 1.4142135623730950488f;
constexpr float kSqrtThree = 1.7320508075688772935f;
constexpr float kInvSqrtTwo = 0.7071067811865475244f;
constexpr float kInvSqrtFive = 0.44721359549995793928f;
constexpr float kInvSqrtSix = 0.4082482904638630164f;

// === Warp primitives ===

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(kWarpMask, value, offset);
  }
  return __shfl_sync(kWarpMask, value, 0);
}

template <int Width>
__device__ __forceinline__ unsigned subwarp_mask(int leader) {
  if constexpr (Width == kWarpSize) {
    return kWarpMask;
  } else {
    return ((1u << Width) - 1u) << leader;
  }
}

template <int Width>
__device__ __forceinline__ float reduce_channel_groups(float value) {
  if constexpr (Width < kWarpSize) {
#pragma unroll
    for (int offset = Width; offset < kWarpSize; offset <<= 1) {
      value += __shfl_xor_sync(kWarpMask, value, offset);
    }
  }
  return value;
}

template <int Width>
__device__ __forceinline__ float subwarp_sum(float value, unsigned mask) {
#pragma unroll
  for (int offset = Width / 2; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(mask, value, offset, Width);
  }
  return value;
}

/// Butterfly sum over one edge group, which leaves the total on every lane.
/// The leading lane forms the same expression as `subwarp_sum`.
template <int Width>
__device__ __forceinline__ float subwarp_allsum(float value, unsigned mask) {
#pragma unroll
  for (int offset = Width / 2; offset > 0; offset >>= 1) {
    value += __shfl_xor_sync(mask, value, offset, Width);
  }
  return value;
}

/// Accumulate fixed-point forces without losing signed carries. The atomic
/// returns the preceding low word, so only equal signs followed by a sign
/// change cross a boundary. Opposite crossings cancel independently of the
/// order of the atomic additions. Bit zero records invalid contributions
/// independently of the net carry in the remaining bits.
__device__ __forceinline__ void accumulate_force(unsigned long long* words,
                                                 int component,
                                                 float value) {
  auto* carry = words + kForceCarry + component;
  if (!(fabsf(value) < kForceFixedLimit)) {
    atomicOr(carry, 1ull);
    return;
  }
  const auto delta =
      static_cast<unsigned long long>(__float2ll_rn(value * kForceFixedScale));
  const auto prior = atomicAdd(words + component, delta);
  const auto sum = prior + delta;
  if (((prior ^ sum) & (delta ^ sum)) >> 63) {
    atomicAdd(carry, (delta >> 63) ? -2ull : 2ull);
  }
}

/// Scatter the opposite endpoint's force and return the row's share.
/// A periodic image of the same node has no position derivative. Its raw
/// gradient still enters the virial and nonfinite values invalidate the frame.
__device__ __forceinline__ float accumulate_pair_force(
    unsigned long long* force,
    long row,
    long other,
    int component,
    float value) {
  if (row == other && isfinite(value)) {
    return 0.0f;
  }
  accumulate_force(force + other * kForceWords, component, -value);
  return value;
}

/// Component ``component`` of a Cartesian vector held in registers, chosen by
/// selects rather than by a runtime index, which would move the vector to
/// local memory.
__device__ __forceinline__ float vector_component(const float (&vector)[3],
                                                  int component) {
  return component == 0 ? vector[0] : (component == 1 ? vector[1] : vector[2]);
}

template <bool Canonical, typename index_t>
__device__ __forceinline__ long edge_at_position(
    long position, const index_t* destination_order) {
  if constexpr (Canonical) {
    return position;
  }
  return static_cast<long>(destination_order[position]);
}

// === Radial table ===

struct TableLocation {
  int index;
  float coordinate;
  bool clamped;
};

template <bool Canonical>
__device__ __forceinline__ TableLocation
locate_table(float radius, float stride, float table_max, int interval_count) {
  const float coordinate = fminf(fmaxf(radius, 0.0f), table_max);
  // Match the tensor lookup under fast math. The quotient selects the
  // interval and the rounded knot is the origin of its local polynomial.
  int index = static_cast<int>(__fdiv_rn(coordinate, stride));
  index = min(index, interval_count - 1);
  return {index, coordinate - __fmul_rn(static_cast<float>(index), stride),
          radius >= table_max};
}

/// Each even-width interval starts on a 16-byte boundary. Quartets for
/// all channels precede the two remaining coefficients of each channel.
struct TableRow {
  const float4* quartet;
  const float2* pair;
};

__device__ __forceinline__ TableRow table_row(const float* table,
                                              const TableLocation& location,
                                              int width) {
  const float* row = table + static_cast<long>(location.index) * width * 6;
  return {reinterpret_cast<const float4*>(row),
          reinterpret_cast<const float2*>(row + 4 * width)};
}

/// The six spline coefficients of one channel of an interval row. A caller
/// that evaluates several channels loads all of their coefficients before it
/// evaluates the first, so that the loads overlap.
struct TableCoefficients {
  float4 low;
  float2 high;
};

__device__ __forceinline__ TableCoefficients
table_coefficients(const TableRow& row, int channel) {
  return {__ldg(row.quartet + channel), __ldg(row.pair + channel)};
}

__device__ __forceinline__ float spline_value(const TableCoefficients& k,
                                              float x) {
  const float4 low = k.low;
  const float2 high = k.high;
  return low.x +
         (low.y + (low.z + (low.w + (high.x + high.y * x) * x) * x) * x) * x;
}

/// Evaluate the spline and its derivative as two independent Horner chains.
///
/// A simultaneous sweep that carries the derivative alongside the value issues
/// fewer instructions but serializes them into one chain of ten dependent
/// products; the two shorter chains below overlap and measure faster at the
/// widest channel profile.
__device__ __forceinline__ float2 spline_value_with_derivative(
    const TableCoefficients& k, float x, bool clamped) {
  const float4 low = k.low;
  const float2 high = k.high;
  const float value = spline_value(k, x);
  const float derivative =
      low.y + (2.0f * low.z +
               (3.0f * low.w + (4.0f * high.x + 5.0f * high.y * x) * x) * x) *
                  x;
  return make_float2(value, clamped ? 0.0f : derivative);
}

__device__ __forceinline__ float evaluate_table(const TableRow& row,
                                                int channel,
                                                float x) {
  return spline_value(table_coefficients(row, channel), x);
}

__device__ __forceinline__ float2 evaluate_table_with_derivative(
    const TableRow& row, int channel, float x, bool clamped) {
  return spline_value_with_derivative(table_coefficients(row, channel), x,
                                      clamped);
}

/// Accumulate the pair-conditioned radial mode residual of one channel.
///
/// Ranks four and eight read one and two float4 vectors, respectively,
/// from each of the mixing and profile arrays. Rank two reads one float2.
__device__ __forceinline__ void accumulate_modes(const float* mixing,
                                                 const float* profile,
                                                 int rank,
                                                 float& value) {
  int mode = 0;
  for (; mode + 4 <= rank; mode += 4) {
    const float4 weight = __ldg(reinterpret_cast<const float4*>(mixing + mode));
    const float4 shape = *reinterpret_cast<const float4*>(profile + mode);
    value = fmaf(weight.x, shape.x, value);
    value = fmaf(weight.y, shape.y, value);
    value = fmaf(weight.z, shape.z, value);
    value = fmaf(weight.w, shape.w, value);
  }
  if (mode < rank) {
    const float2 weight = __ldg(reinterpret_cast<const float2*>(mixing + mode));
    const float2 shape = *reinterpret_cast<const float2*>(profile + mode);
    value = fmaf(weight.x, shape.x, value);
    value = fmaf(weight.y, shape.y, value);
  }
}

/// Accumulate the mode residual and its distance derivative together.
__device__ __forceinline__ void accumulate_modes_with_derivative(
    const float* mixing,
    const float* profile,
    const float* slope,
    int rank,
    float& value,
    float& derivative) {
  int mode = 0;
  for (; mode + 4 <= rank; mode += 4) {
    const float4 weight = __ldg(reinterpret_cast<const float4*>(mixing + mode));
    const float4 shape = *reinterpret_cast<const float4*>(profile + mode);
    const float4 rate = *reinterpret_cast<const float4*>(slope + mode);
    value = fmaf(weight.x, shape.x, value);
    value = fmaf(weight.y, shape.y, value);
    value = fmaf(weight.z, shape.z, value);
    value = fmaf(weight.w, shape.w, value);
    derivative = fmaf(weight.x, rate.x, derivative);
    derivative = fmaf(weight.y, rate.y, derivative);
    derivative = fmaf(weight.z, rate.z, derivative);
    derivative = fmaf(weight.w, rate.w, derivative);
  }
  if (mode < rank) {
    const float2 weight = __ldg(reinterpret_cast<const float2*>(mixing + mode));
    const float2 shape = *reinterpret_cast<const float2*>(profile + mode);
    const float2 rate = *reinterpret_cast<const float2*>(slope + mode);
    value = fmaf(weight.x, shape.x, value);
    value = fmaf(weight.y, shape.y, value);
    derivative = fmaf(weight.x, rate.x, derivative);
    derivative = fmaf(weight.y, rate.y, derivative);
  }
}

__device__ __forceinline__ float c3_envelope(float radius, float rcut) {
  const float u = fminf(fmaxf(__fdiv_rn(rcut - radius, rcut), 0.0f), 1.0f);
  const float x = 1.0f - u;
  const float series = cutoff_series(x);
  const float u2 = u * u;
  return u2 * u2 * series;
}

__device__ __forceinline__ float c3_envelope_derivative(float radius,
                                                        float rcut) {
  if (radius <= 0.0f || radius >= rcut) {
    return 0.0f;
  }
  const float u = __fdiv_rn(rcut - radius, rcut);
  return __fdiv_rn(cutoff_slope(1.0f - u, u), rcut);
}

// === Edge geometry and angular basis ===

struct EdgeGeometry {
  float ux;
  float uy;
  float uz;
  __device__ __forceinline__ Harmonics harmonics() const {
    return {ux, uy, uz};
  }
  float squared_distance;  // Unregularized, in Å².
  // Descriptor-regularized length used for its direction.
  float radius;
  float inverse_radius;
  // Length the radial table and the envelope read: the clamped length inside
  // the contact clamp window of the pair, the true one everywhere else.
  float seen;
  // Slope of `seen` with respect to `radius`: the smootherstep inside the
  // clamp window, one everywhere else.
  float chain;
  float envelope;
  int source_type;
  // Retained for the native spin branch, which gathers the source moment.
  long source;
};

/// Regularized direction and radius shared by the angular basis and its VJP.
__device__ __forceinline__ EdgeGeometry edge_direction(float3 vector,
                                                       float eps) {
  EdgeGeometry geometry{};
  const float x = vector.x;
  const float y = vector.y;
  const float z = vector.z;
  geometry.squared_distance = x * x + y * y + z * z;
  const float square = geometry.squared_distance + eps * eps;
  geometry.inverse_radius = rsqrtf(square);
  geometry.radius = square * geometry.inverse_radius;
  geometry.ux = x * geometry.inverse_radius;
  geometry.uy = y * geometry.inverse_radius;
  geometry.uz = z * geometry.inverse_radius;
  geometry.seen = geometry.radius;
  geometry.chain = 1.0f;
  return geometry;
}

/// Resolve the geometry of one edge from its vector: the true length and
/// direction, the length that the radial table and the envelope read, and the
/// slope of that length.
template <bool Bridged>
__device__ __forceinline__ EdgeGeometry edge_geometry(const Arguments& args,
                                                      float3 vector,
                                                      long source,
                                                      int source_type,
                                                      int center_type) {
  EdgeGeometry geometry = edge_direction(vector, args.eps);
  geometry.source = source;
  geometry.source_type = source_type;
  if constexpr (Bridged) {
    if (args.contact_edges != nullptr) {
      const float edge_length =
          __ldg(args.contact_edges +
                static_cast<long>(center_type) * args.type_count + source_type);
      if (geometry.radius < edge_length) {
        const float t =
            clamp_parameter(geometry.radius, edge_length, args.contact_inner);
        geometry.seen = clamped_separation(t, edge_length, args.contact_inner);
        geometry.chain = clamp_slope(t);
      }
    }
  }
  geometry.envelope = c3_envelope(geometry.seen, args.rcut);
  return geometry;
}

__device__ __forceinline__ float3 edge_vector(const Arguments& args,
                                              long edge) {
  const float* v = args.edge_vec + 3 * edge;
  return make_float3(v[0], v[1], v[2]);
}

template <bool Bridged>
__device__ __forceinline__ EdgeGeometry load_geometry(const Arguments& args,
                                                      long edge,
                                                      long source,
                                                      int source_type,
                                                      int center_type) {
  return edge_geometry<Bridged>(args, edge_vector(args, edge), source,
                                source_type, center_type);
}

// Closes the radial chain rule at the tail of the backward scan. The table
// cotangent differentiates the length the table reads and the envelope
// cotangent the envelope, which is the cutoff factor of that same length, so
// both become derivatives with respect to the true length through the slope
// `chain` of the clamped length: one outside the clamp window of the pair, and
// the smootherstep `h(t)` inside it.
__device__ __forceinline__ float radial_chain(const EdgeGeometry& geometry,
                                              float rcut,
                                              float table_gradient,
                                              float envelope_gradient) {
  return geometry.chain * fmaf(envelope_gradient,
                               c3_envelope_derivative(geometry.seen, rcut),
                               table_gradient);
}

// Degrees zero through two, which every profile evaluates.
__device__ __forceinline__ void fill_angular_basis(const EdgeGeometry& geometry,
                                                   float (&basis)[9]) {
  basis[0] = 1.0f;
  geometry.harmonics().low(basis + 1);
}

// === Native spin ===

/// Per-type scalars a spin-conditioned node reads, in one 128-bit load.
///
/// ``scale`` is the spin gate divided by the per-type reference magnitude and
/// conditions the moment itself; ``gate`` is the bare zero-or-one flag, which
/// the magnetic-coordination family reads because that family counts
/// neighbours that carry a moment rather than the moments themselves.
struct SpinTypeWeights {
  float scale;
  float gate;
  float vector;
  float quadrupole;
};

__device__ __forceinline__ SpinTypeWeights load_spin_type(const float* table,
                                                          int type) {
  const float4 packed = __ldg(reinterpret_cast<const float4*>(table) + type);
  return {packed.x, packed.y, packed.z, packed.w};
}

/// Conditioned moment of one node, exactly zero for a non-magnetic type.
__device__ __forceinline__ void load_conditioned_spin(const float* spin,
                                                      float scale,
                                                      long node,
                                                      float (&output)[3]) {
#pragma unroll
  for (int component = 0; component < 3; ++component) {
    output[component] = scale * spin[node * 3 + component];
  }
}

/// Gradient of ``B_2(s) . z`` with respect to ``s``, scaled by ``factor``.
///
/// Writing ``Z = STF(z)``, the contraction equals ``sqrt(3/2) s^T Z s``
/// because ``Z`` is symmetric and traceless, so the gradient is
/// ``sqrt(6) Z s``. This is the only route by which a degree-two spin
/// cotangent reaches the magnetic force.
///
/// The six distinct entries of ``Z`` are formed as scalars rather than
/// through a ``Matrix3`` temporary: the caller sits in the innermost edge
/// loop of a kernel pinned at 64 registers, where a nine-element array is
/// enough to spill the widest profiles. ``packed`` may address shared memory.
__device__ __forceinline__ void spin_quadrupole_vjp(const float* packed,
                                                    float factor,
                                                    const float (&spin)[3],
                                                    float (&output)[3]) {
  constexpr float kSqrtSix = 2.4494897427831780982f;
  const float offdiagonal = factor * kSqrtSix * kInvSqrtTwo;
  const float xy = offdiagonal * packed[0];
  const float yz = offdiagonal * packed[1];
  const float xz = offdiagonal * packed[3];
  const float trace = factor * kSqrtSix * kInvSqrtSix * packed[2];
  const float split = offdiagonal * packed[4];
  const float xx = split - trace;
  const float yy = -split - trace;
  const float zz = 2.0f * trace;
  output[0] = fmaf(xx, spin[0], fmaf(xy, spin[1], xz * spin[2]));
  output[1] = fmaf(xy, spin[0], fmaf(yy, spin[1], yz * spin[2]));
  output[2] = fmaf(xz, spin[0], fmaf(yz, spin[1], zz * spin[2]));
}

/// One packed degree-two component of a Cartesian vector.
///
/// This is the same real Cartesian harmonic block the geometry uses, applied
/// to the conditioned magnetic moment. The block is a homogeneous quadratic
/// polynomial, so it is smooth at a vanishing moment and no magnitude ever
/// enters through a square root. Components are evaluated one at a time so a
/// lane that owns a single component holds no other.
__device__ __forceinline__ float spin_quadrupole_component(float x,
                                                           float y,
                                                           float z,
                                                           int component) {
  switch (component) {
    case 0:
      return kSqrtThree * x * y;
    case 1:
      return kSqrtThree * y * z;
    case 2:
      return 0.5f * (3.0f * z * z - (x * x + y * y + z * z));
    case 3:
      return kSqrtThree * x * z;
    default:
      return 0.5f * kSqrtThree * (x * x - y * y);
  }
}

// === Symmetric traceless degree-two algebra ===

struct Matrix3 {
  float value[3][3];
};

__device__ __forceinline__ Matrix3 packed_to_stf(const float (&packed)[5]) {
  Matrix3 matrix;
  matrix.value[0][0] = -packed[2] * kInvSqrtSix + packed[4] * kInvSqrtTwo;
  matrix.value[1][1] = -packed[2] * kInvSqrtSix - packed[4] * kInvSqrtTwo;
  matrix.value[2][2] = 2.0f * packed[2] * kInvSqrtSix;
  matrix.value[0][1] = matrix.value[1][0] = packed[0] * kInvSqrtTwo;
  matrix.value[1][2] = matrix.value[2][1] = packed[1] * kInvSqrtTwo;
  matrix.value[0][2] = matrix.value[2][0] = packed[3] * kInvSqrtTwo;
  return matrix;
}

__device__ __forceinline__ void matrix_vector(const Matrix3& matrix,
                                              const float (&vector)[3],
                                              float (&output)[3]) {
#pragma unroll
  for (int row = 0; row < 3; ++row) {
    output[row] = 0.0f;
#pragma unroll
    for (int column = 0; column < 3; ++column) {
      output[row] =
          fmaf(matrix.value[row][column], vector[column], output[row]);
    }
  }
}

__device__ __forceinline__ Matrix3 matrix_product(const Matrix3& left,
                                                  const Matrix3& right) {
  Matrix3 output{};
#pragma unroll
  for (int row = 0; row < 3; ++row) {
#pragma unroll
    for (int column = 0; column < 3; ++column) {
#pragma unroll
      for (int inner = 0; inner < 3; ++inner) {
        output.value[row][column] =
            fmaf(left.value[row][inner], right.value[inner][column],
                 output.value[row][column]);
      }
    }
  }
  return output;
}

__device__ __forceinline__ float matrix_trace(const Matrix3& matrix) {
  return matrix.value[0][0] + matrix.value[1][1] + matrix.value[2][2];
}

__device__ __forceinline__ void matrix_gradient_to_packed(const Matrix3& matrix,
                                                          float (&packed)[5]) {
  packed[0] = (matrix.value[0][1] + matrix.value[1][0]) * kInvSqrtTwo;
  packed[1] = (matrix.value[1][2] + matrix.value[2][1]) * kInvSqrtTwo;
  packed[2] =
      (-matrix.value[0][0] - matrix.value[1][1] + 2.0f * matrix.value[2][2]) *
      kInvSqrtSix;
  packed[3] = (matrix.value[0][2] + matrix.value[2][0]) * kInvSqrtTwo;
  packed[4] = (matrix.value[0][0] - matrix.value[1][1]) * kInvSqrtTwo;
}

// === Descriptor and readout helpers ===

__device__ __forceinline__ long gram_pair_position(int first,
                                                   int second,
                                                   int width) {
  const int row = min(first, second);
  const int column = max(first, second);
  return static_cast<long>(row) * width -
         static_cast<long>(row) * (row - 1) / 2 + column - row;
}

__device__ __forceinline__ void decode_upper_pair(int pair,
                                                  int width,
                                                  int& row,
                                                  int& column) {
  row = 0;
  while (pair >= width - row) {
    pair -= width - row;
    ++row;
  }
  column = row + pair;
}

__device__ __forceinline__ void store_descriptor(float* descriptor,
                                                 const float* mean,
                                                 const float* inverse_stddev,
                                                 long node,
                                                 int output_width,
                                                 int coordinate,
                                                 float value) {
  const long index = node * output_width + coordinate;
  descriptor[index] =
      (value - __ldg(mean + coordinate)) * __ldg(inverse_stddev + coordinate);
}

__device__ __forceinline__ float load_output_gradient(
    const float* gradient,
    const float* inverse_stddev,
    long node,
    int output_width,
    int coordinate) {
  return __ldg(gradient + node * output_width + coordinate) *
         __ldg(inverse_stddev + coordinate);
}

/// Copy ``Count`` floats from global ``source`` to shared ``target``, dealing
/// them to ``Width`` lanes from ``lane``. A lane issues all of its loads before
/// its first store, so the latencies of the loads overlap instead of adding
/// up along the copy.
template <int Count, int Width>
__device__ __forceinline__ void stage_shared(float* target,
                                             const float* __restrict__ source,
                                             int lane) {
  constexpr int Rounds = (Count + Width - 1) / Width;
  float value[Rounds];
#pragma unroll
  for (int round = 0; round < Rounds; ++round) {
    const int index = lane + round * Width;
    value[round] = index < Count ? __ldg(source + index) : 0.0f;
  }
#pragma unroll
  for (int round = 0; round < Rounds; ++round) {
    const int index = lane + round * Width;
    if (index < Count) {
      target[index] = value[round];
    }
  }
}

/// Cache level a prefetch request fills.
enum class CacheLevel { L1, L2 };

/// Request the 128-byte lines that hold ``count`` floats from ``base`` into
/// `Level`, dealing the lines to the ``width`` lanes from ``lane``. An empty
/// range requests nothing.
template <CacheLevel Level>
__device__ __forceinline__ void prefetch_lines(const float* base,
                                               long count,
                                               int lane,
                                               int width) {
  if (count <= 0) {
    return;
  }
  const auto first =
      reinterpret_cast<std::uintptr_t>(base) & ~std::uintptr_t{127};
  const auto last = reinterpret_cast<std::uintptr_t>(base + count - 1);
  const long lines = static_cast<long>((last - first) / 128) + 1;
  for (long line = lane; line < lines; line += width) {
    const std::uintptr_t address = first + line * 128ull;
    if constexpr (Level == CacheLevel::L1) {
      asm volatile("prefetch.global.L1 [%0];" ::"l"(address));
    } else {
      asm volatile("prefetch.global.L2 [%0];" ::"l"(address));
    }
  }
}

/// Request the bond vectors of the canonical destination row ``[begin, end)``
/// into L2 when the launch streams them (see `Arguments::prefetch_bonds`).
__device__ __forceinline__ void prefetch_row_bonds(const Arguments& args,
                                                   long begin,
                                                   long end,
                                                   int lane) {
  if (args.prefetch_bonds) {
    prefetch_lines<CacheLevel::L2>(args.edge_vec + 3 * begin, 3 * (end - begin),
                                   lane, kWarpSize);
  }
}

template <int Channels, int Lmax>
__device__ __forceinline__ float readout_weight(const float* matrices,
                                                int matrix,
                                                int row,
                                                int column) {
  // Geometric widths only: the readout table has no spin block.
  using P = Profile<Channels, Lmax, 0>;
  return __ldg(matrices + (static_cast<long>(matrix) * P::C1 + row) * P::C1 +
               column);
}

// Probe coordinate of one degree. Degrees three and above carry a single
// channel whose alignment and probe projections are both the identity, so
// their probes are the stored moments.
template <int Channels, int Lmax>
__device__ __forceinline__ float probe_value(const float* probes,
                                             const float* moments,
                                             int degree,
                                             int component,
                                             int rank_index) {
  // Geometric widths only: the probe layout has no spin block.
  using P = Profile<Channels, Lmax, 0>;
  if (degree == 1) {
    return probes[component * P::K1 + rank_index];
  }
  if (degree == 2) {
    return probes[3 * P::K1 + component * P::K2 + rank_index];
  }
  return moments[P::HighOffset + (degree == 3 ? 0 : P::High3) + component];
}

// The Cartesian basis VJP maps angular cotangents to a coordinate gradient.
// Applying it per lane reduces three Cartesian components instead of the full
// set of angular components across the edge group.
//
// Two kinds of angular cotangent arrive here. `d_basis` holds the cotangents
// of the degree-zero through degree-two harmonic components, whose chain rule
// to the direction is applied below in closed form. `direction_gradient` holds
// the direction cotangent of every family that evaluates its own chain rule
// beforehand -- the single-channel high degrees and the bond-projected spin
// channels -- and therefore enters as a plain sum. Both are then carried
// through the same transverse projection, which is what makes one edge produce
// one coordinate gradient rather than one per family.
__device__ __forceinline__ void basis_vjp(const EdgeGeometry& geometry,
                                          float eps,
                                          const float (&d_basis)[9],
                                          const float (&direction_gradient)[3],
                                          float radial_gradient,
                                          float (&output)[3]) {
  const auto direction = geometry.harmonics();
  float du[3];
  direction.low_gradient(d_basis + 1, du);
#pragma unroll
  for (int component = 0; component < 3; ++component) {
    du[component] += direction_gradient[component];
  }
  direction.edge_gradient(du, radial_gradient, geometry.inverse_radius, eps,
                          output);
}

struct NeighborSpin {
  float moment[3];
  float magnitude;
  float gate;
  float scale;
  float alignment;
  const float2* film;
};

template <class P>
__device__ __forceinline__ NeighborSpin
neighbor_spin(const Arguments& args,
              const EdgeGeometry& geometry,
              long pair,
              int channel) {
  NeighborSpin spin{};
  if constexpr (P::Cs > 0) {
    const auto weights = load_spin_type(args.spin_type, geometry.source_type);
    spin.scale = weights.scale;
    spin.gate = weights.gate;
    load_conditioned_spin(args.spin, spin.scale, geometry.source, spin.moment);
    const auto& m = spin.moment;
    spin.magnitude = m[0] * m[0] + m[1] * m[1] + m[2] * m[2];
    if constexpr (P::HasOrbit) {
      spin.alignment =
          m[0] * geometry.ux + m[1] * geometry.uy + m[2] * geometry.uz;
    }
    spin.film =
        reinterpret_cast<const float2*>(args.spin_pair + pair * P::Cs * 2) +
        channel;
  }
  return spin;
}

}  // namespace deepmd_dpa4c
