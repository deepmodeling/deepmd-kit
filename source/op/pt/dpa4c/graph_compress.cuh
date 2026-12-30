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
#include <type_traits>

#include "graph/contact_clamp.cuh"
#include "graph_compress_launch.h"

namespace deepmd_dpa4c {

using deepmd::clamp_parameter;
using deepmd::clamp_slope;
using deepmd::clamped_separation;

constexpr unsigned kWarpMask = 0xffffffffu;
constexpr int kMaxRadialModes = 8;
constexpr float kSqrtTwo = 1.4142135623730950488f;
constexpr float kSqrtThree = 1.7320508075688772935f;
constexpr float kInvSqrtTwo = 0.7071067811865475244f;
constexpr float kInvSqrtFive = 0.44721359549995793928f;
constexpr float kInvSqrtSix = 0.4082482904638630164f;

// Unit-Frobenius normalization of the Cartesian 222 Gaunt tensor. The triple
// product needs only one operator ordering: the three factors are symmetric,
// so `tr(ABC) = tr((ABC)^T) = tr(CBA) = tr(ACB)` and the two orderings of the
// contraction are identical.
constexpr float kBis222Scale = -0.58554004376911988f;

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

__device__ __forceinline__ void mark_force_error(unsigned long long* words,
                                                 int* bad_force) {
  if (bad_force) {
    atomicExch(bad_force, 1);
  } else {
    atomicOr(words + kForceRangeWord, 1ull);
  }
}

/// Fixed-point image of one force contribution.
__device__ __forceinline__ unsigned long long fixed_point(float value) {
  return static_cast<unsigned long long>(
      __float2ll_rn(value * kForceFixedScale));
}

/// Set the range word of the node whose fixed-point totals start at ``words``
/// when ``value`` reaches kForceFixedLimit in magnitude; see kForceFixedLimit
/// for the scope of the check.
__device__ __forceinline__ void check_force_range(float value,
                                                  unsigned long long* words) {
  if (!(fabsf(value) < kForceFixedLimit)) {
    mark_force_error(words, nullptr);
  }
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
  const float coordinate =
      Canonical ? radius : fminf(fmaxf(radius, 0.0f), table_max);
  int index = static_cast<int>(__fdividef(coordinate, stride));
  index = min(index, interval_count - 1);
  return {index, coordinate - static_cast<float>(index) * stride,
          !Canonical && radius >= table_max};
}

/// Address of the two coefficient blocks of one channel.
///
/// The interval row contains a quartet and a pair for each channel. Its
/// stride is six floats times the channel count. Odd widths leave every
/// other row aligned to eight bytes, so both halves of the quartet must
/// then be loaded as pairs.
struct TableRow {
  const float2* quartet;
  const float2* pair;
  bool odd_width;
};

// A split rank of two appends one channel to each even-width base
// table. A negative rank is resolved at runtime. All other kernels have
// even widths and use a single vector load for each quartet.
template <int SplitModes = 0>
__device__ __forceinline__ TableRow table_row(const float* table,
                                              const TableLocation& location,
                                              int width) {
  const float* row = table + static_cast<long>(location.index) * width * 6;
  return {reinterpret_cast<const float2*>(row),
          reinterpret_cast<const float2*>(row + 4 * width),
          SplitModes == 2 || (SplitModes < 0 && width % 2 != 0)};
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
  if (row.odd_width) {
    const float2* low = row.quartet + 2 * channel;
    const float2 a = __ldg(low);
    const float2 b = __ldg(low + 1);
    return {make_float4(a.x, a.y, b.x, b.y), __ldg(row.pair + channel)};
  }
  return {__ldg(reinterpret_cast<const float4*>(row.quartet) + channel),
          __ldg(row.pair + channel)};
}

__device__ __forceinline__ float spline_value(const TableCoefficients& k,
                                              float x) {
  const float4 low = k.low;
  const float2 high = k.high;
  return low.x +
         (low.y + (low.z + (low.w + (high.x + high.y * x) * x) * x) * x) * x;
}

/// Share the partial Horner values for narrow split-precision scans. The
/// two independent chains retain the original rounding and overlap better
/// at the widest channel profile.
template <bool Shared = false>
__device__ __forceinline__ float2 spline_value_with_derivative(
    const TableCoefficients& k, float x, bool clamped) {
  const float4 low = k.low;
  const float2 high = k.high;
  if constexpr (Shared) {
    const float a = fmaf(high.y, x, high.x);
    const float b = fmaf(a, x, low.w);
    const float c = fmaf(b, x, low.z);
    const float d = fmaf(c, x, low.y);
    const float slope = fmaf(fmaf(fmaf(fmaf(high.y, x, a), x, b), x, c), x, d);
    return make_float2(fmaf(d, x, low.x), clamped ? 0.0f : slope);
  }
  const float value =
      low.x +
      (low.y + (low.z + (low.w + (high.x + high.y * x) * x) * x) * x) * x;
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

template <bool Shared = false>
__device__ __forceinline__ float2 evaluate_table_with_derivative(
    const TableRow& row, int channel, float x, bool clamped) {
  return spline_value_with_derivative<Shared>(table_coefficients(row, channel),
                                              x, clamped);
}

/// Accumulate the pair-conditioned radial mode residual of one channel.
///
/// Mixing weights, profiles and slopes are contiguous along the mode
/// axis. Load each weight vector once for both values and derivatives.
template <class V>
__device__ __forceinline__ void mix_modes(V w, V x, float& y) {
  y = fmaf(w.x, x.x, y);
  y = fmaf(w.y, x.y, y);
  if constexpr (std::is_same_v<V, float4>) {
    y = fmaf(w.z, x.z, y);
    y = fmaf(w.w, x.w, y);
  }
}

__device__ __forceinline__ void accumulate_modes_with_derivative(
    const float* mixing,
    const float* profile,
    const float* slope,
    int rank,
    float& value,
    float& derivative) {
  const auto add = [&](int offset, auto weight) {
    using V = decltype(weight);
    mix_modes(weight, *reinterpret_cast<const V*>(profile + offset), value);
    if (slope) {
      mix_modes(weight, *reinterpret_cast<const V*>(slope + offset),
                derivative);
    }
  };
  int mode = 0;
  for (; mode + 4 <= rank; mode += 4) {
    add(mode, __ldg(reinterpret_cast<const float4*>(mixing + mode)));
  }
  if (mode < rank) {
    add(mode, __ldg(reinterpret_cast<const float2*>(mixing + mode)));
  }
}

__device__ __forceinline__ void accumulate_modes(const float* mixing,
                                                 const float* profile,
                                                 int rank,
                                                 float& value) {
  float unused;
  accumulate_modes_with_derivative(mixing, profile, nullptr, rank, value,
                                   unused);
}

template <bool Reciprocal = false>
__device__ __forceinline__ float cutoff_ratio(float numerator, float rcut) {
  // Packed rows use the same fast division as their radial table lookup.
  return Reciprocal ? __fdividef(numerator, rcut) : __fdiv_rn(numerator, rcut);
}

template <bool Reciprocal = false>
__device__ __forceinline__ float c3_envelope(float radius, float rcut) {
  const float rem = cutoff_ratio<Reciprocal>(rcut - radius, rcut);
  const float u = fminf(fmaxf(rem, 0.0f), 1.0f);
  const float x = 1.0f - u;
  const float series =
      1.0f + x * (4.0f + x * (10.0f + x * (20.0f + 35.0f * x)));
  const float u2 = u * u;
  return u2 * u2 * series;
}

template <bool Reciprocal = false>
__device__ __forceinline__ float c3_envelope_derivative(float radius,
                                                        float rcut) {
  if (radius <= 0.0f || radius >= rcut) {
    return 0.0f;
  }
  // Differentiating the cutoff polynomial cancels every power below
  // x^4. The factored form retains the small slope at either endpoint.
  const float u = cutoff_ratio<Reciprocal>(rcut - radius, rcut);
  const float x2 = (1.0f - u) * (1.0f - u);
  return cutoff_ratio<Reciprocal>(-280.0f * x2 * x2 * u * u * u, rcut);
}

// === Edge geometry and angular basis ===

struct EdgeGeometry {
  float ux;
  float uy;
  float uz;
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

// Subtract physical images before resolving the model row. Unsigned
// subtraction wraps a translated coordinate back to a signed displacement.
__device__ __forceinline__ float3 packed_displacement(const uint4 i,
                                                      const uint4 j,
                                                      float length_scale) {
  return make_float3(static_cast<int>(j.x - i.x) * length_scale,
                     static_cast<int>(j.y - i.y) * length_scale,
                     static_cast<int>(j.z - i.z) * length_scale);
}

__device__ __forceinline__ bool inside_cutoff(float3 d, float cutoff2) {
  return fmaf(d.x, d.x, fmaf(d.y, d.y, d.z * d.z)) < cutoff2;
}

__device__ __forceinline__ float3 image_displacement(const Arguments& args,
                                                     long center,
                                                     long& source) {
  const auto* images = reinterpret_cast<const uint4*>(args.packed_images);
  const uint4 image = __ldg(images + source);
  source = image.w;
  return packed_displacement(__ldg(images + center), image, args.length_scale);
}

/// All scans normalize the bond before applying any radial contact clamp.
__device__ __forceinline__ EdgeGeometry edge_direction(const Arguments& args,
                                                       float3 delta) {
  EdgeGeometry geometry{};
  const float x = delta.x, y = delta.y, z = delta.z;
  // Use the same rounding in both scans, including bonds at a spline knot.
  geometry.squared_distance = fmaf(z, z, fmaf(x, x, __fmul_rn(y, y)));
  const float square = fmaf(args.eps, args.eps, geometry.squared_distance);
  geometry.inverse_radius = rsqrtf(square);
  geometry.radius = square * geometry.inverse_radius;
  geometry.ux = x * geometry.inverse_radius;
  geometry.uy = y * geometry.inverse_radius;
  geometry.uz = z * geometry.inverse_radius;
  geometry.seen = geometry.radius;
  geometry.chain = 1.0f;
  return geometry;
}

/// The radial table and cutoff envelope read the same clamped length.
template <bool Bridged, bool Reciprocal = false>
__device__ __forceinline__ EdgeGeometry edge_geometry(const Arguments& args,
                                                      float3 delta,
                                                      long source,
                                                      int source_type,
                                                      int center_type) {
  auto geometry = edge_direction(args, delta);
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
  geometry.envelope = c3_envelope<Reciprocal>(geometry.seen, args.rcut);
  return geometry;
}

__device__ __forceinline__ float3 edge_vector(const Arguments& args,
                                              long edge) {
  const float* v = args.edge_vec + 3 * edge;
  return make_float3(v[0], v[1], v[2]);
}

// Resolve owner and geometry together. Reject skin entries before any
// radial lookup or force scatter.
template <bool CanBindImages>
__device__ __forceinline__ bool read_bond(const Arguments& args,
                                          long center,
                                          long edge,
                                          long& source,
                                          float3& delta) {
  if constexpr (CanBindImages) {
    if (args.packed_images) {
      delta = image_displacement(args, center, source);
      return inside_cutoff(delta, args.cutoff_squared);
    }
  }
  delta = edge_vector(args, edge);
  return true;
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

// The Cartesian harmonics are evaluated on the unit direction, so the squared
// norm that makes each degree traceless is exactly one. Two polynomials that
// agree on the unit sphere differ by a multiple of `|u|^2 - 1`, whose gradient
// at a unit vector is purely radial and is therefore annihilated by the
// tangential projection that closes the coordinate VJP. Substituting the
// constant is thus exact on the unit sphere for both the value and the
// projected gradient. The regularized direction departs from unit norm by a
// relative `eps^2 / rho^2`, far below single precision at any physical
// separation.

// Degrees zero through two, which every profile evaluates.
__device__ __forceinline__ void fill_angular_basis(const EdgeGeometry& geometry,
                                                   float (&basis)[9]) {
  basis[0] = 1.0f;
  basis[1] = geometry.ux;
  basis[2] = geometry.uy;
  basis[3] = geometry.uz;
  basis[4] = kSqrtThree * geometry.ux * geometry.uy;
  basis[5] = kSqrtThree * geometry.uy * geometry.uz;
  basis[6] = 0.5f * (3.0f * geometry.uz * geometry.uz - 1.0f);
  basis[7] = kSqrtThree * geometry.ux * geometry.uz;
  basis[8] = 0.5f * kSqrtThree *
             (geometry.ux * geometry.ux - geometry.uy * geometry.uy);
}

// Real Cartesian harmonics of degrees three and four, addressed by the flat
// index `m` for degree three and `7 + m` for degree four. These degrees carry
// one channel, so their components are distributed across the lanes of an edge
// group. The caller therefore iterates the component at compile time and
// selects with a lane predicate, which folds the selector below into the one
// case that lane needs.
__device__ __forceinline__ float high_basis_value(const EdgeGeometry& geometry,
                                                  int index) {
  const float x = geometry.ux;
  const float y = geometry.uy;
  const float z = geometry.uz;
  const float z2 = z * z;
  const float difference = x * x - y * y;
  switch (index) {
    case 0:
      return 0.79056941504209483f * y * (3.0f * x * x - y * y);
    case 1:
      return 3.87298334620741689f * x * y * z;
    case 2:
      return 0.61237243569579452f * y * (5.0f * z2 - 1.0f);
    case 3:
      return 0.5f * z * (5.0f * z2 - 3.0f);
    case 4:
      return 0.61237243569579452f * x * (5.0f * z2 - 1.0f);
    case 5:
      return 1.93649167310370844f * z * difference;
    case 6:
      return 0.79056941504209483f * x * (x * x - 3.0f * y * y);
    case 7:
      return 2.95803989154980802f * x * y * difference;
    case 8:
      return 2.09165006633518887f * y * z * (3.0f * x * x - y * y);
    case 9:
      return 1.11803398874989485f * x * y * (7.0f * z2 - 1.0f);
    case 10:
      return 0.79056941504209483f * y * z * (7.0f * z2 - 3.0f);
    case 11:
      return 0.125f * (35.0f * z2 * z2 - 30.0f * z2 + 3.0f);
    case 12:
      return 0.79056941504209483f * x * z * (7.0f * z2 - 3.0f);
    case 13:
      return 0.55901699437494742f * difference * (7.0f * z2 - 1.0f);
    case 14:
      return 2.09165006633518887f * x * z * (x * x - 3.0f * y * y);
    default:
      return 0.73950997288745200f *
             (x * x * x * x - 6.0f * x * x * y * y + y * y * y * y);
  }
}

// Accumulate `weight * grad B_index` into the Cartesian derivative triple.
__device__ __forceinline__ void high_basis_gradient(
    const EdgeGeometry& geometry, int index, float weight, float (&du)[3]) {
  const float x = geometry.ux;
  const float y = geometry.uy;
  const float z = geometry.uz;
  const float z2 = z * z;
  const float difference = x * x - y * y;
  float dx = 0.0f;
  float dy = 0.0f;
  float dz = 0.0f;
  switch (index) {
    case 0: {
      constexpr float k = 0.79056941504209483f;
      dx = 6.0f * k * x * y;
      dy = 3.0f * k * difference;
      break;
    }
    case 1: {
      constexpr float k = 3.87298334620741689f;
      dx = k * y * z;
      dy = k * x * z;
      dz = k * x * y;
      break;
    }
    case 2: {
      constexpr float k = 0.61237243569579452f;
      dy = k * (5.0f * z2 - 1.0f);
      dz = 10.0f * k * y * z;
      break;
    }
    case 3: {
      dz = 0.5f * (15.0f * z2 - 3.0f);
      break;
    }
    case 4: {
      constexpr float k = 0.61237243569579452f;
      dx = k * (5.0f * z2 - 1.0f);
      dz = 10.0f * k * x * z;
      break;
    }
    case 5: {
      constexpr float k = 1.93649167310370844f;
      dx = 2.0f * k * x * z;
      dy = -2.0f * k * y * z;
      dz = k * difference;
      break;
    }
    case 6: {
      constexpr float k = 0.79056941504209483f;
      dx = 3.0f * k * difference;
      dy = -6.0f * k * x * y;
      break;
    }
    case 7: {
      constexpr float k = 2.95803989154980802f;
      dx = k * y * (3.0f * x * x - y * y);
      dy = k * x * (x * x - 3.0f * y * y);
      break;
    }
    case 8: {
      constexpr float k = 2.09165006633518887f;
      dx = 6.0f * k * x * y * z;
      dy = 3.0f * k * z * difference;
      dz = k * y * (3.0f * x * x - y * y);
      break;
    }
    case 9: {
      constexpr float k = 1.11803398874989485f;
      dx = k * y * (7.0f * z2 - 1.0f);
      dy = k * x * (7.0f * z2 - 1.0f);
      dz = 14.0f * k * x * y * z;
      break;
    }
    case 10: {
      constexpr float k = 0.79056941504209483f;
      dy = k * z * (7.0f * z2 - 3.0f);
      dz = k * y * (21.0f * z2 - 3.0f);
      break;
    }
    case 11: {
      dz = 17.5f * z2 * z - 7.5f * z;
      break;
    }
    case 12: {
      constexpr float k = 0.79056941504209483f;
      dx = k * z * (7.0f * z2 - 3.0f);
      dz = k * x * (21.0f * z2 - 3.0f);
      break;
    }
    case 13: {
      constexpr float k = 0.55901699437494742f;
      dx = 2.0f * k * x * (7.0f * z2 - 1.0f);
      dy = -2.0f * k * y * (7.0f * z2 - 1.0f);
      dz = 14.0f * k * difference * z;
      break;
    }
    case 14: {
      constexpr float k = 2.09165006633518887f;
      dx = 3.0f * k * z * difference;
      dy = -6.0f * k * x * y * z;
      dz = k * x * (x * x - 3.0f * y * y);
      break;
    }
    default: {
      constexpr float k = 0.73950997288745200f;
      dx = 4.0f * k * x * (x * x - 3.0f * y * y);
      dy = -4.0f * k * y * (3.0f * x * x - y * y);
      break;
    }
  }
  du[0] = fmaf(weight, dx, du[0]);
  du[1] = fmaf(weight, dy, du[1]);
  du[2] = fmaf(weight, dz, du[2]);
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

template <class P>
__device__ __forceinline__ int readout_width(const Arguments& a) {
  return a.readout_gain ? P::OutputType : P::OutputStride;
}

template <class P>
__device__ __forceinline__ void store_divisor(
    const Arguments& args, long node, int lane, float scalar, float angular) {
  if (lane < 2) {
    const int first = args.defer_readout ? P::OutputDivisor : 0;
    store_descriptor(
        args.descriptor, args.output_mean + first, args.output_inv_std + first,
        node, args.defer_readout ? 2 : readout_width<P>(args),
        P::OutputDivisor + lane - first, sqrtf(lane == 0 ? scalar : angular));
  }
}

template <class P>
__device__ __forceinline__ void store_invariant(const Arguments& a,
                                                long node,
                                                int coordinate,
                                                float value) {
  if (a.readout_gain) {
    a.descriptor[node * P::OutputType + coordinate] =
        value * __ldg(a.readout_gain + coordinate);
  } else {
    store_descriptor(a.descriptor, a.output_mean, a.output_inv_std, node,
                     P::OutputStride, coordinate, value);
  }
}

template <class P>
__device__ __forceinline__ float load_output_gradient(const Arguments& a,
                                                      long node,
                                                      int coordinate) {
  float value = a.descriptor_gradient[node * readout_width<P>(a) + coordinate];
  if (a.readout_gain) {
    value *= __ldg(a.readout_gain + coordinate);
    // The edge scan, shared by all blocks, already calibrated both divisors.
    if (coordinate < P::OutputDivisor) {
      return value;
    }
  }
  return value * __ldg(a.output_inv_std + coordinate);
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
    dp_gpu::prefetch_global<Level == CacheLevel::L1>(address);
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
__device__ __forceinline__ float readout_weight(const Arguments& a,
                                                int matrix,
                                                int row,
                                                int column) {
  // Geometric widths only: the readout table has no spin block.
  using P = Profile<Channels, Lmax, 0>;
  if (matrix >= 4 && a.readout_gain) {
    const int i = (matrix & 1) ? column : row;
    const int j = (matrix & 1) ? row : column;
    if (matrix >= 6) {
      return __ldg(a.tensor_probe + i * P::K2 + j);
    }
    return a.vector_probe ? __ldg(a.vector_probe + i * P::K1 + j)
                          : float(i == j);
  }
  return __ldg(a.readout_matrices + (matrix * P::C1 + row) * P::C1 + column);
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

// The Cartesian scan needs both the value and the direction derivative.
// Form h = v + Qu once and use a = ((h + v).u - t[2])/2. The constant is
// required for regularized bonds even when u.u differs from one. Accumulate
// phi*h here and apply the common squared envelope at the projection.
__device__ __forceinline__ float angular_projection(const EdgeGeometry& g,
                                                    const float* v,
                                                    float phi,
                                                    float (&gradient)[3]) {
  const float* tensor = v + 3;
  const float t[5] = {kSqrtThree * tensor[0], kSqrtThree * tensor[1], tensor[2],
                      kSqrtThree * tensor[3], kSqrtThree * tensor[4]};
  const float hx = fmaf(t[4], g.ux, fmaf(t[0], g.uy, fmaf(t[3], g.uz, v[0])));
  const float hy = fmaf(-t[4], g.uy, fmaf(t[0], g.ux, fmaf(t[1], g.uz, v[1])));
  const float hz =
      fmaf(3 * t[2], g.uz, fmaf(t[1], g.uy, fmaf(t[3], g.ux, v[2])));
  gradient[0] = fmaf(phi, hx, gradient[0]);
  gradient[1] = fmaf(phi, hy, gradient[1]);
  gradient[2] = fmaf(phi, hz, gradient[2]);
  return 0.5f * fmaf(hx + v[0], g.ux,
                     fmaf(hy + v[1], g.uy, fmaf(hz + v[2], g.uz, -t[2])));
}

// Apply the transverse projector and the radial component together. All
// angular channels in this scan carry the same factor chi^2 / radius.
__device__ __forceinline__ void cartesian_vjp(const EdgeGeometry& g,
                                              const float (&h)[3],
                                              float radial,
                                              float (&out)[3]) {
  const float alpha = g.envelope * g.envelope * g.inverse_radius;
  const float dot = fmaf(g.ux, h[0], fmaf(g.uy, h[1], g.uz * h[2]));
  const float beta = fmaf(-alpha, dot, radial);
  out[0] = fmaf(beta, g.ux, alpha * h[0]);
  out[1] = fmaf(beta, g.uy, alpha * h[1]);
  out[2] = fmaf(beta, g.uz, alpha * h[2]);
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
                                          const float (&d_basis)[9],
                                          const float (&direction_gradient)[3],
                                          float radial_gradient,
                                          float (&output)[3]) {
  const float dux =
      direction_gradient[0] + d_basis[1] +
      kSqrtThree * (d_basis[4] * geometry.uy + d_basis[7] * geometry.uz +
                    d_basis[8] * geometry.ux);
  const float duy =
      direction_gradient[1] + d_basis[2] +
      kSqrtThree * (d_basis[4] * geometry.ux + d_basis[5] * geometry.uz -
                    d_basis[8] * geometry.uy);
  const float duz =
      direction_gradient[2] + d_basis[3] +
      kSqrtThree * (d_basis[5] * geometry.uy + d_basis[7] * geometry.ux) +
      3.0f * d_basis[6] * geometry.uz;
  const float dot = geometry.ux * dux + geometry.uy * duy + geometry.uz * duz;
  output[0] = (dux - geometry.ux * dot) * geometry.inverse_radius +
              radial_gradient * geometry.ux;
  output[1] = (duy - geometry.uy * dot) * geometry.inverse_radius +
              radial_gradient * geometry.uy;
  output[2] = (duz - geometry.uz * dot) * geometry.inverse_radius +
              radial_gradient * geometry.uz;
}

}  // namespace deepmd_dpa4c
