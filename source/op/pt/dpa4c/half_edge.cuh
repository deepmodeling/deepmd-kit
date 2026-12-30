// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <limits>
#include <type_traits>

#include "graph_compress.cuh"
#include "paired_adjoint.cuh"

namespace deepmd_dpa4c {

// row_scan.cuh uses edge-vector distance windows and type slots. These rows
// resolve packed periodic images and combine both endpoints before scattering.

struct Hermite {
  const float4* coefficients = nullptr;
  // The largest possible index is interval_count - 1. An empty suffix
  // therefore needs no separate device pointer test.
  int first = std::numeric_limits<int>::max();

  // The index is relative to the selected table. Resolve the suffix offset
  // once per bond, before the channel lanes share the key.
  static constexpr unsigned cubic_bit = 1u << 31;
  static constexpr unsigned inactive = ~0u;

  __device__ __forceinline__ unsigned key(TableLocation loc, float h) const {
    const bool short_row = loc.index >= first &&
                           fabsf(loc.coordinate - 0.5f * h) <= (9.0f / 16) * h;
    const unsigned offset = short_row ? cubic_bit - first : 0u;
    return loc.index < 0 ? inactive : static_cast<unsigned>(loc.index) + offset;
  }
};

__device__ __forceinline__ float2 hermite_pair(float4 p, float t) {
  const float a = fmaf(p.w, t, p.z);
  const float b = fmaf(a, t, p.y);
  return make_float2(fmaf(b, t, p.x), fmaf(fmaf(p.w, t, a), t, b));
}

constexpr int kRowWarps = 4;
constexpr int kRowThreads = kRowWarps * kWarpSize;

__device__ __forceinline__ long half_row_index() {
  return long(blockIdx.x) * kRowWarps + threadIdx.x / kWarpSize;
}

// Both passes see the same cache. A null ids pointer disables retention.
struct HalfRows {
  static constexpr int stride = 96;
  int* degree = nullptr;
  std::uint32_t* ids = nullptr;
  Hermite cubic;
};

// The mode splines depend only on distance. The weights, like FiLM, belong
// to an ordered type pair. Keep one set of values per physical bond.
template <bool Derivative>
struct alignas(16) HalfModes {
  float data[Derivative ? 2 : 1][kMaxRadialModes];

  template <class P>
  __device__ __forceinline__ void load(const Arguments& args,
                                       TableLocation loc) {
    const auto row = table_row(args.table, loc, args.table_width);
    for (int r = 0; r < args.radial_modes; ++r) {
      const auto v =
          evaluate_table_with_derivative(row, P::C0 + r, loc.coordinate, false);
      data[0][r] = v.x;
      if constexpr (Derivative) {
        data[1][r] = v.y;
      }
    }
  }

  __device__ __forceinline__ float2 add(const Arguments& args,
                                        long offset,
                                        float2 v) const {
    const int rank = args.radial_modes;
    const auto* mix = args.pair_mixing + offset * rank;
    accumulate_modes_with_derivative(
        mix, data[0], Derivative ? data[1] : nullptr, rank, v.x, v.y);
    return v;
  }
};

// The VJP keeps both endpoint adjoints live beside the radial values,
// derivatives and FiLM coefficients. At 128 threads per CTA, four resident
// CTAs cap each lane at 128 registers on SM70/80. Relax that constraint
// when the scalar and higher-degree columns no longer fit together.
template <class P>
struct HalfLayout {
  static constexpr int Tiles = P::C0 / P::C1;
  static constexpr int High = (P::HighCount + P::C1 - 1) / P::C1;
  // A lane of each edge group can carry one mode alongside its channels.
  static constexpr bool ModeRow = P::C1 >= kMaxRadialModes;
  static constexpr int ForwardBlocks = Tiles > 4 ? 4 : 5;
  static constexpr int BackwardBlocks = Tiles + High > 8   ? 2
                                        : Tiles + High > 5 ? 3
                                                           : 4;
};

template <class P>
__device__ __forceinline__ void channel_film(
    float2 (&values)[HalfLayout<P>::Tiles], const float2* row) {
#pragma unroll
  for (int t = 0; t < HalfLayout<P>::Tiles; ++t) {
    values[t] = __ldg(row + t * P::C1);
  }
}

// Resolve the same radial interval on both passes. Forward uses only
// the value. The adjoint also needs its derivative in the same basis.
template <class P, bool Modes, bool Cartesian = false>
__device__ __forceinline__ void half_splines(
    const Arguments& args,
    Hermite cubic,
    unsigned key,
    int c,
    float x,
    float2 (&out)[HalfLayout<P>::Tiles]) {
  const int interval = static_cast<int>(key & ~Hermite::cubic_bit);
  if (!Modes && (key & Hermite::cubic_bit)) {
    const auto* p = cubic.coefficients + c + long(P::C0) * interval;
#pragma unroll
    for (int t = 0; t < HalfLayout<P>::Tiles; ++t) {
      out[t] = hermite_pair(__ldg(p + t * P::C1), x);
    }
  } else {
    const auto row = table_row(args.table, {interval, x, false},
                               Modes ? args.table_width : P::C0);
#pragma unroll
    for (int t = 0; t < HalfLayout<P>::Tiles; ++t) {
      out[t] = evaluate_table_with_derivative<Cartesian>(row, c + t * P::C1, x,
                                                         false);
    }
  }
}

// Columns are striped over groups of Width lanes. Pairing two columns
// doubles their group, until the warp fills or just one column remains.
template <int Width, int Columns>
__device__ __forceinline__ void half_merge(float* v, int lane) {
  if constexpr (Width < 32 && Columns > 1) {
    static_assert(Columns % 2 == 0);
#pragma unroll
    for (int q = 0; q < Columns / 2; ++q) {
      const float even = v[2 * q], odd = v[2 * q + 1];
      const bool parity = lane & Width;
      v[q] = (parity ? odd : even) +
             __shfl_xor_sync(kWarpMask, parity ? even : odd, Width);
    }
    half_merge<2 * Width, Columns / 2>(v, lane);
  } else if constexpr (Width < 32) {
    v[0] = reduce_channel_groups<Width>(v[0]);
  }
}

// Each warp reduces one directed row and retains the physical image IDs
// needed by the backward pass. Only true local pairs inside this run can
// share a derivative. A folded image may have a local owner on another row.
template <class P, bool mono, bool Modes>
__device__ __forceinline__ void half_forward_row(Arguments args,
                                                 HalfRows rows,
                                                 float4* directions,
                                                 float4* radial,
                                                 HalfModes<false>* modes) {
  constexpr int W = P::C1;
  constexpr int Tiles = HalfLayout<P>::Tiles;
  constexpr int High = HalfLayout<P>::High;
  constexpr bool RowModes = Modes && mono && HalfLayout<P>::ModeRow;
  static_assert(P::C0 % W == 0 && W >= P::C2 && 32 % W == 0);
  const int lane = threadIdx.x % 32;
  const int channel = lane % W;
  const long node = half_row_index();
  if (node >= args.node_count) {
    return;
  }
  const long i = args.node_begin + node;
  const long begin = args.destination_row_ptr[node];
  const long end = args.destination_row_ptr[node + 1];
  const auto* index = static_cast<const std::uint32_t*>(args.edge_index);
  const auto* images = reinterpret_cast<const uint4*>(args.packed_images);
  const uint4 origin = begin < end ? __ldg(images + i) : uint4{};
  const int ti = static_cast<int>(__ldg(args.atype + i));
  const auto* film = reinterpret_cast<const float2*>(args.pair_film) +
                     static_cast<long>(ti) * args.type_count * P::C0 + channel;
  float2 scale[Tiles];
  if constexpr (mono) {
    channel_film<P>(scale, film + ti * P::C0);
  }
  float moments[Tiles + 8] = {}, high[High ? High : 1] = {};
  float mass = 0.0f, angular = 0.0f;
  float mode_sum = 0.f;
  int count = 0;
  const unsigned lower = (1u << lane) - 1u;
  unsigned pending_id = 0;
  uint4 pending_image{};
  // Overlap the next CSR tile with the dependent gather of this image.
  const auto index_at = [&](long k) {
    return k < end ? __ldcs(index + k) : 0u;
  };
  unsigned next_id = index_at(begin + lane + kWarpSize);
  if (begin + lane < end) {
    // Stream the single-use CSR indices. Keep reusable images and spline
    // rows cacheable.
    pending_id = __ldcs(index + begin + lane);
    pending_image = __ldg(images + pending_id);
  }
  for (long first = begin; first < end; first += 32) {
    const unsigned j = pending_id;
    const uint4 image = pending_image;
    const long next = first + lane + kWarpSize;
    if (next < end) {
      pending_id = next_id;
      pending_image = __ldg(images + pending_id);
      next_id = index_at(next + kWarpSize);
    }
    int tj = ti;
    const float3 delta = packed_displacement(origin, image, args.length_scale);
    const bool active =
        first + lane < end && inside_cutoff(delta, args.cutoff_squared);
    if (!mono && active) {
      tj = static_cast<int>(__ldg(args.atype + image.w));
    }
    const long relative = static_cast<long>(j) - args.node_begin;
    const bool retain = active && (relative < 0 || node < relative);
    const unsigned full = __ballot_sync(kWarpMask, active);
    const unsigned half = __ballot_sync(kWarpMask, retain);
    if (active) {
      // Resolve geometry once before the channel lanes share this bond.
      // Keep both the compacted slot and the per-channel sum order unchanged.
      const int slot = __popc(full & lower);
      const auto g = edge_geometry<false, true>(args, delta, 0, tj, ti);
      const auto loc = locate_table<true>(g.seen, args.table_stride,
                                          args.table_max, args.interval_count);
      directions[slot] = make_float4(g.ux, g.uy, g.uz, g.envelope);
      // Share both diagonal harmonics on a uniform type row. Mixed
      // rows keep the neighbor type in the third field as before.
      float basis[9];
      fill_angular_basis(g, basis);
      const auto code = rows.cubic.key(loc, args.table_stride);
      // Keep an invalid radial coordinate non-finite without issuing an
      // out-of-bounds coefficient load. The normal frame check rejects it.
      const bool valid = code != Hermite::inactive;
      if constexpr (Modes) {
        modes[slot].template load<P>(args, valid ? loc : TableLocation{});
      }
      radial[slot] =
          make_float4(valid ? loc.coordinate : __uint_as_float(0x7fc00000u),
                      __uint_as_float(valid ? code : 0u),
                      mono ? basis[6] : __int_as_float(tj), basis[8]);
    }
    if (retain && rows.ids) {
      const int slot = count + __popc(half & lower);
      if (slot < rows.stride) {
        rows.ids[node * rows.stride + slot] = j;
      }
    }
    count += __popc(half);
    __syncwarp();
#pragma unroll 1
    for (int k = lane / W; k < __popc(full); k += kWarpSize / W) {
      const float4 edge = directions[k];
      const float4 key = radial[k];
      const int type = __float_as_int(key.z);
      EdgeGeometry g{};
      g.ux = edge.x;
      g.uy = edge.y;
      g.uz = edge.z;
      g.envelope = edge.w;
      const unsigned code = __float_as_uint(key.y);
      if constexpr (!mono) {
        channel_film<P>(scale, film + type * P::C0);
      }
      float2 splines[Tiles];
      half_splines<P, Modes>(args, rows.cubic, code, channel, key.x, splines);
      float scalar = 0.f;
      // Scalar-only channels share one envelope-weighted sum per mode.
      // Only the leading tile also feeds the angular moments.
      if constexpr (RowModes) {
        if (channel < args.radial_modes) {
          mode_sum = fmaf(modes[k].data[0][channel], g.envelope, mode_sum);
        }
      }
#pragma unroll
      for (int t = 0; t < Tiles; ++t) {
        float phi = fmaf(scale[t].x, splines[t].x, scale[t].y);
        if (Modes && (!RowModes || !t)) {
          const long pair = long(ti) * args.type_count + (mono ? ti : type);
          phi =
              modes[k].add(args, pair * P::C0 + channel + t * W, {phi, 0.f}).x;
        }
        const float v = phi * g.envelope;
        moments[t] += v;
        if (t == 0) {
          scalar = v;
        }
      }
      const float value = scalar * g.envelope;
      float basis[9];
      fill_angular_basis(g, basis);
      if (mono) {
        basis[6] = key.z;
      }
      basis[8] = key.w;
#pragma unroll
      for (int d = 0; d < 8; ++d) {
        moments[d + Tiles] = fmaf(value, basis[d + 1], moments[d + Tiles]);
      }
      if constexpr (P::HighCount) {
        const unsigned mask = subwarp_mask<W>(lane - channel);
        const float leading = __shfl_sync(mask, value, 0, W);
#pragma unroll
        for (int d = 0; d < P::HighCount; ++d) {
          if (d % W == channel) {
            high[d / W] = fmaf(leading, high_basis_value(g, d), high[d / W]);
          }
        }
      }
      const float square = __fmul_rn(g.envelope, g.envelope);
      mass += square;
      angular += square * square;
    }
    __syncwarp();
  }
  if (lane == 0 && rows.degree) {
    // Rescan the entire row from CSR when its compact list filled up.
    rows.degree[node] = count <= rows.stride ? count : -1;
  }
  half_merge<W, Tiles>(moments, lane);
  if constexpr (RowModes) {
    const long pair = long(ti) * args.type_count + ti;
    mode_sum = reduce_channel_groups<W>(mode_sum);
    for (int r = 0; r < args.radial_modes; ++r) {
      const float sum = __shfl_sync(kWarpMask, mode_sum, r);
#pragma unroll
      for (int d = 0; d < P::C0; d += kWarpSize) {
        const long col = pair * P::C0 + d + lane;
        if (d + lane >= W && d + lane < P::C0) {
          auto& value = moments[d / kWarpSize];
          value = fmaf(__ldg(args.pair_mixing + col * args.radial_modes + r),
                       sum, value);
        }
      }
    }
  }
  half_merge<W, 8>(moments + Tiles, lane);
#pragma unroll
  for (int t = 0; t < High; ++t) {
    high[t] = reduce_channel_groups<W>(high[t]);
  }
  // The same normalizer is available in each channel. Keep the original
  // descending edge order and skip the two zero-padded reduction steps.
#pragma unroll
  for (int offset = kWarpSize / 2; offset >= W; offset >>= 1) {
    mass += __shfl_xor_sync(kWarpMask, mass, offset);
    angular += __shfl_xor_sync(kWarpMask, angular, offset);
  }
  const float st = mass + args.degree_floor;
  const float at = angular + args.degree_floor;
  const float sn = rsqrtf(st), an = rsqrtf(at);
  store_divisor<P>(args, node, lane, st, at);
  float* state = args.state_out + node * P::StateStride;
#pragma unroll
  for (int d = 0; d < 8 * W; d += kWarpSize) {
    const int component = (d + lane) / W;
    const float v = moments[Tiles + d / kWarpSize] * an;
    if (P::C1 == P::C2 || component < 3) {
      state[P::VectorOffset + d + lane] = v;
    } else if (channel < P::C2) {
      state[P::TensorOffset + (component - 3) * P::C2 + channel] = v;
    }
  }
#pragma unroll
  for (int d = 0; d < P::C0; d += kWarpSize) {
    if (lane + d < P::C0) {
      state[lane + d] = moments[d / kWarpSize] * sn;
    }
  }
#pragma unroll
  for (int d = 0; d < P::HighCount; d += W) {
    if (lane < W && lane + d < P::HighCount) {
      state[P::HighOffset + lane + d] = high[d / W] * an;
    }
  }
  if (lane < P::StateStride - P::StateWidth) {
    state[P::StateWidth + lane] = 0.f;
  }
  if (lane < 2) {
    state[P::MomentWidth + lane] = lane ? an : sn;
  }
}

template <class P, bool Modes = false>
__global__ void __launch_bounds__(kRowThreads,
                                  (!Modes && paired_layout<P>
                                       ? 8
                                       : HalfLayout<P>::ForwardBlocks))
    half_forward(Arguments args, HalfRows rows) {
  __shared__ float4 directions[kRowThreads], radial[kRowThreads];
  __shared__ HalfModes<false> modes[Modes ? kRowThreads : 1];
  const int first = threadIdx.x / 32 * 32;
  auto* shape = Modes ? modes + first : nullptr;
  if (args.type_mismatch && !__ldg(args.type_mismatch)) {
    half_forward_row<P, true, Modes>(args, rows, directions + first,
                                     radial + first, shape);
  } else {
    half_forward_row<P, false, Modes>(args, rows, directions + first,
                                      radial + first, shape);
  }
}

// The node pullback has consumed both the descriptor and the state.
// Reuse the one that does not carry the moment gradient.
__device__ __forceinline__ float* mode_adjoint(const Arguments& a, long node) {
  return (a.defer_readout ? a.state_out : a.descriptor) + node * a.radial_modes;
}

// Transpose the scalar-only mixing once per node before pairing the rows.
template <class P>
__global__ void project_scalar_modes(Arguments a) {
  const long node = half_row_index();
  if (node >= a.node_count || !a.type_mismatch || __ldg(a.type_mismatch)) {
    return;
  }
  const long type = __ldg(a.atype + a.node_begin + node);
  const long pair = type * a.type_count + type;
  const float* mix = a.pair_mixing + pair * P::C0 * a.radial_modes;
  const float* grad = a.moment_gradient + node * P::StateStride;
  const int lane = threadIdx.x % kWarpSize;
  const int rank = a.radial_modes;
  float sum = 0.f;
  for (int i = P::C1 * rank + lane; i < P::C0 * rank; i += kWarpSize) {
    sum = fmaf(__ldg(mix + i), __ldg(grad + i / rank), sum);
  }
  for (int step = kWarpSize / 2; step >= rank; step /= 2) {
    sum += __shfl_xor_sync(kWarpMask, sum, step);
  }
  if (lane < rank) {
    mode_adjoint(a, node)[lane] = sum;
  }
}

// The leading tile carries the eight angular moments, followed by
// the two normalizer derivatives, then higher degrees on channel zero.
template <class P>
struct HalfAdjoint : HalfLayout<P> {
  static constexpr int Vector = HalfLayout<P>::Tiles;
  static constexpr int Mass = Vector + 8;
  static constexpr int Upper = Mass + 2;
  float values[Upper + HalfLayout<P>::High];
};

// A reversed edge negates odd degrees. The compact layout stores that
// orientation already; the ordinary first-block gradient is untransposed.
template <class P, bool Packed, bool Neighbor>
__device__ __forceinline__ HalfAdjoint<P> paired_adjoint(const float4* buffer,
                                                         long node,
                                                         int c) {
  constexpr int W = P::C1;
  if constexpr (Packed) {
    static_assert(paired_layout<P>);
    const auto* p = buffer + node * 3 * W + c;
    const float4 a = Neighbor ? __ldcs(p) : __ldg(p);
    const float4 b = Neighbor ? __ldcs(p + W) : __ldg(p + W);
    const float4 d = Neighbor ? __ldcs(p + 2 * W) : __ldg(p + 2 * W);
    return {{},
            {a.x, a.y, Neighbor ? a.z : -a.z, Neighbor ? a.w : -a.w,
             Neighbor ? b.x : -b.x, b.y, b.z, b.w, d.x, d.y, d.z, d.w}};
  }
  const auto* row =
      reinterpret_cast<const float*>(buffer) + node * P::StateStride;
  const auto read = [&](int i) {
    return Neighbor ? __ldcs(row + i) : __ldg(row + i);
  };
  HalfAdjoint<P> out{};
#pragma unroll
  for (int t = 0; t < out.Tiles; ++t) {
    out.values[t] = read(c + t * W);
  }
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    if (q < 3 || c < P::C2) {
      const int offset =
          q < 3 ? P::VectorOffset + q * W : P::TensorOffset + (q - 3) * P::C2;
      const float v = read(offset + c);
      out.values[out.Vector + q] = Neighbor && q < 3 ? -v : v;
    }
  }
#pragma unroll
  for (int t = 0; t < out.High; ++t) {
    const int q = t * W + c;
    if (q < P::HighCount) {
      const float h = read(P::HighOffset + q);
      out.values[out.Upper + t] = Neighbor && q < P::High3 ? -h : h;
    }
  }
  if (c == 0) {
    out.values[out.Mass] = read(P::MomentWidth);
    out.values[out.Mass + 1] = read(P::MomentWidth + 1);
  }
  return out;
}

template <bool Cartesian, bool Modes, bool RowModes = false, class P>
__device__ __forceinline__ float3 half_channel_vjp(const EdgeGeometry& g,
                                                   const HalfAdjoint<P>& a,
                                                   const float2* film,
                                                   const float2* spline,
                                                   float envelope_slope,
                                                   const Arguments& args,
                                                   const HalfModes<true>* modes,
                                                   long pair,
                                                   float mode_grad = 0.f) {
  constexpr int W = P::C1;
  const float* basis_grad = a.values + a.Vector;
  const float mass = a.values[a.Mass], norm = a.values[a.Mass + 1];
  const float env = g.envelope;
  const float sq = env * env;
  const auto profile = [&](int t) {
    const auto f = film[t];
    const float2 v =
        make_float2(fmaf(f.x, spline[t].x, f.y), f.x * spline[t].y);
    if (Modes && (!RowModes || !t)) {
      return modes->add(args, pair * P::C0 + threadIdx.x % W + t * W, v);
    }
    return v;
  };
  const float2 first = profile(0);
  const float phi = first.x;
  float h[3] = {};
  float db[9] = {};
  float angular = 0.0f;
  if constexpr (Cartesian) {
    angular = angular_projection(g, basis_grad, phi, h);
  } else {
    float basis[9];
    fill_angular_basis(g, basis);
    const float payload = phi * env * env;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      angular = fmaf(basis_grad[k], basis[k + 1], angular);
      db[k + 1] = basis_grad[k] * payload;
    }
    if constexpr (P::HighCount) {
      const int c = threadIdx.x % W;
      const unsigned mask = subwarp_mask<W>(threadIdx.x % kWarpSize - c);
      const float leading = __shfl_sync(mask, payload, 0, W);
      float dot = 0.0f;
#pragma unroll
      for (int q = 0; q < P::HighCount; ++q) {
        if (q % W == c) {
          const float d = a.values[a.Upper + q / W];
          dot = fmaf(d, high_basis_value(g, q), dot);
          high_basis_gradient(g, q, d * leading, h);
        }
      }
      dot = subwarp_sum<W>(dot, mask);
      if (c == 0) {
        angular += dot;
      }
    }
  }
  const float scaled = env * angular;
  const float d = a.values[0] + scaled;
  float de = (d + scaled) * phi;
  float dr = (Cartesian ? d : env * d) * first.y;
#pragma unroll
  for (int t = 1; t < a.Tiles; ++t) {
    const float2 v = profile(t);
    de = fmaf(a.values[t], v.x, de);
    dr = fmaf(Cartesian ? a.values[t] : env * a.values[t], v.y, dr);
  }
  if constexpr (RowModes) {
    const int r = threadIdx.x % W;
    if (r < args.radial_modes) {
      de = fmaf(mode_grad, modes->data[0][r], de);
      dr = fmaf(env * mode_grad, modes->data[1][r], dr);
    }
  }
  float result[3];
  if constexpr (Cartesian) {
    de = fmaf(env, fmaf(sq, 4.0f * norm, 2.0f * mass), de);
    cartesian_vjp(g, h, fmaf(de, envelope_slope, env * dr), result);
  } else {
    de = fmaf(4.0f * sq * env, norm, fmaf(2.0f * env, mass, de));
    basis_vjp(g, db, h, fmaf(de, envelope_slope, dr), result);
  }
  return make_float3(result[0], result[1], result[2]);
}

struct FrameCheck {
  int* bad_force;
  const double* energy = nullptr;
  const double* seed = nullptr;
};

template <class P, bool Modes, bool Packed, bool Tally, bool mono>
__device__ __forceinline__ void half_backward_row(Arguments args,
                                                  HalfRows rows,
                                                  FrameCheck check,
                                                  float4* bonds,
                                                  float4* factors,
                                                  HalfModes<true>* modes) {
  constexpr int W = P::C1;
  using Adjoint = HalfAdjoint<P>;
  constexpr bool RowModes = Modes && mono && HalfLayout<P>::ModeRow;
  const long node = half_row_index();
  if (node >= args.node_count) {
    return;
  }
  // Adjoints are local to the run. Images and force destinations are global.
  const long first_node = args.node_begin;
  const long i = first_node + node;
  const int lane = threadIdx.x & 31;
  if constexpr (!Tally) {
    if (lane == 0 && check.energy && check.seed[node] != 0.0 &&
        !isfinite(check.energy[node])) {
      atomicExch(check.bad_force, 1);
    }
  }
  const int c = lane % W;
  const unsigned mask = subwarp_mask<W>(lane - c);
  const int count = rows.degree ? rows.degree[node] : -1;
  const bool cached = count >= 0;
  // A retained row uses the cache's global offsets. Select the load here
  // so the warp need not carry a second base pointer across the VJP.
  const auto read_image = [&](long offset) {
    return cached ? __ldcs(rows.ids + offset)
                  : __ldcs(static_cast<const std::uint32_t*>(args.edge_index) +
                           offset);
  };
  const long begin =
      cached ? node * rows.stride : args.destination_row_ptr[node];
  const long end = cached ? begin + count : args.destination_row_ptr[node + 1];
  const auto* images = reinterpret_cast<const uint4*>(args.packed_images);
  const uint4 origin = begin < end ? __ldg(images + i) : uint4{};
  const int ti = static_cast<int>(__ldg(args.atype + i));
  const auto* films = reinterpret_cast<const float2*>(args.pair_film);
  float2 film[Adjoint::Tiles];
  if constexpr (mono) {
    channel_film<P>(film,
                    films + (long(ti) * args.type_count + ti) * P::C0 + c);
  }
  const auto* adjoints = reinterpret_cast<const float4*>(args.moment_gradient);
  const auto self = paired_adjoint<P, Packed, false>(adjoints, node, c);
  const auto mode = [&](long row) {
    return RowModes && c < args.radial_modes
               ? __ldg(mode_adjoint(args, row) + c)
               : 0.f;
  };
  const float self_mode = mode(node);
  int* bad_force = Tally ? nullptr : check.bad_force;
  auto* center_words = args.force + i * kForceWords;
  using Word = unsigned long long;
  Word center = 0;
  // Keep the pre-conversion row check independent of integer wraparound.
  float range_sum = 0.0f, virial[3] = {};
  // Each warp prepares 32 physical bonds. The channels of a bond
  // read the same radius, envelope and spline interval in the original order.
  // Overlap the next contiguous index load with the current radial VJP.
  unsigned pending = begin + lane < end ? read_image(begin + lane) : 0;
  for (long head = begin; head < end; head += 32) {
    const unsigned id = pending;
    const long next = head + lane + kWarpSize;
    if (next < end) {
      pending = read_image(next);
    }
    // Packed physical IDs are nonnegative int32 indices. Share the local
    // adjoint row once per image, reserving ~0u for an unpaired endpoint.
    const long local = static_cast<long>(id) - first_node;
    const unsigned row = local >= 0 && local < args.node_count
                             ? static_cast<unsigned>(local)
                             : ~0u;
    unsigned interval = Hermite::inactive;
    if (head + lane < end && (cached || id < first_node || i < id)) {
      const uint4 image = __ldg(images + id);
      const float3 d = packed_displacement(origin, image, args.length_scale);
      if (cached || inside_cutoff(d, args.cutoff_squared)) {
        const auto g = edge_geometry<false, true>(args, d, image.w, 0, ti);
        const auto loc = locate_table<true>(
            g.seen, args.table_stride, args.table_max, args.interval_count);
        // The paired path excludes contact bridges, so the radial chain
        // is one and all channels use the same envelope slope.
        const float slope = c3_envelope_derivative<true>(g.seen, args.rcut);
        if (loc.index >= 0) {
          if constexpr (Modes) {
            modes[lane].load<P>(args, loc);
          }
          interval = !Modes ? rows.cubic.key(loc, args.table_stride)
                            : static_cast<unsigned>(loc.index);
        }
        // Only the virial needs the raw displacement. For a force pass
        // share the direction itself, exactly as in the forward scan.
        const float3 v = Tally ? d : make_float3(g.ux, g.uy, g.uz);
        bonds[lane] = make_float4(v.x, v.y, v.z, __uint_as_float(image.w));
        factors[lane] =
            make_float4(g.inverse_radius, g.envelope, slope, loc.coordinate);
      }
    }
    __syncwarp();
#pragma unroll 1
    for (int base = 0; base < kWarpSize && head + base < end;
         base += kWarpSize / W) {
      // Shuffles include all lanes, even in a partial or overflowing row.
      const int slot = base + lane / W;
      const unsigned neighbor = __shfl_sync(kWarpMask, row, slot);
      const unsigned code = __shfl_sync(kWarpMask, interval, slot);
      if (code == Hermite::inactive) {
        continue;
      }
      // The physical image decides reciprocity. Its owner is used for
      // the type lookup and the fixed-point force destination only.
      const bool paired = neighbor != ~0u;
      Adjoint b{};
      float mode_gradient = self_mode;
      if (paired) {
        b = paired_adjoint<P, Packed, true>(adjoints, neighbor, c);
        mode_gradient += mode(neighbor);
      }
      const float4 bond = bonds[slot];
      const float4 radial = factors[slot];
      const long owner = __float_as_uint(bond.w);
      const int tj = mono ? ti : static_cast<int>(__ldg(args.atype + owner));
      const float3 delta = make_float3(bond.x, bond.y, bond.z);
      EdgeGeometry g{};
      g.inverse_radius = radial.x;
      g.envelope = radial.y;
      g.ux = Tally ? delta.x * radial.x : delta.x;
      g.uy = Tally ? delta.y * radial.x : delta.y;
      g.uz = Tally ? delta.z * radial.x : delta.z;
      const float slope = radial.z;
      float2 spline[Adjoint::Tiles];
      half_splines<P, Modes, Packed>(args, rows.cubic, code, c, radial.w,
                                     spline);
      Adjoint a = self;
      const auto* shape = Modes ? modes + slot : nullptr;
      float3 other = {};
      if constexpr (mono) {
#pragma unroll
        for (int k = 0; k < Adjoint::Upper + Adjoint::High; ++k) {
          a.values[k] += b.values[k];
        }
      } else if (paired) {
        const long reverse = long(tj) * args.type_count + ti;
        channel_film<P>(film, films + reverse * P::C0 + c);
        other = half_channel_vjp<Packed, Modes>(g, b, film, spline, slope, args,
                                                shape, reverse);
      }
      const long pair = long(ti) * args.type_count + tj;
      if constexpr (!mono) {
        channel_film<P>(film, films + pair * P::C0 + c);
      }
      const float3 own = half_channel_vjp<Packed, Modes, RowModes>(
          g, a, film, spline, slope, args, shape, pair, mode_gradient);
      // Reduce and scatter together. The low pair needs x and y, the high
      // pair needs z and y. Preserve the xor-2 then xor-1 addition order.
      float x = mono ? own.x : own.x + other.x;
      float y = mono ? own.y : own.y + other.y;
      float z = mono ? own.z : own.z + other.z;
#pragma unroll
      for (int offset = W / 2; offset >= 4; offset >>= 1) {
        x += __shfl_xor_sync(mask, x, offset, W);
        y += __shfl_xor_sync(mask, y, offset, W);
        z += __shfl_xor_sync(mask, z, offset, W);
      }
      const float xz =
          (c < 2 ? x : z) + __shfl_xor_sync(mask, c < 2 ? z : x, 2, 4);
      const float yy = y + __shfl_xor_sync(mask, y, 2, 4);
      const float value =
          (c & 1 ? yy : xz) + __shfl_xor_sync(mask, c & 1 ? xz : yy, 1, 4);
      if (c < 3) {
        auto* words = args.force + owner * kForceWords;
        if (!(fabsf(value) < kForceFixedLimit)) {
          mark_force_error(words, bad_force);
          if constexpr (Tally) {
            mark_force_error(center_words, nullptr);
          }
          continue;
        }
        // Round once. Both endpoints use this exact word with opposite signs.
        const Word opposite = fixed_point(-value);
        atomicAdd(words + c, opposite);
        center -= opposite;
        range_sum += value;
        if constexpr (Tally) {
          virial[0] = fmaf(-value, delta.x, virial[0]);
          virial[1] = fmaf(-value, delta.y, virial[1]);
          virial[2] = fmaf(-value, delta.z, virial[2]);
        }
      }
    }
    __syncwarp();
  }
  // XOR pairs always represent disjoint groups. A down shuffle would
  // double the discarded tail lanes and could flag a false overflow.
#pragma unroll
  for (int shift = W; shift < kWarpSize; shift <<= 1) {
    const auto other = __shfl_xor_sync(kWarpMask, center, shift);
    center += other;
    range_sum += __shfl_xor_sync(kWarpMask, range_sum, shift);
  }
  if (lane < 3) {
    constexpr auto limit =
        static_cast<unsigned long long>(kForceFixedLimit * kForceFixedScale);
    const bool outside = center >= limit && center <= 0ull - limit;
    if (outside || !(fabsf(range_sum) < kForceFixedLimit)) {
      mark_force_error(center_words, bad_force);
    }
    atomicAdd(center_words + lane, center);
  }
  if constexpr (Tally) {
#pragma unroll
    for (int q = 0; q < 3; ++q) {
      virial[q] = reduce_channel_groups<W>(virial[q]);
    }
    if (lane < 3) {
#pragma unroll
      for (int q = 0; q < 3; ++q) {
        args.node_virial[node * 9 + lane * 3 + q] = virial[q];
      }
    }
  }
}

template <class P, bool Modes, bool Packed, bool Tally>
__global__ void __launch_bounds__(kRowThreads,
                                  (Packed ? (Tally ? 6 : 7)
                                          : HalfLayout<P>::BackwardBlocks))
    half_backward(Arguments args, HalfRows rows, FrameCheck check) {
  __shared__ float4 bonds[kRowThreads], factors[kRowThreads];
  __shared__ HalfModes<true> modes[Modes ? kRowThreads : 1];
  const int first = threadIdx.x / 32 * 32;
  auto* shape = Modes ? modes + first : nullptr;
  if (args.type_mismatch && !__ldg(args.type_mismatch)) {
    half_backward_row<P, Modes, Packed, Tally, true>(
        args, rows, check, bonds + first, factors + first, shape);
  } else {
    half_backward_row<P, Modes, Packed, Tally, false>(
        args, rows, check, bonds + first, factors + first, shape);
  }
}

}  // namespace deepmd_dpa4c
