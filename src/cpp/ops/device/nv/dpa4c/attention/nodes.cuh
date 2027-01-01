// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "device/nv/dpa4c/descriptor/moments.cuh"
#include "device/nv/math/linear/simt_gemm.cuh"
#include "launch.h"

namespace deepmd_dpa4c {

// === Small dense helpers ===

__device__ __forceinline__ float soft_saturate(float value, float knee) {
  const float ratio = value / knee;
  const float inverse = rsqrtf(1.0f + ratio * ratio);
  // When the square overflows for a finite input, the saturated value
  // rounds to the signed knee and its cubic slope rounds to zero.
  return inverse == 0.f && isfinite(value) ? copysignf(knee, value)
                                           : value * inverse;
}

/// Derivative of `soft_saturate`, (1 + (x / k)^2)^(-3/2).
__device__ __forceinline__ float soft_saturate_slope(float value, float knee) {
  const float ratio = value / knee;
  const float inverse = rsqrtf(1.0f + ratio * ratio);
  return inverse * inverse * inverse;
}

__device__ __forceinline__ float block_silu(float value) {
  return value / (1.0f + __expf(-value));
}

__device__ __forceinline__ float block_silu_slope(float value) {
  const float gate = 1.0f / (1.0f + __expf(-value));
  return gate * (1.0f + value * (1.0f - gate));
}

/// Coordinate of the moment layout of one degree, component and channel.
template <class B>
__device__ __forceinline__ int moment_coordinate(int degree,
                                                 int component,
                                                 int channel) {
  return B::moment_offset(degree) + component * B::width_of(degree) + channel;
}

/// Degree, component and channel of an angular moment coordinate.
template <class B, int Lmax>
__device__ __forceinline__ void decode_angular(int coordinate,
                                               int& degree,
                                               int& component,
                                               int& channel) {
  degree = Lmax;
#pragma unroll
  for (int l = Lmax; l >= 1; --l) {
    if (coordinate >= B::moment_offset(l)) {
      degree = l;
      break;
    }
  }
  const int offset = coordinate - B::moment_offset(degree);
  component = offset / B::width_of(degree);
  channel = offset % B::width_of(degree);
}

// === Node maps ===
//
// The node matrix stores the gate, value and neighbor projections. The
// first column tile reuses the saturated inputs for the two null-mass dot
// products. Only those logits receive a bias. Backward recomputes the gate
// and value, then applies the transpose of the layer and the saturation slope.

/// GEMM tile of the node maps: 32 nodes by 64 columns, 4 x 4 accumulators per
/// lane over 32-deep slices, the small tile of the fitting network.
using NodeTile = deepmd_gemm::GemmTile<32, 64, 4, 4, 32, 2, 2, 3>;
static_assert(NodeTile::cols >= 2 * kBlockStateHidden,
              "the first column tile holds the gate and the value");

/// The A operand of the node input layer, the invariants of a run saturated
/// while they are staged.
struct SaturatedStager : deepmd_gemm::InputStager<NodeTile, true> {
  using Base = deepmd_gemm::InputStager<NodeTile, true>;
  float knee;

  __device__ SaturatedStager(
      const float* descriptor, long row0, long nodes, int width, float knee_)
      : Base(descriptor, row0, nodes, width), knee(knee_) {}

  __device__ __forceinline__ void commit(
      float (*a)[NodeTile::rows + deepmd_gemm::kSkew]) {
#pragma unroll
    for (auto& value : this->v) {
      value = make_float4(
          soft_saturate(value.x, knee), soft_saturate(value.y, knee),
          soft_saturate(value.z, knee), soft_saturate(value.w, knee));
    }
    Base::commit(a);
  }
};

/// The accumulators of the node input layer of the tile of a CTA, for the
/// column tile at ``tile.col0``. When ``ComputeNull`` is true, CTA 0 reuses
/// each saturated descriptor slice in ``smem.a`` to form the two null-mass
/// dot products without re-reading the descriptor from global memory.
template <int Channels, int Lmax, bool ComputeNull = false>
__device__ __forceinline__ float node_input_layer(
    const BlockArguments& block,
    const deepmd_gemm::TileIndex& tile,
    const deepmd_gemm::LaneOrigin& origin,
    deepmd_gemm::GemmStorage<NodeTile>& smem,
    deepmd_gemm::Accumulators<NodeTile>& acc) {
  using B = BlockProfile<Channels, Lmax>;
  const int stride = block.descriptor_stride;
  SaturatedStager a(block.edges.descriptor, tile.row0, block.edges.node_count,
                    stride, __ldg(block.record + kInvariantKnee));
  deepmd_gemm::WeightStager<NodeTile> b(block.record + B::NodeWeight, tile.col0,
                                        stride, B::NodeWidth);
  if constexpr (!ComputeNull) {
    deepmd_gemm::gemm_mainloop<NodeTile>(smem, a, b, stride, origin, acc);
    return 0.0f;
  } else {
    float sum = 0.0f;
    const auto accumulate_null = [&](const auto& slice, int first) {
      if (tile.col0 != 0 || threadIdx.x >= NodeTile::rows * B::Heads) {
        return;
      }
      const int row = threadIdx.x % NodeTile::rows;
      const int head = threadIdx.x / NodeTile::rows;
      const float* weight =
          block.record + B::null_weight_offset(stride) + head * stride;
#pragma unroll
      for (int q = 0; q < NodeTile::depth; q += 4) {
        const int k = first + q;
        const float4 w =
            k < stride ? __ldg(reinterpret_cast<const float4*>(weight + k))
                       : deepmd_gemm::zero4();
        sum = fmaf(slice[q][row], w.x, sum);
        sum = fmaf(slice[q + 1][row], w.y, sum);
        sum = fmaf(slice[q + 2][row], w.z, sum);
        sum = fmaf(slice[q + 3][row], w.w, sum);
      }
    };
    deepmd_gemm::gemm_mainloop<NodeTile>(smem, a, b, stride, origin, acc,
                                         accumulate_null);
    return sum;
  }
}

/// One component of the key for a given head, in channel order.
template <class B>
__device__ __forceinline__ float project_key(const float* moments,
                                             const float* projection,
                                             int degree,
                                             int component,
                                             int head) {
  float value = 0.0f;
  for (int c = 0; c < B::width_of(degree); ++c) {
    value = fmaf(moments[moment_coordinate<B>(degree, component, c)],
                 __ldg(projection + c * B::Heads + head), value);
  }
  return value;
}

/// The gate and the value of the state encoder of the nodes of a first column
/// tile into ``gate`` (rows, 2 StateHidden); the stores precede a barrier.
template <class B>
__device__ __forceinline__ void store_gate(
    const deepmd_gemm::LaneOrigin& origin,
    const deepmd_gemm::Accumulators<NodeTile>& acc,
    float (*gate)[B::NodeHidden]) {
#pragma unroll
  for (int i = 0; i < NodeTile::tm; ++i) {
    const int r = deepmd_gemm::accumulator_row<NodeTile>(origin, i);
#pragma unroll
    for (int g = 0; g < NodeTile::tn / 4; ++g) {
      const int n = deepmd_gemm::accumulator_col<NodeTile>(origin, g);
      if (n < B::NodeHidden) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          gate[r][n + j] = acc[i][4 * g + j];
        }
      }
    }
  }
}

/// The node maps of the nodes of one tile of the run: the neighbor term of the
/// edge hidden layer from the column tile of the CTA, and, in the CTA of the
/// first column tile, the null-mass logits, the encoded state, the saturated
/// keys of the moments of block k - 1 and the divisor columns of the
/// descriptor, which every further block carries.
template <int Channels, int Lmax>
__global__ __launch_bounds__(
    NodeTile::threads,
    NodeTile::min_blocks) void block_maps_kernel(BlockArguments block) {
  using B = BlockProfile<Channels, Lmax>;
  const Arguments& args = block.edges;
  const float* record = block.record;
  const int stride = block.descriptor_stride;
  __shared__ __align__(16) deepmd_gemm::GemmStorage<NodeTile> smem;
  const deepmd_gemm::LaneOrigin origin = deepmd_gemm::lane_origin<NodeTile>();
  const deepmd_gemm::TileIndex tile =
      deepmd_gemm::tile_index<NodeTile>(B::NodeWidth);
  deepmd_gemm::Accumulators<NodeTile> acc;
  const float null_acc =
      node_input_layer<Channels, Lmax, true>(block, tile, origin, smem, acc);

  // === Hidden-layer term ===
#pragma unroll
  for (int i = 0; i < NodeTile::tm; ++i) {
    const long row =
        tile.row0 + deepmd_gemm::accumulator_row<NodeTile>(origin, i);
#pragma unroll
    for (int g = 0; g < NodeTile::tn / 4; ++g) {
      const int n =
          tile.col0 + deepmd_gemm::accumulator_col<NodeTile>(origin, g);
      if (row >= args.node_count || n < B::NodeHidden || n >= B::NodeWidth) {
        continue;
      }
      const long node = args.node_begin + row;
      deepmd_gemm::store4(block.sources + node * B::SourceWidth +
                              B::SourceHidden + n - B::NodeHidden,
                          deepmd_gemm::accumulator_quad<NodeTile>(acc, i, g));
    }
  }
  if (tile.col0 != 0) {
    return;
  }

  // === Null-mass logits ===
  if (threadIdx.x < NodeTile::rows * B::Heads) {
    const int r = threadIdx.x % NodeTile::rows;
    const int h = threadIdx.x / NodeTile::rows;
    const long row = tile.row0 + r;
    if (row < args.node_count) {
      const long node = args.node_begin + row;
      block.centers[node * B::Heads + h] =
          null_acc + __ldg(record + B::null_bias_offset(stride) + h);
    }
  }

  // === Encoded state ===
  auto* gate = reinterpret_cast<float (*)[B::NodeHidden]>(&smem.a[0][0][0]);
  store_gate<B>(origin, acc, gate);
  __syncthreads();
  const float* state_output = record + B::state_output_offset(stride);
  const int count = static_cast<int>(
      min(static_cast<long>(NodeTile::rows), args.node_count - tile.row0));
  for (int index = threadIdx.x; index < count * Channels;
       index += NodeTile::threads) {
    const int r = index / Channels;
    const int c = index % Channels;
    float state = 0.0f;
#pragma unroll
    for (int q = 0; q < B::StateHidden; ++q) {
      state = fmaf(block_silu(gate[r][q]) * gate[r][B::StateHidden + q],
                   __ldg(state_output + q * Channels + c), state);
    }
    const long node = args.node_begin + tile.row0 + r;
    block.sources[node * B::SourceWidth + B::SourceState + c] = state;
  }
  // === Divisor columns ===
  for (int index = threadIdx.x; index < count * 2; index += NodeTile::threads) {
    const long row = tile.row0 + index / 2;
    block.divisors[(args.node_begin + row) * 2 + index % 2] =
        args.descriptor[row * stride + block.descriptor_divisor_offset +
                        index % 2];
  }
  // === Saturated keys of the moments of block k - 1 ===
  const float key_knee = __ldg(record + kKeyKnee);
  for (int index = threadIdx.x; index < count * Lmax * B::Heads;
       index += NodeTile::threads) {
    const int r = index / (Lmax * B::Heads);
    const int degree = 1 + (index / B::Heads) % Lmax;
    const int h = index % B::Heads;
    const long row = tile.row0 + r;
    const long node = args.node_begin + row;
    const float* moments = args.state_out + row * block.state_stride;
    const float* projection = record + B::key_offset(degree);
    float key[B::MaxComponents];
    float norm = 0.0f;
    for (int m = 0; m < 2 * degree + 1; ++m) {
      const float value = project_key<B>(moments, projection, degree, m, h);
      key[m] = value;
      norm = fmaf(value, value, norm);
    }
    const float scale = rsqrtf(1.0f + norm / (key_knee * key_knee));
    float* keys = block.sources + node * B::SourceWidth;
    // The halo plan transfers the entire aligned source row.
    if constexpr (B::SourceState > B::KeyWidth) {
      static_assert(B::SourceState - B::KeyWidth == B::Heads);
      if (degree == 1) {
        keys[B::KeyWidth + h] = 0.0f;
      }
    }
    for (int m = 0; m < 2 * degree + 1; ++m) {
      keys[(B::harmonic_offset(degree) + m) * B::Heads + h] = key[m] * scale;
    }
  }
}

/// The first half of the backward of the node maps, over the nodes of one tile
/// of the run: the cotangent of every column of the node input layer, from the
/// cotangent of the source features into ``map_cotangent``, and the moment
/// gradient of the keys, in the node-backward layout of block k - 1. The
/// SwiGLU state encoder pulls the state cotangent back onto its gate and
/// value, which the first column tile of the layer recomputes; the
/// hidden-layer term passes its cotangent through.
template <int Channels, int Lmax>
__global__ __launch_bounds__(
    NodeTile::threads,
    NodeTile::min_blocks) void block_map_cotangent_kernel(BlockArguments
                                                              block) {
  using P = Profile<Channels, Lmax, 0>;
  using B = BlockProfile<Channels, Lmax>;
  const Arguments& args = block.edges;
  const float* record = block.record;
  const float* state_output =
      record + B::state_output_offset(block.descriptor_stride);
  __shared__ __align__(16) deepmd_gemm::GemmStorage<NodeTile> smem;
  const deepmd_gemm::LaneOrigin origin = deepmd_gemm::lane_origin<NodeTile>();
  const deepmd_gemm::TileIndex tile =
      deepmd_gemm::tile_index<NodeTile>(NodeTile::cols);
  deepmd_gemm::Accumulators<NodeTile> acc;
  node_input_layer<Channels, Lmax, false>(block, tile, origin, smem, acc);
  auto* gate = reinterpret_cast<float (*)[B::NodeHidden]>(&smem.a[0][0][0]);
  auto* d_product = reinterpret_cast<float (*)[B::StateHidden]>(
      &smem.a[0][0][0] + NodeTile::rows * B::NodeHidden);
  store_gate<B>(origin, acc, gate);
  const int count = static_cast<int>(
      min(static_cast<long>(NodeTile::rows), args.node_count - tile.row0));

  // === Cotangent of the SwiGLU products ===
  for (int index = threadIdx.x; index < count * B::StateHidden;
       index += NodeTile::threads) {
    const int r = index / B::StateHidden;
    const int q = index % B::StateHidden;
    const float* gradient =
        block.source_gradient + (tile.row0 + r) * B::SourceWidth;
    float value = 0.0f;
    for (int c = 0; c < Channels; ++c) {
      value = fmaf(gradient[B::SourceState + c],
                   __ldg(state_output + q * Channels + c), value);
    }
    d_product[r][q] = value;
  }
  __syncthreads();

  // === Cotangent of the node input layer ===
  for (int index = threadIdx.x; index < count * B::NodeWidth;
       index += NodeTile::threads) {
    const int r = index / B::NodeWidth;
    const int n = index % B::NodeWidth;
    const long row = tile.row0 + r;
    const float* gradient = block.source_gradient + row * B::SourceWidth;
    float value = 0.0f;
    if (n < B::NodeHidden) {
      const int q = n % B::StateHidden;
      const float pre = gate[r][q];
      value = n < B::StateHidden
                  ? d_product[r][q] * gate[r][B::StateHidden + q] *
                        block_silu_slope(pre)
                  : d_product[r][q] * block_silu(pre);
    } else {
      value = gradient[B::SourceHidden + n - B::NodeHidden];
    }
    block.map_cotangent[row * B::NodeWidth + n] = value;
  }

  // === Moment gradient of the keys ===
  // One warp per node. For every degree the lanes form the keys of both
  // heads, the cotangent of the raw keys through the saturation, and then
  // the moment gradient of every coordinate of the degree, with the angular
  // mass term reduced over the warp in a fixed order.
  constexpr int Warps = NodeTile::threads / kWarpSize;
  __shared__ float key_scratch[Warps][2][B::Heads * B::MaxComponents];
  const float key_knee = __ldg(record + kKeyKnee);
  const int warp = threadIdx.x / kWarpSize;
  const int lane = threadIdx.x % kWarpSize;
  for (int r = warp; r < count; r += Warps) {
    const long row = tile.row0 + r;
    const float* moments = args.state_out + row * block.state_stride;
    const float angular_norm = moments[block.moment_width + 1];
    const float* gradient = block.source_gradient + row * B::SourceWidth;
    float* output = block.keys_gradient + row * block.state_stride;
    float* key = key_scratch[warp][0];
    float* d_key = key_scratch[warp][1];
    // Only the angular coordinates carry a key gradient.
    for (int coordinate = lane; coordinate < block.state_stride;
         coordinate += kWarpSize) {
      if (coordinate < P::VectorOffset || coordinate >= B::GeometricWidth) {
        output[coordinate] = 0.0f;
      }
    }
    float mass = 0.0f;
#pragma unroll
    for (int degree = 1; degree <= Lmax; ++degree) {
      const float* projection = record + B::key_offset(degree);
      const int width = B::width_of(degree);
      const int components = 2 * degree + 1;
      // key[h][m] = sum_c X[m][c] P[c][h]
      if (lane < components * B::Heads) {
        const int m = lane / B::Heads;
        const int h = lane % B::Heads;
        key[h * B::MaxComponents + m] =
            project_key<B>(moments, projection, degree, m, h);
      }
      __syncwarp();
      // k = b / s with s = sqrt(1 + |b|^2 / kappa^2), so
      // db = dk / s - b (b . dk) / (kappa^2 s^3).
      if (lane < components * B::Heads) {
        const int m = lane / B::Heads;
        const int h = lane % B::Heads;
        float norm = 0.0f;
        float dot = 0.0f;
        for (int n = 0; n < components; ++n) {
          const float value = key[h * B::MaxComponents + n];
          norm = fmaf(value, value, norm);
          dot = fmaf(value,
                     gradient[(B::harmonic_offset(degree) + n) * B::Heads + h],
                     dot);
        }
        const float inverse = rsqrtf(1.0f + norm / (key_knee * key_knee));
        const float shrink =
            dot * inverse * inverse * inverse / (key_knee * key_knee);
        d_key[h * B::MaxComponents + m] =
            gradient[(B::harmonic_offset(degree) + m) * B::Heads + h] *
                inverse -
            key[h * B::MaxComponents + m] * shrink;
      }
      __syncwarp();
      for (int index = lane; index < components * width; index += kWarpSize) {
        const int m = index / width;
        const int c = index % width;
        const int coordinate = moment_coordinate<B>(degree, m, c);
        float d_moment = 0.0f;
#pragma unroll
        for (int h = 0; h < B::Heads; ++h) {
          d_moment = fmaf(d_key[h * B::MaxComponents + m],
                          __ldg(projection + c * B::Heads + h), d_moment);
        }
        // The node-backward layout holds the gradient of the raw sums, the
        // normalized one times the norm.
        output[coordinate] = d_moment * angular_norm;
        mass = fmaf(d_moment, moments[coordinate], mass);
      }
      __syncwarp();
    }
    // A normalized moment X = rho n depends on the angular mass through n,
    // dn / dmass = -n^3 / 2.
    mass = warp_sum(mass);
    if (lane == 0) {
      output[block.moment_width + 1] =
          -0.5f * angular_norm * angular_norm * mass;
    }
  }
}

/// The second half of the backward of the node maps, over one tile of the
/// invariants of the run: their cotangent, the cotangent of the node input
/// layer contracted with the transpose of the layer plus the null-mass term,
/// times the slope of the saturation, replacing the invariants in place.
template <int Channels, int Lmax>
__global__ __launch_bounds__(
    NodeTile::threads,
    NodeTile::min_blocks) void block_map_input_kernel(BlockArguments block) {
  using B = BlockProfile<Channels, Lmax>;
  const Arguments& args = block.edges;
  const int stride = block.descriptor_stride;
  const int width = block.descriptor_width;
  __shared__ __align__(16) deepmd_gemm::GemmStorage<NodeTile> smem;
  const deepmd_gemm::LaneOrigin origin = deepmd_gemm::lane_origin<NodeTile>();
  const deepmd_gemm::TileIndex tile = deepmd_gemm::tile_index<NodeTile>(stride);
  deepmd_gemm::Accumulators<NodeTile> acc;
  {
    deepmd_gemm::InputStager<NodeTile, true> a(block.map_cotangent, tile.row0,
                                               args.node_count, B::NodeWidth);
    deepmd_gemm::WeightTransposeStager<NodeTile> b(
        block.record + B::NodeWeight, tile.col0, B::NodeWidth, stride);
    deepmd_gemm::gemm_mainloop<NodeTile>(smem, a, b, B::NodeWidth, origin, acc);
  }
  const float knee = __ldg(block.record + kInvariantKnee);
  const float* null_w = block.record + B::null_weight_offset(stride);
#pragma unroll
  for (int g = 0; g < NodeTile::tn / 4; ++g) {
    const int k = tile.col0 + deepmd_gemm::accumulator_col<NodeTile>(origin, g);
    const float4 nw0 = k < stride
                           ? __ldg(reinterpret_cast<const float4*>(null_w + k))
                           : deepmd_gemm::zero4();
    const float4 nw1 =
        k < stride ? __ldg(reinterpret_cast<const float4*>(null_w + stride + k))
                   : deepmd_gemm::zero4();
#pragma unroll
    for (int i = 0; i < NodeTile::tm; ++i) {
      const long row =
          tile.row0 + deepmd_gemm::accumulator_row<NodeTile>(origin, i);
      if (row >= args.node_count || k >= stride) {
        continue;
      }
      const float2 cg = __ldg(reinterpret_cast<const float2*>(
          block.center_gradient + row * B::Heads));
      const long base = row * stride + k;
      const float4 inv =
          __ldcg(reinterpret_cast<const float4*>(args.descriptor + base));
      float4 out;
      out.x = k + 0 < width
                  ? fmaf(cg.y, nw1.x, fmaf(cg.x, nw0.x, acc[i][4 * g + 0])) *
                        soft_saturate_slope(inv.x, knee)
                  : 0.0f;
      out.y = k + 1 < width
                  ? fmaf(cg.y, nw1.y, fmaf(cg.x, nw0.y, acc[i][4 * g + 1])) *
                        soft_saturate_slope(inv.y, knee)
                  : 0.0f;
      out.z = k + 2 < width
                  ? fmaf(cg.y, nw1.z, fmaf(cg.x, nw0.z, acc[i][4 * g + 2])) *
                        soft_saturate_slope(inv.z, knee)
                  : 0.0f;
      out.w = k + 3 < width
                  ? fmaf(cg.y, nw1.w, fmaf(cg.x, nw0.w, acc[i][4 * g + 3])) *
                        soft_saturate_slope(inv.w, knee)
                  : 0.0f;
      deepmd_gemm::store4(args.descriptor + base, out);
    }
  }
}

// === Node part of the backward ===

/// From the node-backward output at the moments of block k, the destination
/// cotangents that the edges of block k read, the cotangent of the null-mass
/// logits, and the moment gradient carried back to the first block. One warp
/// owns one node.
template <int Channels, int Lmax>
__global__ __launch_bounds__(kBlockThreads) void block_cotangent_kernel(
    BlockArguments block) {
  using P = Profile<Channels, Lmax, 0>;
  using B = BlockProfile<Channels, Lmax>;
  const Arguments& args = block.edges;
  const float* edge_record =
      block.record + B::edge_section_offset(block.descriptor_stride);
  const int lane = threadIdx.x % kWarpSize;
  const long row =
      static_cast<long>(blockIdx.x) * kBlockWarps + threadIdx.x / kWarpSize;
  if (row >= args.node_count) {
    return;
  }
  const long node = args.node_begin + row;
  const float* gradient = block.moment_gradient + row * block.state_stride;
  const float angular_norm =
      block.first_state[node * block.state_stride + block.moment_width + 1];
  const float* transport = block.transport + row * B::TransportWidth;
  float* cotangents = block.cotangents + node * B::CotangentWidth;
  float* carried = block.carried + node * block.state_stride;

  // The transported keys enter the angular moments after the division, so the
  // mass gradient of the node backward, formed against the whole moment,
  // overcounts their share by -n^2/2 d.T, which the correction restores.
  float correction = 0.0f;
  for (int coordinate = P::VectorOffset + lane; coordinate < B::GeometricWidth;
       coordinate += kWarpSize) {
    int degree, component, channel;
    decode_angular<B, Lmax>(coordinate, degree, component, channel);
    const float* output = edge_record + B::output_offset(degree);
    const int harmonic = B::harmonic_offset(degree) + component;
    float transported = 0.0f;
#pragma unroll
    for (int h = 0; h < B::Heads; ++h) {
      transported =
          fmaf(transport[harmonic * B::Heads + h],
               __ldg(output + h * B::width_of(degree) + channel), transported);
    }
    correction = fmaf(gradient[coordinate], transported, correction);
  }
  correction = 0.5f * angular_norm * warp_sum(correction);

  for (int coordinate = lane; coordinate < B::CotangentTransport;
       coordinate += kWarpSize) {
    cotangents[coordinate] =
        coordinate < B::GeometricWidth ? gradient[coordinate] : 0.0f;
  }
  // dE/dT = d / n for an angular coordinate, and T = (R / den) O.
  float null_gradient[B::Heads] = {};
  for (int q = lane; q < B::KeyWidth; q += kWarpSize) {
    const int harmonic = q / B::Heads;
    const int h = q % B::Heads;
    const int degree = B::harmonic_degree(harmonic);
    const int component = harmonic - B::harmonic_offset(degree);
    const float* output = edge_record + B::output_offset(degree);
    float value = 0.0f;
    for (int c = 0; c < B::width_of(degree); ++c) {
      value = fmaf(gradient[moment_coordinate<B>(degree, component, c)],
                   __ldg(output + h * B::width_of(degree) + c), value);
    }
    const float denominator = transport[B::KeyWidth + h];
    const float d_transport = value / (angular_norm * denominator);
    cotangents[B::CotangentTransport + q] = d_transport;
#pragma unroll
    for (int head = 0; head < B::Heads; ++head) {
      if (head == h) {
        null_gradient[head] -= d_transport * transport[q];
      }
    }
  }
#pragma unroll
  for (int h = 0; h < B::Heads; ++h) {
    null_gradient[h] = warp_sum(null_gradient[h]);
  }
  if (lane < B::Heads) {
    const float mass_gradient = null_gradient[lane];
    cotangents[B::CotangentMass + lane] = mass_gradient;
    constexpr int end = B::CotangentMass + B::Heads;
    if constexpr (B::CotangentWidth > end) {
      static_assert(B::CotangentWidth - end == B::Heads);
      cotangents[end + lane] = 0.0f;
    }
    const float logit = block.centers[node * B::Heads + lane];
    block.center_gradient[row * B::Heads + lane] =
        mass_gradient / (1.0f + __expf(-logit));
  }
  for (int coordinate = lane; coordinate < block.state_stride;
       coordinate += kWarpSize) {
    if (coordinate < block.moment_width + 2) {
      const float value =
          gradient[coordinate] +
          (coordinate == block.moment_width + 1 ? correction : 0.0f);
      carried[coordinate] =
          block.accumulate_carried ? carried[coordinate] + value : value;
    } else {
      carried[coordinate] = 0.0f;
    }
  }
}

}  // namespace deepmd_dpa4c
