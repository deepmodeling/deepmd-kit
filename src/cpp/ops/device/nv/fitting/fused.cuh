// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "layers.cuh"

namespace {

// ---------------------------------------------------------------------------
// Fused network. One CTA carries a panel of ``rows`` nodes through the whole
// network and back in a single launch: every hidden layer, the energy head,
// and the cotangent of the input. The panel's activations stay in shared
// memory, feature-major so that they are the A operand of the next GEMM as
// stored, and each layer replaces its input in place once every lane has read
// it. The weights of every GEMM, forward and backward in the order they are
// multiplied, form one stream of depth slices that flows through a ring filled
// by asynchronous copies ahead of the slice being multiplied, across the layer
// boundaries, so no GEMM waits for its first slices; the backward reads the
// transposed weights, so both directions copy rows as stored. A shape that
// serves many panels per multiprocessor keeps a short ring and lets the other
// panels hide the latency of the stream; a shape for a run of fewer panels
// than multiprocessors keeps a deep one, which then hides it alone. The
// backward reads the pre-activations of every layer but the last,
// which the forward stores; the last layer's derivative and the head
// cotangent are formed from its accumulators. The output cotangent of a
// layer, which the identity residual of the layer below adds, replaces the
// pre-activation sheet the backward has just consumed.
//
// A run of no more panels than multiprocessors splits each panel over a
// cluster of CTAs when the device keeps a cluster per panel resident at once:
// CTA ``rank`` computes the columns
// [rank * cols, (rank + 1) * cols) of every GEMM and streams only those
// columns of each weight, while it keeps the whole activation panel, which
// the next GEMM contracts over. After each epilogue the CTAs assemble the
// next A operand from their column slices through an exchange sheet in global
// memory: each CTA stores its slice there and, behind a cluster barrier, the
// next GEMM loads each peer slice while multiplying the previous one.
// Saved pre-activations and output cotangents stay with their owning
// CTA. Only the A operands move between GEMMs. The head partials move
// once to the first CTA, which forms the energy.
//
// Every GEMM sums its contraction in ascending order with one fused
// multiply-add per term, the head reduces by the 32-channel butterfly and the
// ascending group sum of the per-layer kernels, and every elementwise step
// evaluates the same expression on the same operands, so the energy and the
// input cotangent are bitwise those of the per-layer path for every cluster
// size.
// ---------------------------------------------------------------------------

using deepmd::FusedNetwork;
using deepmd::kFusedLayers;

template <int kWidth,
          int kCluster,
          int kThreadRows,
          int kThreadCols,
          int kWarpRows,
          int kWarpCols,
          int kMinBlocks,
          int kStages,
          int kDepth = 8,
          int kServeQuarters = 2>
struct FusedShape {
  static constexpr int width = kWidth;
  /// CTAs that split the columns of each panel between them.
  static constexpr int cluster = kCluster;
  /// Quarters of the multiprocessors that the 32-node panels of a run must
  /// cover before a single CTA per panel serves it; a smaller run leaves the
  /// device idle enough that the per-layer kernels, which spread every layer
  /// over it, finish first.
  static constexpr int serve_quarters = kServeQuarters;
  static constexpr int min_blocks = kMinBlocks;
  /// Weight slices in the ring: the one being multiplied and those ahead.
  static constexpr int stages = kStages;
  static constexpr int rows = 4 * kThreadRows * kWarpRows;
  /// Columns of every GEMM that one CTA computes.
  static constexpr int cols = 8 * kThreadCols * kWarpCols;
  static constexpr int tm = kThreadRows;
  static constexpr int tn = kThreadCols;
  /// Contraction rows of a weight slice.
  static constexpr int depth = kDepth;
  static constexpr int warp_cols = kWarpCols;
  static constexpr int threads = 32 * kWarpRows * kWarpCols;
  /// Consecutive rows of a lane: a quad, or a pair for a lane of two rows,
  /// which gives a narrow CTA twice the lanes for the same columns.
  static constexpr int row_group = kThreadRows < 4 ? kThreadRows : 4;
  static constexpr bool paired_columns = true;
  static constexpr int row_stride = rows / (kThreadRows / row_group);
  static constexpr int col_stride = cols / (kThreadCols / 4);
  static constexpr int act_stride = rows + kSkew;
  static constexpr int weight_stride = cols + kSkew;
  static constexpr int act_floats = width * act_stride;
  static constexpr int weight_floats = kStages * depth * weight_stride;
  static constexpr int input_floats = 2 * depth * act_stride;
  static constexpr size_t bytes =
      sizeof(float) * (act_floats + weight_floats + input_floats);
  static_assert(cols * kCluster == width,
                "the CTAs of a cluster split the hidden width");
  static_assert(cols % kHeadGroup == 0,
                "every CTA of a cluster owns whole head groups");
  static_assert((kThreadRows == 2 || kThreadRows % 4 == 0) &&
                    kThreadCols % 4 == 0,
                "a lane owns whole row groups and column quads");
  static_assert(rows % 32 == 0 && width % 32 == 0,
                "the panel and the head groups are whole 32-blocks");
  static_assert(kStages >= 2, "the ring holds at least one slice ahead");
  static_assert(kDepth % 8 == 0 && width % kDepth == 0,
                "the hidden contraction is whole slices");
  static_assert((width / 32) * rows <= input_floats,
                "the head partials fit the input staging");
  // Every shape fits the 99 KB of shared memory that compute capability 8.6,
  // 8.9 and 12.x let one CTA opt in to, and so every device of compute
  // capability 8.0 or later. A device that grants less, 96 KB on 7.0 and 64 KB
  // on 7.5, takes only the shapes it admits.
  static_assert(bytes <= 101376,
                "a shape fits the opt-in shared memory of 8.6, 8.9 and 12.x");
  /// The template parameters packed into one positive integer, which names
  /// the shape in a fitting-route table (fitting_route).
  static constexpr int64_t key =
      static_cast<int64_t>(kWidth) | static_cast<int64_t>(kCluster) << 9 |
      static_cast<int64_t>(kThreadRows) << 15 |
      static_cast<int64_t>(kThreadCols) << 21 |
      static_cast<int64_t>(kWarpRows) << 27 |
      static_cast<int64_t>(kWarpCols) << 33 |
      static_cast<int64_t>(kMinBlocks) << 39 |
      static_cast<int64_t>(kStages) << 45 | static_cast<int64_t>(kDepth) << 51 |
      static_cast<int64_t>(kServeQuarters) << 58;
  static_assert(kWidth < 512 && kCluster < 64 && kThreadRows < 64 &&
                    kThreadCols < 64 && kWarpRows < 64 && kWarpCols < 64 &&
                    kMinBlocks < 64 && kStages < 64 && kDepth < 128 &&
                    kServeQuarters < 16,
                "every template parameter fits its field of the key");
};

// ---------------------------------------------------------------------------
// Two-layer SwiGLU. The two halves of each affine row hold the value and
// gate. Both execution schedules use the same product order in the input
// pullback, including the seed multiplication before the sigmoid factor.
// ---------------------------------------------------------------------------

struct SwiGLUPair {
  float value;
  float gate;
  float sigmoid;

  __device__ SwiGLUPair(float v, float g)
      : value(v), gate(g), sigmoid(fitting_sigmoid(g)) {}

  __device__ float activation() const { return value * (gate * sigmoid); }

  __device__ void pullback(float seed, float& dv, float& dg) const {
    dv = seed * gate * sigmoid;
    dg = seed * value * sigmoid * fmaf(gate, 1.f - sigmoid, 1.f);
  }
};

// Both row routes use 64 columns to leave register space for the
// running sum and the partial dot. The shorter tile stages two
// depth fragments at once to fill the same number of transfer lanes.
using SwiGLUShort = GemmTile<32, 64, 4, 4, 16, 2, 2, 3>;
using SwiGLUTall = GemmTile<64, 64, 8, 4, 8, 2, 2, 3>;
constexpr int kSwiGLUThreads = 256;
constexpr int kSwiGLUFragment = 8;

// Lane j accumulates columns j + 256 k in order. Each warp reduces its
// partials through the same tree, then lane zero adds the warps in order.
__device__ __forceinline__ void swiglu_energy(const FusedNetwork& p,
                                              long node,
                                              double energy,
                                              double* partial) {
  for (int d = 16; d; d >>= 1) {
    energy += __shfl_down_sync(0xffffffffu, energy, d);
  }
  if (!(threadIdx.x & 31)) {
    partial[threadIdx.x / 32] = energy;
  }
  __syncthreads();
  if (!threadIdx.x) {
    double sum = p.b_head ? p.b_head[0] : 0.;
    for (int k = 0; k < kSwiGLUThreads / 32; ++k) {
      sum += partial[k];
    }
    p.e[node] = sum + element_bias(p.bias_atom_e, p.atype[node]);
  }
}

// Each CTA owns a complete panel through both gated layers and their VJP.
// Column j and j+H form a value/gate pair. All rows of the panel use the
// same weight load. The shared activation panel becomes the input cotangent
// of the upper layer after the head consumes its last feature.
template <int Rows>
__global__ void swiglu_network(FusedNetwork p, int width) {
  extern __shared__ float memory[];
  float* h = memory;
  float* dz = h + Rows * width;
  const int lane = threadIdx.x;
  const long base = static_cast<long>(blockIdx.x) * Rows;
  const int count = min(static_cast<long>(Rows), p.nodes - base);
  const int pair = 2 * width;
  double energy[Rows] = {};
  if (p.x) {
    for (int layer = 0; layer < 2; ++layer) {
      const int depth = layer ? width : p.din;
      for (int j = lane; j < width; j += blockDim.x) {
        float value[Rows], gate[Rows];
        float dv[Rows] = {}, dg[Rows] = {};
#pragma unroll
        for (int i = 0; i < Rows; ++i) {
          value[i] = p.b[layer] ? p.b[layer][j] : 0.f;
          gate[i] = p.b[layer] ? p.b[layer][j + width] : 0.f;
        }
        for (int first = 0; first < depth; first += kSwiGLUFragment) {
#pragma unroll
          for (int t = 0; t < kSwiGLUFragment; ++t) {
            const int k = first + t;
            if (k >= depth) {
              break;
            }
            const auto* row = p.w[layer] + static_cast<long>(k) * pair;
            const float v = row[j], g = row[j + width];
#pragma unroll
            for (int i = 0; i < Rows; ++i) {
              if (i >= count) {
                continue;
              }
              const float x =
                  layer ? h[i * width + k] : p.x[(base + i) * p.din_stride + k];
              dv[i] = fmaf(x, v, dv[i]);
              dg[i] = fmaf(x, g, dg[i]);
            }
          }
#pragma unroll
          for (int i = 0; i < Rows; ++i) {
            merge_fragment(value[i], dv[i]);
            merge_fragment(gate[i], dg[i]);
          }
        }
#pragma unroll
        for (int i = 0; i < Rows; ++i) {
          if (i >= count) {
            continue;
          }
          const float v = value[i], g = gate[i];
          const SwiGLUPair z(v, g);
          if (p.saved && (!layer || !p.d_x)) {
            float* pre = p.saved + (layer * p.nodes + base + i) * pair + j;
            pre[0] = v;
            pre[width] = g;
          }
          if (layer) {
            energy[i] += double(z.activation()) * p.w_head[j];
            if (p.d_x) {
              const float seed = float(p.d_e[base + i]) * p.w_head[j];
              z.pullback(seed, dz[i * pair + j], dz[i * pair + width + j]);
            }
          } else {
            h[i * width + j] = z.activation();
          }
        }
      }
      __syncthreads();
    }
    auto* partial = reinterpret_cast<double*>(h);
#pragma unroll
    for (int i = 0; i < Rows; ++i) {
      if (i < count) {
        swiglu_energy(p, base + i, energy[i], partial);
        __syncthreads();
      }
    }
    if (!p.d_x) {
      return;
    }
  }
  for (int layer = 1; layer >= 0; --layer) {
    if (!layer || !p.x) {
      for (int t = lane; t < count * width; t += blockDim.x) {
        const int i = t / width, j = t % width;
        const float* pre = p.saved + (layer * p.nodes + base + i) * pair + j;
        const SwiGLUPair z(pre[0], pre[width]);
        const float seed = layer ? float(p.d_e[base + i]) * p.w_head[j] : h[t];
        z.pullback(seed, dz[i * pair + j], dz[i * pair + width + j]);
      }
      __syncthreads();
    }
    const int depth = layer ? width : p.din;
    for (int j = lane; j < depth; j += blockDim.x) {
      float acc[Rows] = {}, part[Rows] = {};
      for (int first = 0; first < pair; first += kSwiGLUFragment) {
#pragma unroll
        for (int t = 0; t < kSwiGLUFragment; ++t) {
          const int k = first + t;
          if (k >= pair) {
            break;
          }
          const float w =
              p.wt[layer][static_cast<long>(k) * p.pitch[layer] + j];
#pragma unroll
          for (int i = 0; i < Rows; ++i) {
            if (i < count) {
              part[i] = fmaf(dz[i * pair + k], w, part[i]);
            }
          }
        }
#pragma unroll
        for (int i = 0; i < Rows; ++i) {
          merge_fragment(acc[i], part[i]);
        }
      }
#pragma unroll
      for (int i = 0; i < Rows; ++i) {
        if (i >= count) {
          continue;
        }
        if (layer) {
          h[i * width + j] = acc[i];
        } else {
          p.d_x[(base + i) * p.din_stride + j] = acc[i];
        }
      }
    }
    __syncthreads();
  }
}

// Each affine map occupies one (nodes, 2 * width) sheet. The second map
// computes its input activation while loading the two halves of the first
// sheet. This keeps the original value and gate for the pullback without
// reserving a third sheet or using the descriptor as temporary storage.
template <class Tile>
struct SwiGLUStager {
  InputStager<Tile, true> value;
  InputStager<Tile, true> gate;

  __device__ SwiGLUStager(const float* pre, long row, long nodes, int width)
      : value(pre, row, nodes, width, 2 * width),
        gate(pre + width, row, nodes, width, 2 * width) {}

  __device__ void fetch(int k) {
    value.fetch(k);
    gate.fetch(k);
  }

  __device__ void commit(float (*a)[Tile::rows + kSkew]) {
    constexpr int count = TransposedSlice<Tile, Tile::rows>::count;
    float4 h[count];
#pragma unroll
    for (int s = 0; s < count; ++s) {
      const float4 v = value.v[s], g = gate.v[s];
      h[s] = make_float4(
          SwiGLUPair(v.x, g.x).activation(), SwiGLUPair(v.y, g.y).activation(),
          SwiGLUPair(v.z, g.z).activation(), SwiGLUPair(v.w, g.w).activation());
    }
    store_transposed<Tile, Tile::rows>(a, h);
  }
};

// The scalar head consumes each upper value/gate pair once. Its cotangent
// replaces that pair before the transpose reads any of the upper sheet.
__global__ void swiglu_head(FusedNetwork p, int width) {
  __shared__ double partial[kSwiGLUThreads / 32];
  const long node = blockIdx.x;
  float* pre = p.saved + (p.nodes + node) * 2 * width;
  double energy = 0.;
  for (int j = threadIdx.x; j < width; j += kSwiGLUThreads) {
    const SwiGLUPair z(pre[j], pre[j + width]);
    const float w = p.w_head[j];
    energy += double(z.activation()) * w;
    if (p.d_x) {
      z.pullback(float(p.d_e[node]) * w, pre[j], pre[j + width]);
    }
  }
  swiglu_energy(p, node, energy, partial);
}

// A CTA owns one output tile, including the matching gate columns in the
// pullback of the upper map. Only that CTA reads those lower pre-activations
// during the transpose, so their cotangents can replace them in place.
template <class Tile, int Layer, bool Backward>
__global__ void __launch_bounds__(Tile::threads, Tile::min_blocks)
    swiglu_projection(FusedNetwork p, int width) {
  __shared__ __align__(16) GemmStorage<Tile> smem;
  const int pair = 2 * width;
  const int input = Layer ? width : p.din;
  const int outputs = Backward ? input : pair;
  const int depth = Backward ? pair : input;
  float* sheet = p.saved + Layer * p.nodes * pair;
  const LaneOrigin o = lane_origin<Tile>();
  const TileIndex tile = tile_index<Tile>(outputs);
  Accumulators<Tile> acc{};
  if constexpr (!Backward) {
#pragma unroll
    for (int j = 0; j < Tile::tn; ++j) {
      const int col = tile.col0 + accumulator_col<Tile>(o, j / 4) + j % 4;
      const float bias = p.b[Layer] && col < pair ? p.b[Layer][col] : 0.f;
#pragma unroll
      for (int i = 0; i < Tile::tm; ++i) {
        acc[i][j] = bias;
      }
    }
  }
  {
    WeightStager<Tile> sb(Backward ? p.wt[Layer] : p.w[Layer], tile.col0, depth,
                          Backward ? p.pitch[Layer] : pair);
    if constexpr (Layer && !Backward) {
      SwiGLUStager<Tile> sa(p.saved, tile.row0, p.nodes, width);
      gemm_mainloop<Tile, false, kSwiGLUFragment>(smem, sa, sb, depth, o, acc);
    } else {
      InputStager<Tile, true> sa(Backward ? sheet : p.x, tile.row0, p.nodes,
                                 depth, Backward ? pair : p.din_stride);
      gemm_mainloop<Tile, false, kSwiGLUFragment>(smem, sa, sb, depth, o, acc);
    }
  }
#pragma unroll
  for (int i = 0; i < Tile::tm; ++i) {
    const long m = tile.row0 + accumulator_row<Tile>(o, i);
    if (m >= p.nodes) {
      continue;
    }
#pragma unroll
    for (int g = 0; g < Tile::tn / 4; ++g) {
      const int n = tile.col0 + accumulator_col<Tile>(o, g);
      if (n >= outputs) {
        continue;
      }
      const float4 q = accumulator_quad<Tile>(acc, i, g);
      if constexpr (!Backward) {
        store4(sheet + m * pair + n, q);
      } else if constexpr (Layer) {
        float* pre = p.saved + m * pair + n;
        const float4 v = load4_rw(pre);
        const float4 z = load4_rw(pre + width);
        float4 dv, dg;
        SwiGLUPair(v.x, z.x).pullback(q.x, dv.x, dg.x);
        SwiGLUPair(v.y, z.y).pullback(q.y, dv.y, dg.y);
        SwiGLUPair(v.z, z.z).pullback(q.z, dv.z, dg.z);
        SwiGLUPair(v.w, z.w).pullback(q.w, dv.w, dg.w);
        store4(pre, dv);
        store4(pre + width, dg);
      } else {
        store4(p.d_x + m * p.din_stride + n, q);
      }
    }
  }
}

/// Copy 16 bytes into shared memory, zero-filled when the source is outside
/// the operand. In an image compiled for compute capability 8.0 or later the
/// copy is asynchronous and completes at the matching ``copy_async_wait``; an
/// image compiled for compute capability 7.x copies at once, which the
/// barriers of the ring order the same way.
__device__ __forceinline__ void copy_async16(void* dst,
                                             const void* src,
                                             bool valid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" ::"r"(address),
               "l"(src), "r"(valid ? 16 : 0));
#else
  *static_cast<float4*>(dst) =
      valid ? *static_cast<const float4*>(src) : zero4();
#endif
}

__device__ __forceinline__ void copy_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int kPending>
__device__ __forceinline__ void copy_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;\n" ::"n"(kPending));
#endif
}

/// A operand of the first layer: depth columns of the row-major (nodes,
/// stride) input for the panel's rows, stored feature-major. Rows past the
/// run are clamped to its last row and depths past ``extent`` are zero. The
/// input is read through L2, since the input cotangent the kernel writes may
/// take its place (see load4_rw).
template <class S, bool kVector>
struct FusedInputColumns;

/// Vectorized float4 __ldcg path for 16-byte aligned rows: lane pairs cover
/// the 32-byte segment of one row (matching TransposedSlice) so global reads
/// coalesce into single cache sectors and the four scalar stores per quad land
/// on 32 distinct shared-memory banks.
template <class S>
struct FusedInputColumns<S, true> {
  static constexpr int quads = S::rows * S::depth / 4;
  static constexpr int count = (quads + S::threads - 1) / S::threads;
  const float* x;
  long row0;
  long nodes;
  int extent;
  int stride;
  float4 v[count];

  __device__ static int row_of(int q) { return (q / 2) % S::rows; }
  __device__ static int quad_of(int q) {
    return q % 2 + 2 * (q / (2 * S::rows));
  }

  __device__ FusedInputColumns(
      const float* x_, long row0_, long nodes_, int extent_, int stride_)
      : x(x_), row0(row0_), nodes(nodes_), extent(extent_), stride(stride_) {}

  __device__ __forceinline__ void fetch(int k0) {
#pragma unroll
    for (int s = 0; s < count; ++s) {
      const int q = threadIdx.x + s * S::threads;
      if (q < quads) {
        const long row = min(row0 + row_of(q), nodes - 1);
        const int k = k0 + 4 * quad_of(q);
        v[s] = k < extent ? load4_rw(x + row * stride + k) : zero4();
      }
    }
  }

  __device__ __forceinline__ void commit(float (*a)[S::act_stride]) {
#pragma unroll
    for (int s = 0; s < count; ++s) {
      const int q = threadIdx.x + s * S::threads;
      if (q < quads) {
        const int k = 4 * quad_of(q);
        const int r = row_of(q);
        a[k][r] = v[s].x;
        a[k + 1][r] = v[s].y;
        a[k + 2][r] = v[s].z;
        a[k + 3][r] = v[s].w;
      }
    }
  }
};

/// Scalar fallback for unaligned input rows.
template <class S>
struct FusedInputColumns<S, false> {
  static constexpr int items = S::rows * S::depth;
  static constexpr int count = (items + S::threads - 1) / S::threads;
  const float* x;
  long row0;
  long nodes;
  int extent;
  int stride;
  float v[count];

  __device__ FusedInputColumns(
      const float* x_, long row0_, long nodes_, int extent_, int stride_)
      : x(x_), row0(row0_), nodes(nodes_), extent(extent_), stride(stride_) {}

  __device__ __forceinline__ void fetch(int k0) {
#pragma unroll
    for (int s = 0; s < count; ++s) {
      const int item = threadIdx.x + s * S::threads;
      const long row = min(row0 + item / S::depth, nodes - 1);
      const int k = k0 + item % S::depth;
      v[s] = item < items && k < extent ? __ldcg(x + row * stride + k) : 0.f;
    }
  }

  __device__ __forceinline__ void commit(float (*a)[S::act_stride]) {
#pragma unroll
    for (int s = 0; s < count; ++s) {
      const int item = threadIdx.x + s * S::threads;
      if (item < items) {
        a[item % S::depth][item / S::depth] = v[s];
      }
    }
  }
};

/// B operand of one GEMM of the fused network: rows [0, rows_valid) and the
/// columns from ``col0`` below ``cols_valid`` of a row-major weight at row
/// ``pitch``, in ``slices`` depth slices.
struct FusedOperand {
  const float* base;
  int pitch;
  int col0;
  int cols_valid;
  int rows_valid;
  int slices;
};

/// GEMMs of the fused network in the order the kernel multiplies them: the
/// forward layers from the first, then the backward from the last layer down,
/// where the first layer takes one pass per block of ``width`` input columns.
__device__ __forceinline__ int fused_gemm_count(const FusedNetwork& p,
                                                int width) {
  return 2 * p.n_layer - 1 + (p.din + width - 1) / width;
}

/// Operand of GEMM ``gemm`` in the order of ``fused_gemm_count``, restricted
/// to the columns from ``col0`` of every block of ``width`` output columns.
template <class S, bool Gradient>
__device__ __forceinline__ FusedOperand fused_operand(const FusedNetwork& p,
                                                      int gemm,
                                                      int col0) {
  const int last = p.n_layer - 1;
  if (!Gradient || gemm <= last) {
    const int din = gemm == 0 ? p.din : S::width;
    return {p.w[gemm], S::width, col0,
            S::width,  din,      (din + S::depth - 1) / S::depth};
  }
  const int back = gemm - last - 1;
  const int l = back < last ? last - back : 0;
  const int pass = back < last ? 0 : back - last;
  return {p.wt[l],    p.pitch[l], pass * S::width + col0,
          p.pitch[l], S::width,   S::width / S::depth};
}

/// The weight slices of every GEMM of the network as one stream through the
/// ring, each restricted to the columns of the CTA from ``col0``. Every lane
/// walks the same sequence: the issuing cursor runs ``stages - 1`` slices
/// ahead of the consuming one, and crosses into the next GEMM as soon as the
/// current one is fully issued, so the slices of a GEMM are in flight while
/// the epilogue of the previous one runs. A lane copies the same 16-byte
/// words of every slice, ``depth`` operand rows further down each time, so it
/// keeps a source offset per word and derives the offsets anew only when the
/// stream enters the next GEMM. Rows and columns outside the operand arrive
/// as zeros.
template <class S, bool Gradient>
class WeightStream {
 public:
  using Ring = float (*)[S::depth][S::weight_stride];

  __device__ WeightStream(const FusedNetwork& p, Ring ring, int col0)
      : p_(p),
        ring_(ring),
        total_(Gradient ? fused_gemm_count(p, S::width) : p.n_layer),
        col0_(col0) {
    aim();
#pragma unroll
    for (int s = 0; s < S::stages - 1; ++s) {
      issue(s);
    }
  }

  /// Wait for the next slice, issue the slice that the ring frees in its
  /// place, and return the ring row of the waited slice. The barrier also
  /// releases the slot of the previous slice, which every lane has
  /// multiplied by then.
 __device__ __forceinline__ const float (*next()) [S::weight_stride] {
   copy_async_wait<S::stages - 2>();
   __syncthreads();
   issue((consumed_ + S::stages - 1) % S::stages);
   return ring_[consumed_++ % S::stages];
 }

 private : static constexpr int kQuads = S::cols / 4;
  static constexpr int kItems = S::depth * kQuads;
  static_assert(kItems % S::threads == 0,
                "the lanes copy the 16-byte words of a slice in whole rounds");
  static constexpr int kWords = kItems / S::threads;

  /// Row and column of word ``w`` of a slice that the lane copies.
  __device__ static int line(int w) {
    return (threadIdx.x + w * S::threads) / kQuads;
  }
  __device__ static int column(int w) {
    return 4 * ((threadIdx.x + w * S::threads) % kQuads);
  }

  /// Point the offsets at the first slice of the GEMM under the cursor.
  __device__ __forceinline__ void aim() {
    operand_ = fused_operand<S, Gradient>(p_, gemm_, col0_);
    slice_ = 0;
#pragma unroll
    for (int w = 0; w < kWords; ++w) {
      offset_[w] = line(w) * operand_.pitch + operand_.col0 + column(w);
    }
  }

  /// Issue the slice under the issuing cursor into ``slot``, or nothing past
  /// the end of the stream, and close the copy group either way, so that the
  /// group count of every lane stays aligned with the slices.
  __device__ __forceinline__ void issue(int slot) {
    if (gemm_ < total_) {
      const int k0 = slice_ * S::depth;
#pragma unroll
      for (int w = 0; w < kWords; ++w) {
        const bool valid = operand_.col0 + column(w) < operand_.cols_valid &&
                           k0 + line(w) < operand_.rows_valid;
        copy_async16(&ring_[slot][line(w)][column(w)],
                     operand_.base + (valid ? offset_[w] : 0), valid);
        offset_[w] += S::depth * operand_.pitch;
      }
      if (++slice_ == operand_.slices && ++gemm_ < total_) {
        aim();
      }
    }
    copy_async_commit();
  }

  const FusedNetwork& p_;
  Ring ring_;
  int total_;
  int col0_;
  FusedOperand operand_;  // of the GEMM under the issuing cursor
  int gemm_ = 0;
  int slice_ = 0;
  int consumed_ = 0;
  int offset_[kWords];  // of each word of the lane in the next slice
};

/// C = A @ B over ``slices`` depth slices of an A operand resident in shared
/// memory, feature-major, and the next GEMM of the stream. The closing
/// barrier releases the A operand to the caller's epilogue.
template <class S, bool Gradient>
__device__ __forceinline__ void fused_resident_gemm(
    const float (*a)[S::act_stride],
    WeightStream<S, Gradient>& stream,
    int slices,
    const LaneOrigin& o,
    Accumulators<S>& acc) {
  zero_accumulators<S>(acc);
  for (int s = 0; s < slices; ++s) {
    multiply_slice<S>(a + s * S::depth, stream.next(), o, acc);
  }
  __syncthreads();
}

/// Store quad ``v`` of feature-major shared rows at (feature n, row r).
template <class S>
__device__ __forceinline__ void store_feature_quad(float (*act)[S::act_stride],
                                                   int n,
                                                   int r,
                                                   float4 v) {
  act[n][r] = v.x;
  act[n + 1][r] = v.y;
  act[n + 2][r] = v.z;
  act[n + 3][r] = v.w;
}

template <class S>
__device__ __forceinline__ float4
load_feature_quad(const float (*act)[S::act_stride], int n, int r) {
  return make_float4(act[n][r], act[n + 1][r], act[n + 2][r], act[n + 3][r]);
}

/// Arrive on the barrier of the cluster, with release semantics: the memory
/// operations of the thread before it are visible to every thread of the
/// cluster once that thread's matching ``cluster_wait`` returns. Code compiled
/// for a virtual architecture below compute_90 has no clusters, and the
/// dispatch selects a cluster shape only for a kernel image compiled for
/// compute_90 or later. The cluster primitives are the compute capability 9.0
/// intrinsics of the CUDA runtime (sm_90_rt.h).
__device__ __forceinline__ void cluster_arrive() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  __cluster_barrier_arrive();
#else
  __trap();
#endif
}

/// Wait, with acquire semantics, until every thread of the cluster has
/// arrived on the barrier phase of this thread's last ``cluster_arrive``.
__device__ __forceinline__ void cluster_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  __cluster_barrier_wait();
#else
  __trap();
#endif
}

/// ``p`` in the shared memory of CTA ``rank`` of the cluster.
__device__ __forceinline__ float* cluster_shared(float* p, int rank) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  return static_cast<float*>(__cluster_map_shared_rank(p, rank));
#else
  __trap();
  return p;
#endif
}

/// The column slices of the A operands that the CTAs of a cluster exchange
/// between GEMMs, through the panel's rows of the (nodes, width) exchange
/// sheet, and the head partials that the first CTA collects. A single CTA
/// holds every column itself, and every step is empty.
///
/// One sheet serves every exchange of the pass, so no CTA may store its slice
/// of an exchange while another still loads the previous one. The cluster
/// barrier therefore alternates two phases per exchange. A CTA arrives on the
/// first once it has stored its slice and waits on it before it loads the
/// slices of the others, which orders every store of the exchange before every
/// load. It arrives on the second once its last load has landed in its shared
/// rows and waits on it only before it stores its slice of the next exchange,
/// which orders every load before the next stores. The pass opens with an
/// arrival on the second phase and closes with a wait on it, so no CTA exits
/// while the first one may still read its shared memory.
template <class S>
class PanelExchange {
  /// Feature quads of a slice per lane.
  static constexpr int kQuads = S::cols * S::rows / 4 / S::threads;
  static_assert(kQuads * 4 * S::threads == S::cols * S::rows &&
                    S::rows % 16 == 0 && S::cols % 8 == 0,
                "the lanes split a slice evenly");

 public:
  /// The quads of one slice that a lane carries from the sheet.
  using Quads = float4[kQuads];

  __device__ PanelExchange(float* sheet, long row0, int rows, int rank)
      : sheet_(sheet ? sheet + row0 * S::width : nullptr),
        rows_(rows),
        rank_(rank) {
    release();
  }

  /// Wait until every CTA has loaded the previous exchange out of the sheet.
  __device__ __forceinline__ void acquire() const {
    if constexpr (S::cluster > 1) {
      cluster_wait();
    }
  }

  /// Store quad ``v`` of this CTA's slice at (row r, columns [n, n + 4)).
  __device__ __forceinline__ void publish(int r, int n, float4 v) const {
    if constexpr (S::cluster > 1) {
      if (r < rows_) {
        store4(sheet_ + (long)r * S::width + n, v);
      }
    }
  }

  /// Wait until every CTA of the cluster has stored its slice.
  __device__ __forceinline__ void open() const {
    if constexpr (S::cluster > 1) {
      cluster_arrive();
      cluster_wait();
    }
  }

  /// The first peer after ``peer`` in ascending rank, skipping this CTA, or
  /// S::cluster past the last.
  __device__ __forceinline__ int after(int peer) const {
    ++peer;
    return peer == rank_ ? peer + 1 : peer;
  }

  /// Load the lane's quads of the slice of CTA ``peer``; rows past the run
  /// are zeros. Two lanes cover the 32-byte segment of one row.
  __device__ __forceinline__ void load(int peer, Quads& v) const {
#pragma unroll
    for (int s = 0; s < kQuads; ++s) {
      v[s] = row(s) < rows_ ? load4_rw(sheet_ + (long)row(s) * S::width +
                                       peer * S::cols + feature(s))
                            : zero4();
    }
  }

  /// Store the lane's quads of the slice of CTA ``peer`` feature-major. A
  /// warp stores two quads of 16 rows, which lands the four scalar stores of
  /// each quad on 32 distinct banks.
  __device__ __forceinline__ void store(float (*act)[S::act_stride],
                                        int peer,
                                        const Quads& v) const {
#pragma unroll
    for (int s = 0; s < kQuads; ++s) {
      store_feature_quad<S>(act, peer * S::cols + feature(s), row(s), v[s]);
    }
  }

  /// In the first CTA, read the (width / 32, rows) head partials of the
  /// groups that the other CTAs own, which the barrier of the seed exchange
  /// has made visible, into its own partial rows.
  __device__ __forceinline__ void collect(float* partial) const {
    if constexpr (S::cluster > 1) {
      constexpr int kOwn = S::cols / kHeadGroup * S::rows;
      constexpr int kAll = S::width / kHeadGroup * S::rows;
      if (rank_ == 0) {
        for (int item = kOwn + threadIdx.x; item < kAll; item += S::threads) {
          partial[item] = cluster_shared(partial, item / kOwn)[item];
        }
      }
    }
  }

  /// Release the sheet to the next exchange.
  __device__ __forceinline__ void release() const {
    if constexpr (S::cluster > 1) {
      cluster_arrive();
    }
  }

 private:
  /// Row and first feature of the lane's quad ``s`` within a slice.
  __device__ static int row(int s) {
    return (threadIdx.x + s * S::threads) / 2 % S::rows;
  }
  __device__ static int feature(int s) {
    const int q = threadIdx.x + s * S::threads;
    return 4 * (q % 2) + 8 * (q / (2 * S::rows));
  }

  float* sheet_;
  int rows_;
  int rank_;
};

/// C = A @ B over a resident A operand of ``width`` features. With
/// ``gather``, the A operand is that of an open exchange: the CTA's own
/// columns are in place, and the slices of the other CTAs stream in from the
/// exchange sheet in ascending column order, the contraction order, each
/// loaded while the slices before it are multiplied and stored just before
/// its first use, so the GEMM waits on the transfer of the first slice only.
/// Storing the last of them releases the sheet. Without, the operand is
/// complete already.
template <class S, bool Gradient>
__device__ __forceinline__ void fused_gathered_gemm(
    float (*act)[S::act_stride],
    WeightStream<S, Gradient>& stream,
    const PanelExchange<S>& exchange,
    bool gather,
    const LaneOrigin& o,
    Accumulators<S>& acc) {
  constexpr int kSlices = S::width / S::depth;
  if constexpr (S::cluster == 1) {
    fused_resident_gemm<S>(act, stream, kSlices, o, acc);
  } else {
    static_assert(S::cols % S::depth == 0,
                  "every column slice is whole depth slices");
    constexpr int kPerPeer = S::cols / S::depth;
    zero_accumulators<S>(acc);
    typename PanelExchange<S>::Quads incoming;
    int peer = gather ? exchange.after(-1) : S::cluster;
    if (peer < S::cluster) {
      exchange.load(peer, incoming);
    }
    for (int s = 0; s < kSlices; ++s) {
      if (s == peer * kPerPeer) {
        exchange.store(act, peer, incoming);
        peer = exchange.after(peer);
        if (peer < S::cluster) {
          exchange.load(peer, incoming);
        } else {
          exchange.release();
        }
      }
      multiply_slice<S>(act + s * S::depth, stream.next(), o, acc);
    }
    __syncthreads();
  }
}

/// e = (sum of the group partials in ascending order + b_head) +
/// bias_atom_e[atype] for the ``rows`` rows of the panel at ``row0``.
template <class S>
__device__ __forceinline__ void panel_energy(const FusedNetwork& p,
                                             const float* partial,
                                             long row0,
                                             int rows) {
  for (int r = threadIdx.x; r < rows; r += S::threads) {
    const long m = row0 + r;
    p.e[m] = head_energy(partial + r, S::rows, S::width / kHeadGroup, p.b_head,
                         element_bias(p.bias_atom_e, p.atype[m]));
  }
}

template <class S>
constexpr int fused_min_blocks() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1000
  // Twelve-warp panels on Ampere and Hopper require more registers per
  // thread than two concurrent panels allow.
  if constexpr (S::width == 96 && S::threads == 384) {
    return 1;
  }
#endif
  return S::min_blocks;
}

template <class S, int ACT, bool Gradient = true>
__global__ void __launch_bounds__(S::threads, fused_min_blocks<S>())
    fused_network_kernel(const FusedNetwork p) {
  extern __shared__ __align__(16) float fused_smem[];
  auto act = reinterpret_cast<float (*)[S::act_stride]>(fused_smem);
  auto ring = reinterpret_cast<float (*)[S::depth][S::weight_stride]>(
      fused_smem + S::act_floats);
  auto xbuf = reinterpret_cast<float (*)[S::depth][S::act_stride]>(
      fused_smem + S::act_floats + S::weight_floats);
  // (width / 32, rows) partials of the energy head, in the input staging of
  // the first layer, which the forward has passed by then.
  float* const partial = &xbuf[0][0][0];
  const LaneOrigin o = lane_origin<S>();
  // A cluster is S::cluster consecutive CTAs of the grid, and its CTA
  // ``rank`` owns the columns from ``col0`` of every GEMM.
  const int rank = blockIdx.x % S::cluster;
  const int col0 = rank * S::cols;
  const long row0 = (long)(blockIdx.x / S::cluster) * S::rows;
  // Rows of the panel inside the run. Panel rows past it compute on the run's
  // last row, and in a cluster on zeros in the columns of the other CTAs;
  // every GEMM keeps rows apart, so their values reach only rows that are
  // never stored.
  const int rows = (int)min((long)S::rows, p.nodes - row0);
  const int last = p.n_layer - 1;
  const long sheet = p.nodes * S::width;
  float* const buffer =
      Gradient && S::cluster > 1 ? p.saved + last * sheet : p.saved;
  const PanelExchange<S> exchange(buffer, row0, rows, rank);
  Accumulators<S> acc;

  // Energy cotangent of accumulator row ``i``; rows past the run carry none.
  const auto de = [&](int i) {
    const int r = accumulator_row<S>(o, i);
    return r < rows ? (float)p.d_e[row0 + r] : 0.f;
  };

  // === Step 1. Forward through every hidden layer ===
  const bool vector_input = aligned_rows(p.x, p.din_stride);
  WeightStream<S, Gradient> stream(p, ring, col0);
  for (int l = 0; l <= last; ++l) {
    if (l == 0) {
      zero_accumulators<S>(acc);
      const int slices = (p.din + S::depth - 1) / S::depth;
      const auto run_first = [&](auto& sa) {
        sa.fetch(0);
        sa.commit(xbuf[0]);
        for (int s = 0; s < slices; ++s) {
          const bool next = s + 1 < slices;
          if (next) {
            sa.fetch((s + 1) * S::depth);
          }
          multiply_slice<S>(xbuf[s & 1], stream.next(), o, acc);
          if (next) {
            sa.commit(xbuf[(s + 1) & 1]);
          }
        }
      };
      if (vector_input) {
        FusedInputColumns<S, true> sa(p.x, row0, p.nodes, p.din, p.din_stride);
        run_first(sa);
      } else {
        FusedInputColumns<S, false> sa(p.x, row0, p.nodes, p.din, p.din_stride);
        run_first(sa);
      }
      __syncthreads();
    } else {
      exchange.open();
      fused_gathered_gemm<S>(act, stream, exchange, true, o, acc);
    }

    // Pre-activation, activation and identity residual. The last layer
    // reduces its activation against the head weight and leaves the seed
    // cotangent d_e * w_head * act'(pre + b) of the backward in its place.
    // The parameter quads are loaded before the barrier and the stores of
    // the epilogue, so that their L2 round trips overlap.
    float4 bias[S::tn / 4];
    float4 wh[S::tn / 4];
#pragma unroll
    for (int g = 0; g < S::tn / 4; ++g) {
      const int n = col0 + accumulator_col<S>(o, g);
      bias[g] = p.b[l] ? load4_ro(p.b[l] + n) : zero4();
      wh[g] = l == last ? load4_ro(p.w_head + n) : zero4();
    }
    exchange.acquire();
    // Only the residual of the first layer reads the input, and a layer has a
    // residual only when it is square, so its input rows are whole quads.
    float head[S::tm][S::tn / 4];
#pragma unroll
    for (int i = 0; i < S::tm; ++i) {
      const int r = accumulator_row<S>(o, i);
      const long mc = row0 + min(r, rows - 1);
#pragma unroll
      for (int g = 0; g < S::tn / 4; ++g) {
        const int n = col0 + accumulator_col<S>(o, g);
        const float4 z = accumulator_quad<S>(acc, i, g);
        if (Gradient && l < last && r < rows) {
          store4(p.saved + l * sheet + mc * S::width + n, z);
        }
        float4 v = act_value4<ACT>(add4(z, bias[g]));
        if (p.residual[l]) {
          float4 rv;
          if (l > 0) {
            rv = load_feature_quad<S>(act, n, r);
          } else if (vector_input) {
            rv = load4_rw(p.x + mc * p.din_stride + n);
          } else {
            const float* xr = p.x + mc * p.din_stride + n;
            rv = make_float4(__ldcg(xr), __ldcg(xr + 1), __ldcg(xr + 2),
                             __ldcg(xr + 3));
          }
          v = add4_rn(v, rv);
        }
        if (l == last) {
          head[i][g] = head_dot(v, wh[g]);
          if constexpr (!Gradient) {
            continue;
          }
          const float4 dh = scale4(de(i), wh[g]);
          v = activation_pullback<ACT>(dh, z, bias[g]);
        }
        store_feature_quad<S>(act, n, r, v);
        exchange.publish(r, n, v);
      }
    }
    if (l < last) {
      continue;
    }

    // === Step 2. Energy head: 32-channel group partials, ascending groups ===
    // Each CTA reduces the groups of its own columns; the first CTA of a
    // cluster collects those of the others once the seed exchange opens and
    // sums every group in order.
#pragma unroll
    for (int i = 0; i < S::tm; ++i) {
      const int r = accumulator_row<S>(o, i);
#pragma unroll
      for (int g = 0; g < S::tn / 4; ++g) {
        const float q = head_group_sum<S>(head[i][g]);
        if (lane_col<S>(threadIdx.x % 32) == 0) {
          partial[((col0 + accumulator_col<S>(o, g)) / kHeadGroup) * S::rows +
                  r] = q;
        }
      }
    }
  }

  const auto finish_head = [&] {
    exchange.collect(partial);
    __syncthreads();
    if (rank == 0) {
      panel_energy<S>(p, partial, row0, rows);
    }
  };
  if constexpr (!Gradient) {
    // No seed exchange follows the head. All peers must keep their
    // shared partials alive until the first CTA has collected them.
    exchange.open();
    finish_head();
    exchange.release();
  }

  // === Step 3. Backward from the seed cotangent to the input ===
  for (int l = Gradient ? last : -1; l >= 0; --l) {
    const int din = l == 0 ? p.din : S::width;
    const int passes = (din + S::width - 1) / S::width;
    for (int pass = 0; pass < passes; ++pass) {
      const int n0 = pass * S::width + col0;
      if (pass == 0) {
        exchange.open();
        if (l == last) {
          finish_head();
        }
      }
      fused_gathered_gemm<S>(act, stream, exchange, pass == 0, o, acc);

      // The global operands of the epilogue: the bias of the layer below,
      // and per quad the factor of the identity residual -- the head weight
      // at the last layer, which the energy cotangent scales, and below it
      // the output cotangent that replaced the pre-activation sheet of the
      // layer -- and the stored pre-activation of the layer below. A tile of
      // at most 16 accumulators in a CTA of at most 256 threads loads the
      // operands of every quad before the barrier and its stores, as the
      // forward loads its parameters, so that their round trips overlap each
      // other and the wait of a cluster; every other shape loads those of
      // each quad where it uses them. The two placements compute the same
      // values; the split keeps every shape within its register budget
      // without spills on sm_80, sm_90 and sm_120.
      const float* bb = l > 0 ? p.b[l - 1] : nullptr;
      float4 bias[S::tn / 4];
#pragma unroll
      for (int g = 0; g < S::tn / 4; ++g) {
        bias[g] = bb ? load4_ro(bb + n0 + accumulator_col<S>(o, g)) : zero4();
      }
      float4 factor[S::tm][S::tn / 4];
      float4 pre[S::tm][S::tn / 4];
      const auto load_operands = [&](int i, int g) {
        const int n = n0 + accumulator_col<S>(o, g);
        // Only the lane that owns a real row may read its saved projection
        // before replacing it with the cotangent.
        const int r = accumulator_row<S>(o, i);
        if (r >= rows) {
          factor[i][g] = pre[i][g] = zero4();
          return;
        }
        const long mc = row0 + r;
        factor[i][g] = !p.residual[l] ? zero4()
                       : l == last
                           ? load4_ro(p.w_head + n)
                           : load4_rw(p.saved + l * sheet + mc * S::width + n);
        pre[i][g] =
            l > 0 ? load4_rw(p.saved + (l - 1) * sheet + mc * S::width + n)
                  : zero4();
      };
      constexpr bool kAhead = S::tm * S::tn <= 16 && S::threads <= 256;
      if constexpr (kAhead) {
#pragma unroll
        for (int i = 0; i < S::tm; ++i) {
#pragma unroll
          for (int g = 0; g < S::tn / 4; ++g) {
            load_operands(i, g);
          }
        }
      }
      if (l > 0) {
        exchange.acquire();
      }
      const bool vector_output = aligned_rows(p.d_x, p.din_stride);
#pragma unroll
      for (int i = 0; i < S::tm; ++i) {
        const int r = accumulator_row<S>(o, i);
        const long mc = row0 + min(r, rows - 1);
#pragma unroll
        for (int g = 0; g < S::tn / 4; ++g) {
          const int n = n0 + accumulator_col<S>(o, g);
          if constexpr (!kAhead) {
            load_operands(i, g);
          }
          float4 v = accumulator_quad<S>(acc, i, g);
          if (p.residual[l]) {
            // v + d_e * w_head with one rounding, as the per-layer path forms
            // it; below the last layer the scale of one leaves a plain sum.
            v = fma4(l == last ? de(i) : 1.f, factor[i][g], v);
          }
          if (l > 0) {
            // dpre of the layer below, from its stored pre-activation, which
            // the cotangent then replaces.
            const float4 dpre = activation_pullback<ACT>(v, pre[i][g], bias[g]);
            store_feature_quad<S>(act, n, r, dpre);
            exchange.publish(r, n, dpre);
            if (r < rows) {
              store4(p.saved + (l - 1) * sheet + mc * S::width + n, v);
            }
          } else if (r < rows && n < p.din) {
            float* out = p.d_x + mc * p.din_stride + n;
            store_cotangent(out, v, p.din - n, vector_output);
          }
        }
      }
    }
  }
  exchange.acquire();
}

/// Destinations of the transposed weight sheets of one network, passed by
/// value so that a captured launch carries them in its parameters.
struct TransposedSheets {
  float* wt[kFusedLayers];
};

using deepmd::kTransposeTile;

/// A single launch transposes every layer into its own zero-padded sheet.
/// The input layer and the hidden layers can have different row counts.
__global__ void transpose_weights_kernel(
    const __grid_constant__ FusedNetwork p,
    int width,
    const __grid_constant__ TransposedSheets sheets) {
  const int l = blockIdx.z;
  // Hidden inputs have complete quads, so the pitch equals the channel
  // count even when the projection has separate value and gate columns.
  const int din = l == 0 ? p.din : p.pitch[l];
  const int row = blockIdx.x * kTransposeTile;
  const int col = blockIdx.y * kTransposeTile;
  if (row < p.pitch[l]) {
    deepmd::transpose_tile(p.w[l], sheets.wt[l], din, width, width, p.pitch[l],
                           row, col);
  }
}

}  // namespace
