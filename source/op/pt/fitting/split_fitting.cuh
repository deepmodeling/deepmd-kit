// SPDX-License-Identifier: LGPL-3.0-or-later
// Write A = A0 + t A1 + t^2 A2 + ... with t = 2^-11, and likewise B.
// Accumulate Ck = sum_{i+j=k} Ai Bj in FP32 for k = 0,1 (3 products)
// or k = 0,1,2 (6 products), then evaluate C(t) from low terms to high.
// These truncations omit terms of degree two and three, respectively.
// Conversion, FP32 accumulation and the nonlinearities also round.

#pragma once

#include <ATen/cuda/CUDABlas.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

#include "fitting_products.cuh"
#include "fused_fitting.h"

namespace fitting_mma {

using deepmd::SwiGLUPair;
// Check atom indices inside the graph, including after input refresh.
__device__ __forceinline__ double atomic_bias(const double* table,
                                              long ntypes,
                                              long type) {
  CUDA_KERNEL_ASSERT(type >= 0 && type < ntypes);
  return type >= 0 && type < ntypes ? table[type] : NAN;
}

// Lane j accumulates columns j + blockDim.x * k. Each warp reduces its
// partials through the same tree, then lane zero adds the warps in order.
template <class Net>
__device__ __forceinline__ bool row_energy(
    const Net& p, long node, double energy, double* partial, int warps) {
  for (int d = 16; d; d >>= 1) {
    energy += __shfl_down_sync(0xffffffffu, energy, d);
  }
  if (!(threadIdx.x & 31)) {
    partial[threadIdx.x / 32] = energy;
  }
  __syncthreads();
  if (!threadIdx.x) {
    double sum = p.b_head ? p.b_head[0] : 0.;
    for (int k = 0; k < warps; ++k) {
      sum += partial[k];
    }
    p.e[node] = sum + atomic_bias(p.bias_atom_e, p.ntypes, p.atype[node]);
    return isfinite(p.e[node]);
  }
  return true;
}

constexpr int kRows = 16;

// Keep the split panel resident even for deep networks. Their derivatives
// use the run's existing saved buffer rather than growing the CTA.
__host__ __device__ constexpr bool local_slopes(int width,
                                                int layers,
                                                int products) {
  return kRows * ((width + 8) * planes(products) * sizeof(__half) +
                  (width + 4) * (layers - 1) * sizeof(float)) <=
         47 * 1024;
}

constexpr int shared_bytes(int width, int layers, int products) {
  const int sheets = local_slopes(width, layers, products) ? layers - 1 : 0;
  return kRows * ((width + 8) * planes(products) * sizeof(__half) +
                  (width + 4) * sheets * sizeof(float));
}

template <int Layers>
struct SplitNetwork {
  const float* w[Layers];
  const float* b[Layers];
  __half* split[Layers];
  bool residual[Layers];
  bool scaled[Layers];  // The second row of b is the layer timestep.
  const float *x, *w_head, *b_head, *first_bias;
  const long* atype;
  const double *bias_atom_e, *d_e;
  double* e;
  float *saved, *d_x, *workspace;
  long nodes, ntypes;
  unsigned* retry;  // One flag per row in each pass.
  int width, din, n_layer, stride;

  __device__ __forceinline__ float bias(int l, long atom, int c) const {
    if (l == 0 && first_bias) {
      if (atom >= nodes) {
        return 0.f;
      }
      const long t = atype[atom];
      CUDA_KERNEL_ASSERT(t >= 0 && t < ntypes);
      return t >= 0 && t < ntypes ? first_bias[t * width + c] : NAN;
    }
    return b[l] ? b[l][c] : 0.f;
  }
};

// slab_layer also takes the layer and activation indices and three buffers.
constexpr int kMaxLayers =
    deepmd::fitting_layer_capacity<SplitNetwork,
                                   2 * sizeof(int) + 3 * sizeof(void*)>();
using Network = SplitNetwork<kMaxLayers>;

// A NaN in the leading plane marks rows using an out-of-range operand.
// An invalid weight therefore requests FP32 for all rows.
template <bool Six>
__device__ __forceinline__ void split(float x,
                                      __half* dst,
                                      int size,
                                      bool descriptor = false) {
  // The scaled descriptor can be smaller than the leading plane. Keep
  // its residual on the next plane in the same multiply.
  const bool fits = descriptor ? fabsf(x) <= 65504.f : fits_leading_plane(x);
  __half hi = __float2half_rn(fits ? x : __int_as_float(0x7fc00000));
  float rem = (x - __half2float(hi)) * 0x1p11f;
  __half lo = __float2half_rn(rem);
  dst[0] = hi;
  dst[size] = lo;
  if constexpr (Six) {
    dst[2 * size] = __float2half_rn((rem - __half2float(lo)) * 0x1p11f);
  }
}

// Both matrix orientations use 16x16 K-major tiles. Place the
// slices in consecutive planes so both MMA shapes can stream them.
template <bool Six>
__global__ void pack_weights(Network net, int hidden, bool row_major) {
  int layer = blockIdx.z;
  int d = layer ? hidden : net.din, h = net.width;
  int padded = layer ? hidden : pitch(d);
  int i = blockIdx.x * 16 + threadIdx.x / 16;
  int j = blockIdx.y * 16 + threadIdx.x % 16;
  if (i >= padded || j >= h) {
    return;
  }
  float x =
      i < d ? net.w[layer][i * h + j] * (h == hidden ? 1.f : 0x1p8f) : 0.f;
  int size = padded * h;
  auto store = [&](__half* dst, int k, int c, int cols) {
    if (row_major) {
      // For each GEMM the suffix W_j,...,W_0 times X_0,...,X_j forms
      // coefficient j. Place the weight planes in descending order.
      split<Six>(x, dst + (Six ? 2 : 1) * size + k * cols + c, -size);
      return;
    }
    // Consecutive lanes load consecutive fragments in the MMA's native order.
    int offset = (k / 16 * (cols / 16) + c / 16) * 256;
#if DP_GPU_MMA_TILE16
    int lane = (c % 8) * 4 + (k % 8) / 2;
    offset += lane * 8 + (c % 16 / 8) * 4 + (k % 16 / 8) * 2 + k % 2;
#else
    offset += (c % 16) * 16 + k % 16;
#endif
    split<Six>(x, dst + offset, size);
  };
  store(net.split[layer], i, j, h);
  store(net.split[layer] + planes(Six ? 6 : 3) * size, j, i, padded);
}

using Tile = float[2][4];

// One warp owns each 16 columns of a narrow layer. The complete panel
// stays in registers between layers, including through the reverse pass.
template <int Act, int Products, bool Gradient>
__global__ void __launch_bounds__(2 * kPanel, 1) forward_vjp(Network p) {
  const long first = long(blockIdx.x) * kRows;
  constexpr bool six = Products == 6;
  constexpr int slices = planes(Products);
  constexpr bool volta = DP_GPU_MMA_M8N8K4;
  constexpr bool gated = Act == kFittingSwiGLU;
  const int panel = p.width, h = gated ? panel / 2 : panel;
  const int stride = panel + 8, lane = threadIdx.x % 32, wid = threadIdx.x / 32;
  const int row = fragment_row<volta>(lane), gap = fragment_gap<volta>();
  auto column = [&](int n) { return fragment_column<volta>(lane, wid, n); };
  // Each lane owns eight output elements over two rows of the fragment.
  auto each = [&](auto&& visit) {
#pragma unroll
    for (int n = 0; n < 2; ++n)
#pragma unroll
      for (int q = 0; q < 4; ++q)
        visit(n, q, row + (q >> 1) * gap, column(n) + (q & 1));
  };
  extern __shared__ __align__(32) char scratch[];
  auto* ah = reinterpret_cast<__half*>(scratch);
  auto* slopes = reinterpret_cast<float*>(ah + kRows * stride * slices);
  const bool local = local_slopes(panel, p.n_layer + int(gated), Products);
  auto slope_at = [&](int layer, int r, int c) -> float& {
    if (local) {
      return slopes[(layer * kRows + r) * (panel + 4) + c];
    }
    return p.saved[((first + r) * p.n_layer + layer) * panel + c];
  };
  // One bit per row in each half of the mask, forward then reverse.
  __shared__ unsigned failures;
  if (threadIdx.x == 0) {
    failures = 0;
  }
  unsigned failed = 0;
  Tile acc = {}, value = {}, last_slope = {}, gate;
  Tile leading[2];
  const float weight_scale = gated ? 0x1p-8f : 1.f;
  auto dot = [&](const Tile& input, int layer, bool transpose, int offset) {
    const int padded = layer ? h : pitch(p.din);
    const float gain = transpose ? 0x1p13f : 0x1p8f;
#pragma unroll
    for (int n = 0; n < 2; ++n) {
#pragma unroll
      for (int q = 0; q < 4; q += 2) {
        const int r = row + (q >> 1) * gap;
        auto* out = ah + operand_row(r) * stride + column(n);
        auto publish = [&](const Tile& source, __half* dst) {
          const float x = source[n][q] * gain, y = source[n][q + 1] * gain;
          const bool valid =
              !transpose && !layer
                  ? fabsf(x) <= 65504.f && fabsf(y) <= 65504.f
                  : fits_leading_plane(x) && fits_leading_plane(y);
          if (!valid) failed |= 1u << (r + transpose * kRows);
          split_pair<six>(x, y, dst, kRows * stride);
        };
        publish(input, out);
        if (gated && transpose) publish(gate, out + h);
      }
    }
    __syncthreads();
    const __half* b =
        p.split[layer] + (transpose ? slices * panel * padded : 0);
    // A warp owns both the value and gate of the same hidden channels.
    // Their pullback consumes one concatenated [dvalue, dgate] panel.
    auto project = [&](Tile& result, int col) {
      Tile part;
      // The gated cuBLAS path chains the full leading product before
      // adding lower planes. Keep that order for resident gates as well.
      auto* carry =
          gated && !transpose && padded > h ? &leading[col != 0] : nullptr;
      multiply<kRows, six, six && !gated>(
          &part, ah, b, stride, transpose ? panel : padded,
          transpose ? padded : panel, offset,
          transpose ? panel : min(h, padded - offset), col, carry);
      each([&](int n, int q, int, int) {
        result[n][q] =
            (offset ? result[n][q] : 0.f) + part[n][q] * (weight_scale / gain);
        if (carry && offset + h >= padded)
          result[n][q] += (*carry)[n][q] * (weight_scale / gain);
      });
    };
    project(acc, 0);
    if constexpr (gated) {
      if (!transpose) project(gate, h);
    }
    __syncthreads();
  };
  auto* partial = reinterpret_cast<double*>(scratch);
  auto sum_head = [&](int r, double e) {
    e += dp_gpu::warp_shfl_xor(e, volta ? 2 : 1);
    e += dp_gpu::warp_shfl_xor(e, volta ? 8 : 2);
    if ((lane & (volta ? 10 : 3)) == 0) {
      partial[r * (h / 16) + wid] = e;
    }
  };
  auto finish_head = [&]() {
    __syncthreads();
    if (threadIdx.x < kRows && first + lane < p.nodes) {
      long atom = first + lane;
      double e = p.b_head ? p.b_head[0] : 0.;
      for (int w = 0; w < h / 16; ++w) {
        e += partial[lane * (h / 16) + w];
      }
      e += atomic_bias(p.bias_atom_e, p.ntypes, p.atype[atom]);
      p.e[atom] = e;
      if (!isfinite(e)) {
        failed |= 1u << lane;
      }
    }
    __syncthreads();
  };
  __syncthreads();
  for (int l = 0; l < p.n_layer; ++l) {
    // Stream the first input in H-wide panels. A first-layer residual
    // requires a square matrix, so only it needs the original panel.
    for (int offset = 0; offset < (l ? h : p.din); offset += h) {
      if (!l) {
        each([&](int n, int q, int r, int c) {
          const long atom = first + r;
          c += offset;
          value[n][q] =
              atom < p.nodes && c < p.din ? p.x[atom * p.stride + c] : 0.f;
        });
      }
      dot(value, l, false, offset);
    }
    each([&](int n, int q, int r, int c) {
      float z = acc[n][q] + p.bias(l, first + r, c);
      if (!isfinite(z)) {
        failed |= 1u << r;
      }
      if constexpr (gated) {
        const float u = gate[n][q] + p.bias(l, first + r, c + h);
        if (!isfinite(u)) {
          failed |= 1u << r;
        }
        value[n][q] = SwiGLUPair(z, u).activation();
        if (first + r < p.nodes) {
          slope_at(l, r, c) = z;
          slope_at(l, r, c + h) = u;
        }
        return;
      }
      const auto a = activation(Act, z);
      float dt = p.scaled[l] ? p.b[l][h + c] : 1.f;
      value[n][q] = (p.residual[l] ? value[n][q] : 0.f) + dt * a.x;
      if (l + 1 < p.n_layer) {
        if (first + r < p.nodes) {
          slope_at(l, r, c) = a.y;
        }
      } else {
        last_slope[n][q] = a.y;
      }
    });
  }
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    int r = row + i * gap;
    double e = 0.;
#pragma unroll
    for (int n = 0; n < 2; ++n) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        int q = 2 * i + j;
        float w = p.w_head[column(n) + j];
        e += double(value[n][q]) * double(w);
        value[n][q] = w;
      }
    }
    sum_head(r, e);
  }
  finish_head();
  if constexpr (!Gradient) {
    if (failed) {
      dp_gpu::atomic_or(&failures, failed);
    }
    __syncthreads();
    if (threadIdx.x < kRows && first + lane < p.nodes &&
        (failures & (1u << lane))) {
      p.retry[first + lane] = 1;
    }
    return;
  }
  auto differentiate = [&](float g, int l, int n, int q, bool last) {
    const int r = row + (q >> 1) * gap, c = column(n) + (q & 1);
    if constexpr (gated) {
      const bool valid = first + r < p.nodes;
      float dv;
      SwiGLUPair(valid ? slope_at(l, r, c) : 0.f,
                 valid ? slope_at(l, r, c + h) : 0.f)
          .pullback(g, dv, gate[n][q]);
      return dv;
    } else {
      const float slope = last
                              ? last_slope[n][q]
                              : (first + r < p.nodes ? slope_at(l, r, c) : 0.f);
      return (p.scaled[l] ? g * p.b[l][h + c] : g) * slope;
    }
  };
  // Finish the energy reduction before materializing the first adjoint.
  each([&](int n, int q, int, int) {
    acc[n][q] = differentiate(value[n][q], p.n_layer - 1, n, q, true);
  });
  for (int l = p.n_layer - 1; l >= 0; --l) {
    dot(acc, l, true, 0);
    each([&](int n, int q, int r, int c) {
      float g = acc[n][q] + (p.residual[l] ? value[n][q] : 0.f);
      value[n][q] = g;
      if (l) {
        acc[n][q] = differentiate(g, l - 1, n, q, false);
      } else if (c < p.din && !isfinite(g)) {
        failed |= 1u << (r + kRows);
      }
    });
  }
  if (failed) {
    dp_gpu::atomic_or(&failures, failed);
  }
  __syncthreads();
  if (p.din > h) {
    // The last adjoint is still in shared memory. Stream the other columns
    // of W0^T, preserving x on forward failures. A later reverse failure
    // overwrites the entire gradient using the already accepted slopes.
    const int padded = pitch(p.din);
    const __half* b = p.split[0] + slices * panel * padded;
    const unsigned forward = failures & 0xffffu;
    __syncthreads();
    unsigned retry = 0;
    for (int offset = h; offset < p.din; offset += h) {
      multiply<kRows, six, six && !gated>(&acc, ah, b, stride, panel, padded, 0,
                                          panel, offset);
      each([&](int n, int q, int r, int c) {
        c += offset;
        long atom = first + r;
        if (atom < p.nodes && c < p.din && !(forward & (1u << r))) {
          float g = acc[n][q] * (weight_scale * 0x1p-13f);
          if (!isfinite(g)) {
            retry |= 1u << (r + kRows);
          }
          p.d_x[atom * p.stride + c] = float(p.d_e[atom] * g);
        }
      });
    }
    if (retry) {
      dp_gpu::atomic_or(&failures, retry);
    }
    __syncthreads();
  }
  const unsigned mask = failures, bad_rows = mask | (mask >> kRows);
  if (threadIdx.x < kRows && first + lane < p.nodes &&
      (bad_rows & (1u << lane))) {
    p.retry[first + lane + ((mask & (1u << lane)) ? 0 : p.nodes)] = 1;
  }
  each([&](int n, int q, int r, int c) {
    long atom = first + r;
    if (atom >= p.nodes) {
      return;
    }
    // Only the forward retry reads x, which aliases the output d_x.
    if (!(bad_rows & (1u << r))) {
      if (c < p.din) {
        p.d_x[atom * p.stride + c] = float(p.d_e[atom] * value[n][q]);
      }
    } else if (!(mask & (1u << r))) {
      float* out = p.saved + atom * p.n_layer * panel + c;
      if (local) {
        for (int l = 0; l < p.n_layer - !gated; ++l) {
          out[l * panel] = slope_at(l, r, c);
          if constexpr (gated) {
            out[l * panel + h] = slope_at(l, r, c + h);
          }
        }
      }
      if constexpr (!gated) {
        out[(p.n_layer - 1) * h] = last_slope[n][q];
      }
    }
  });
}

// Recompute exceptional rows with the checkpoint's FP32 contraction order.
// A double seed scales the completed unit gradient only at writeback.
template <int Act>
__device__ void repair_row(const Network& p,
                           long atom,
                           bool forward,
                           float* g) {
  constexpr bool gated = Act == kFittingSwiGLU;
  const int width = p.width, h = gated ? width / 2 : width;
  float* slopes = p.saved + atom * p.n_layer * width;
  if (forward) {
    const float* input = p.x + atom * p.stride;
    for (int l = 0; l < p.n_layer; ++l) {
      float* panel = g + (l & 1) * h;
      for (int c = threadIdx.x; c < h; c += blockDim.x) {
        auto affine = [&](int j) {
          const float z = dot_fp32(input, p.w[l] + j, l ? h : p.din, width);
          return z + p.bias(l, atom, j);
        };
        const float z = affine(c);
        if constexpr (gated) {
          const float gate = affine(c + h);
          slopes[l * width + c] = z;
          slopes[l * width + c + h] = gate;
          panel[c] = SwiGLUPair(z, gate).activation();
        } else {
          const auto a = activation(Act, z);
          slopes[l * h + c] = a.y;
          float dt = p.scaled[l] ? p.b[l][h + c] : 1.f;
          panel[c] = (p.residual[l] ? input[c] : 0.f) + dt * a.x;
        }
      }
      __syncthreads();
      input = panel;
    }
    if (threadIdx.x == 0) {
      double e = p.b_head ? p.b_head[0] : 0.;
      for (int k = 0; k < h; ++k) {
        e += double(input[k]) * p.w_head[k];
      }
      p.e[atom] = e + atomic_bias(p.bias_atom_e, p.ntypes, p.atype[atom]);
    }
    __syncthreads();
  }
  if (!p.d_x) {
    return;
  }
  const double seed = p.d_e[atom];
  if (seed == 0.) {
    for (int j = threadIdx.x; j < p.din; j += blockDim.x) {
      p.d_x[atom * p.stride + j] = 0.f;
    }
    return;
  }
  float* adjoint = g + h;
  for (int c = threadIdx.x; c < h; c += blockDim.x) {
    g[c] = p.w_head[c];
  }
  for (int l = p.n_layer - 1; l >= 0; --l) {
    for (int c = threadIdx.x; c < h; c += blockDim.x) {
      if constexpr (gated) {
        SwiGLUPair(slopes[l * width + c], slopes[l * width + c + h])
            .pullback(g[c], adjoint[c], adjoint[c + h]);
      } else {
        const float a = p.scaled[l] ? g[c] * p.b[l][h + c] : g[c];
        adjoint[c] = a * slopes[l * h + c];
      }
    }
    __syncthreads();
    for (int j = threadIdx.x; j < (l ? h : p.din); j += blockDim.x) {
      float sum = dot_fp32(adjoint, p.w[l] + j * width, width, 1);
      if (p.residual[l]) {
        sum += g[j];
      }
      if (l) {
        g[j] = sum;
      } else {
        p.d_x[atom * p.stride + j] = static_cast<float>(seed * sum);
      }
    }
    __syncthreads();
  }
}

template <int Act>
__global__ void retry_rows(Network p) {
  __shared__ float local[2 * kPanel];
  auto* panel =
      p.workspace ? p.workspace + long(blockIdx.x) * 2 * p.width : local;
  const unsigned lane = threadIdx.x % 32;
  for (long base = 32L * blockIdx.x; base < p.nodes; base += 32L * gridDim.x) {
    const long atom = base + lane;
    const bool bad =
        atom < p.nodes && (p.retry[atom] | p.retry[p.nodes + atom]);
    unsigned hits = __ballot_sync(0xffffffffu, bad);
    for (; hits; hits &= hits - 1) {
      const long row = base + __ffs(hits) - 1;
      repair_row<Act>(p, row, p.retry[row], panel);
    }
  }
}

template <bool Six>
__global__ void slab_inputs(Network p, __half* lhs) {
  const int r = blockIdx.x, d = pitch(p.din);
  for (int k = threadIdx.x; k < d; k += blockDim.x) {
    const float x = k < p.din ? p.x[r * p.stride + k] * 0x1p8f : 0.f;
    split<Six>(x, lhs + r * d * planes(Six ? 6 : 3) + k, d, true);
  }
}

// Finish the product and prepare the next one. One CTA handles one row,
// even when the result of the GEMM spans several column tiles. Only a
// residual connection requires a separate copy of the unsplit value.
template <int Products, bool Reverse, bool Gated>
__global__ void __launch_bounds__(512, 2) slab_layer(
    Network p, int l, int act, const float* product, float* last, __half* lhs) {
  constexpr int n = planes(Products);
  const int row = blockIdx.x, width = p.width, h = Gated ? width / 2 : width;
  const int out = Reverse && !l ? p.din : h;
  const int ld = !Reverse ? width : (!l ? pitch(out) : out);
  const bool head = !Reverse && l + 1 == p.n_layer;
  auto* forward = p.retry;
  auto* backward = forward + p.nodes;
  double sum = 0.;
  bool bad = false;
  auto affine = [&](int j) {
    float z = product[row * ld + j] * 0x1p-8f;
    z += p.bias(l, row, j);
    bad |= !isfinite(z);
    return z;
  };
  auto publish = [&](float x, int j, int stride) {
    split<Products == 6>(x * (Reverse || head ? 0x1p13f : 0x1p8f),
                         lhs + row * stride * n + j, stride);
  };
  for (int c = threadIdx.x; c < out; c += blockDim.x) {
    const int s = row * h + c;
    float skip = 0.f;
    if (!Gated && p.residual[l]) {
      if constexpr (Reverse) {
        skip = l + 1 == p.n_layer ? p.w_head[c] : last[s];
      } else {
        skip = l ? last[s] : p.x[row * p.stride + c];
      }
    }
    float x, slope, value, gate;
    if constexpr (!Reverse) {
      const long index = (long(row) * p.n_layer + l) * width + c;
      if constexpr (Gated) {
        value = p.saved[index] = affine(c);
        gate = p.saved[index + h] = affine(c + h);
        x = SwiGLUPair(value, gate).activation();
      } else {
        const auto a = activation(act, affine(c));
        slope = p.saved[index] = a.y;
        x = skip + a.x * (p.scaled[l] ? p.b[l][h + c] : 1.f);
      }
      if (head) {
        sum += double(x) * p.w_head[c];
        if (!p.d_x) {
          continue;
        }
        x = p.w_head[c];
      } else if (!Gated && p.residual[l + 1]) {
        last[s] = x;
      }
    } else {
      x = product[row * ld + c] * 0x1p-13f + skip;
      if (!l) {
        bad |= !isfinite(x);
        // The descriptor aliases d_x and must survive a forward retry.
        if (!forward[row]) {
          p.d_x[row * p.stride + c] = float(x * p.d_e[row]);
        }
        continue;
      }
      const float* saved =
          p.saved + (long(row) * p.n_layer + l - 1) * width + c;
      if constexpr (Gated) {
        value = saved[0];
        gate = saved[h];
      } else {
        if (p.residual[l - 1]) {
          last[s] = x;
        }
        slope = saved[0];
      }
    }
    if (Reverse || head) {
      if constexpr (Gated) {
        // The reverse product consumes both branches in [value, gate] order.
        float dv, dg;
        SwiGLUPair(value, gate).pullback(x, dv, dg);
        publish(dg, c + h, width);
        x = dv;
      } else {
        const int t = Reverse ? l - 1 : l;
        if (p.scaled[t]) {
          x *= p.b[t][h + c];
        }
        x *= slope;
      }
    }
    publish(x, c, Reverse || head ? width : h);
  }
  if (head) {
    __shared__ double partial[8];
    bad |= !row_energy(p, row, sum, partial, blockDim.x / 32);
  }
  if (bad) {
    dp_gpu::atomic_or((Reverse ? backward : forward) + row, 1u);
  }
}

template <int Products, bool Gated>
void run_blas(Network p, cudaStream_t stream, int act) {
  constexpr int n = planes(Products);
  const int h = p.width, ld = std::max(h, pitch(p.din)), m = p.nodes;
  const int hidden = Gated ? h / 2 : h;
  const float alpha = Gated ? 0x1p-8f : 1.f;
  float* y = p.workspace;
  float* prev = y + m * ld;
  auto* lhs = reinterpret_cast<__half*>(prev + m * h);
  auto handle = at::cuda::getCurrentCUDABlasHandle();
  slab_inputs<n == 3><<<m, 256, 0, stream>>>(p, lhs);
  const int steps = p.d_x ? 2 * p.n_layer : p.n_layer;
  for (int step = 0; step < steps; ++step) {
    const bool reverse = step >= p.n_layer;
    const int l = reverse ? 2 * p.n_layer - 1 - step : step;
    const int d = l ? hidden : pitch(p.din);
    const int k = reverse ? h : d, cols = reverse ? d : h;
    const auto* w = p.split[l] + (reverse ? n * h * d : 0);
    // Horner evaluation from low to high significance. cuBLAS tiles
    // the columns and applies the previous coefficient through beta.
    for (int s = n; s > 0; --s) {
      // Unlike the resident MMA, cuBLAS does not separate leading
      // fragments. Limit rounding drift in the high-gain tanh residuals.
      const int tile = !reverse && act == kFittingTanh && s == 1 ? 128 : k * s;
      float beta = s == n ? 0.f : 0x1p-11f;
      for (int i = 0; i < k * s; i += tile) {
        TORCH_CUDABLAS_CHECK(cublasGemmEx(
            handle, CUBLAS_OP_N, CUBLAS_OP_N, cols, m,
            std::min(tile, k * s - i), &alpha, w + ((n - s) * k + i) * cols,
            CUDA_R_16F, cols, lhs + i, CUDA_R_16F, k * n, &beta, y, CUDA_R_32F,
            cols, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        beta = 1.f;  // Scale the previous coefficient only once.
      }
    }
    const int threads = std::min(256, (cols + 31) / 32 * 32);
    auto kernel = reverse ? slab_layer<Products, true, Gated>
                          : slab_layer<Products, false, Gated>;
    kernel<<<m, threads, 0, stream>>>(p, l, act, y, prev, lhs);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace fitting_mma
