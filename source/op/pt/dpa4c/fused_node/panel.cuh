// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "../../fitting/fitting_products.cuh"
#include "../graph_compress_kernel.cuh"
#include "readout.cuh"

namespace dpa4c_fs {

// A warp owns 16 columns. The first sheet successively holds the descriptor,
// the activation slopes, and the input cotangents. Each slope is consumed by
// the same lane that produced it, so the sheets need no inter-row padding.
using fitting_mma::kTile;
__host__ __device__ constexpr int slope_span(int columns,
                                             int layers,
                                             int products) {
  // The third plane shares a sheet with the first derivative, held by
  // its producing lane until the reverse pass.
  const int slopes = (layers - 1 - (products == 6)) * columns;
  return slopes > columns + 4 ? slopes : columns + 4;
}

template <class P>
__host__ __device__ constexpr size_t workspace(int rows,
                                               int columns,
                                               int products) {
  const size_t operands = rows * fitting_mma::operand_stride(columns) *
                          fitting_mma::planes(products) * sizeof(__half);
  if constexpr (subwarp_projection<P>) {
    const int groups = 2 * columns / P::NodeWidth;
    const size_t projection =
        (rows < groups ? rows : groups) * sizeof(ProjectionRow<P>);
    return operands > projection ? operands : projection;
  }
  return operands;
}

template <int BM, int Products, class P>
struct PanelRetry;

template <class P,
          int BM,
          int Products,
          int Warps = 0,
          bool Retry = false,
          int Depth = 0>
__device__ __forceinline__ void fitting_network(
    int N,
    const long* __restrict__ atype,
    const float* __restrict__ state_in,
    const ModelParams& mp,
    double* __restrict__ atom_energy,
    float* __restrict__ gradient,
    const double* __restrict__ seed,
    int row0,
    unsigned selected) {
  constexpr int M = BM / kTile;
  constexpr bool TensorMath = Products != 0;
  constexpr bool Original = !TensorMath;
  constexpr bool Check = !Retry;
  constexpr bool VoltaMath = TensorMath && DP_GPU_MMA_M8N8K4;
  constexpr int desc = P::OutputType;
  constexpr int Inputs = Original ? P::OutputWidth : desc;
  constexpr bool Groups = subwarp_projection<P>;
  const int width = Warps ? Warps * kTile : blockDim.x / 2;
  const int H = Warps ? width : mp.width;
  constexpr bool Uniform = Depth != 0;
  constexpr int Unroll = Uniform ? Depth : 1;
  const int activation = Uniform ? kFittingSilu : mp.act;
  const int L = Uniform ? Depth : mp.layers,
            HStride = fitting_mma::operand_stride(width);
  // A projection group can publish its own first operand when the unused
  // slope sheets hold both the descriptor and all of its split planes.
  constexpr int first_pitch =
      fitting_mma::operand_stride(fitting_mma::pitch(desc));
  constexpr bool register_slope = Products == 6;
  constexpr bool adjacent = Groups && Warps * kTile >= first_pitch - 4 &&
                            (Depth - 2 - register_slope) * Warps * kTile >=
                                first_pitch * fitting_mma::planes(Products) / 2;
  const int FStride = adjacent ? first_pitch - 4 : width + 4;
  const int InputStride = Original ? max(width, Inputs) + 4 : FStride;
  double* energy = !Retry && mp.bad_force ? nullptr : atom_energy;
  using Tile = float[M][2][4];
  extern __shared__ __align__(32) char storage[];
  auto* panel = reinterpret_cast<float*>(storage);
  auto* scratch = panel + BM * slope_span(width, L, Products);
  auto* ah = reinterpret_cast<__half*>(scratch);
  auto* first_data = reinterpret_cast<__half*>(panel + BM * width);
  Tile first_slope;
  auto slope = [&](int layer, int fragment) -> float& {
    if constexpr (register_slope) {
      if (!layer) {
        return first_slope[fragment / 8][(fragment / 4) % 2][fragment % 4];
      }
      --layer;
    }
    return panel[(layer * BM + 2 * fragment) * width + threadIdx.x];
  };
  const int tid = threadIdx.x, wid = tid / 32, lane = tid & 31;
  const int row = fitting_mma::fragment_row<VoltaMath>(lane);
  constexpr int gap = fitting_mma::fragment_gap<VoltaMath>();
  auto column = [&](int n) {
    return fitting_mma::fragment_column<VoltaMath>(lane, wid, n);
  };
  auto each = [&](auto visit) {
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
      for (int n = 0; n < 2; ++n)
#pragma unroll
        for (int q = 0; q < 4; ++q)
          visit(m, n, q, m * 16 + row + (q >> 1) * gap, column(n) + (q & 1));
  };
  __shared__ unsigned retry[2];
  // The type table can be refreshed between CUDA graph replays.
  auto checked_type = [&](int atom) {
    const long type = atype[atom];
    if (type < 0 || type >= mp.ntypes) {
      __trap();
    }
    return type;
  };
  // A full retry and general angular profiles reuse the ordinary readout.
  // Each subwarp keeps its probes alive across the fitting pass.
  auto readout = [&](auto reverse) {
    constexpr bool Backward = decltype(reverse)::value;
    constexpr bool General = !Groups || Original;
    const int stride = Backward ? FStride : InputStride;
    constexpr int Lanes = General && !Backward ? P::Threads : P::NodeWidth;
    const int slot = threadIdx.x / Lanes, lane = threadIdx.x % Lanes;
    for (int r = slot; r < BM; r += 2 * width / Lanes) {
      const int atom = row0 + r;
      float* row = panel + r * stride;
      if (!Uniform && atom >= N) {
        if constexpr (!Backward) {
          for (int k = lane; k < Inputs; k += Lanes) {
            row[k] = 0.f;
          }
        }
        continue;
      }
      if (Backward && !(selected & (1u << r))) {
        continue;
      }
      const auto* input = state_in + static_cast<long>(atom) * P::StateStride;
      bool finite = true;
      if constexpr (General) {
        // Rebase to one atom. This lets the ordinary readout use a padded row.
        auto* storage = panel + BM * stride;
        deepmd_dpa4c::Arguments a;
        a.readout_gain = Original ? nullptr : mp.gain;
        a.readout_matrices = mp.alignment;
        a.vector_probe = mp.vector_probe;
        a.tensor_probe = mp.tensor_probe;
        a.output_inv_std = mp.output_inv_std;
        if constexpr (P::HighCount) {
          a.coupling_count = mp.coupling_count;
          a.coupling_meta = mp.coupling_meta;
          a.coupling_entry = mp.coupling_entry;
          a.coupling_value = mp.coupling_value;
        }
        a.state = input;
        if constexpr (Backward) {
          a.descriptor_gradient = row;
          a.paired_adjoint = mp.paired_adjoint != nullptr;
          a.moment_gradient =
              gradient + static_cast<long>(atom) * P::StateStride;
          auto* rows =
              reinterpret_cast<deepmd_dpa4c::ReadoutAdjoint<P>*>(storage);
          finite = deepmd_dpa4c::readout_backward<P::C0, P::Degree, 0, 0>(
              a, 0, rows[slot], static_cast<float>(seed[atom]));
        } else {
          a.output_mean = mp.mean;
          a.type_embedding = mp.embedding;
          if constexpr (Original) {
            checked_type(atom);
          }
          a.atype = atype + atom;
          a.divisors = mp.divisors + static_cast<long>(atom) * 2;
          a.descriptor = row;
          auto* rows = reinterpret_cast<deepmd_dpa4c::ReadoutRow<P>*>(storage);
          deepmd_dpa4c::readout_forward<P::C0, P::Degree, 0>(a, 0, input,
                                                             rows[slot]);
          dp_gpu::sync_group(deepmd_dpa4c::kWarpMask);
        }
      } else {
        auto* projections = reinterpret_cast<ProjectionRow<P>*>(scratch);
        auto* saved =
            reinterpret_cast<Probes*>(reinterpret_cast<char*>(scratch) +
                                      workspace<P>(BM, width, Products));
        const unsigned mask = deepmd_dpa4c::subwarp_mask<Lanes>(
            threadIdx.x & (P::Threads - Lanes));
        Projection<P> group{lane,     mask, atom, input, mp, projections[slot],
                            saved[r], row};
        if constexpr (Backward) {
          finite = group.template backward<Check>(
              gradient, static_cast<float>(seed[atom]));
        } else {
          group.forward();
        }
      }
      if (Check && Backward && !finite) {
        dp_gpu::atomic_or(retry + 1, 1u << r);
      }
    }
  };
  readout(std::false_type{});
  if (Check && tid < 2) {
    retry[tid] = 0;
  }
  if (Check && !energy) {
    // The scalar readout used to reject invalid output weights and biases.
    // Check only active types and leave the gradient-only path intact.
    if ((row0 == 0 && tid < H && !isfinite(__ldg(mp.w_head + tid))) ||
        (row0 == 0 && tid == 0 && mp.b_head && !isfinite(*mp.b_head)) ||
        (tid < BM && (Uniform || row0 + tid < N) &&
         !isfinite(mp.atom_bias[checked_type(row0 + tid)]) &&
         seed[row0 + tid] != 0.0)) {
      atomicExch(mp.bad_force, 1);
    }
  }
  if constexpr (!adjacent) {
    __syncthreads();
  }
  Tile acc, residual;
  unsigned forward = 0, reverse = 0;
  // Publish each mask at the existing operand barrier.
  auto publish = [&](bool transpose) {
    unsigned& failures = transpose ? reverse : forward;
    if (Check && failures) {
      dp_gpu::atomic_or(retry + int(transpose), failures);
      failures = 0;
    }
  };
  auto flag = [](bool condition, int r) { return unsigned(condition) << r; };
  auto pullback = [&](float g, float dt, float deriv, int r) {
    const float a = g * dt;
    const float value = a * deriv;
    if constexpr (Check) {
      // This cotangent is the next reverse operand. Test its scaled
      // leading plane once, including products that rounded to zero.
      const float magnitude = fabsf(value);
      const bool valid =
          magnitude <= 65504.f * 0x1p-10f &&
          (magnitude > fitting_mma::kHalfZeroBoundary * 0x1p-10f || g == 0.f ||
           dt == 0.f || deriv == 0.f);
      reverse |= flag(!valid, r);
    }
    return value;
  };
  auto split_pair = [&](float x, float y, int r, int c, bool first,
                        bool transpose) {
    const float gain = transpose ? 0x1p10f : 0x1p8f;
    x *= gain;
    y *= gain;
    if (Check && !transpose) {
      const bool valid = fitting_mma::fits_operand<Products == 6>(x, first) &&
                         fitting_mma::fits_operand<Products == 6>(y, first);
      forward |= flag(!valid, r);
    }
    const int stride = adjacent && first ? first_pitch : HStride;
    const int offset = fitting_mma::operand_row(r) * stride + c;
    auto* base = adjacent && first ? first_data : ah;
    fitting_mma::split_pair<Products == 6>(x, y, base + offset, BM * stride);
  };
  auto store_input = [&](const Tile& input, bool transpose,
                         bool first = false) {
#pragma unroll
    for (int m = 0; m < M; ++m) {
#pragma unroll
      for (int n = 0; n < 2; ++n) {
        int c = column(n);
        if (first && c >= fitting_mma::pitch(desc)) {
          continue;
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          int r = m * 16 + row + i * gap;
          float x = input[m][n][2 * i], y = input[m][n][2 * i + 1];
          if (TensorMath && !(Retry && transpose)) {
            // A power-of-two change of exponent protects small invariant
            // channels from the limited exponent range of the FP16 planes.
            split_pair(x, y, r, c, first, transpose);
          } else {
            float* dst = scratch + r * FStride + c;
            dst[0] = x;
            dst[1] = y;
          }
        }
      }
    }
    publish(transpose);
    __syncthreads();
  };
  auto matmul = [&](int layer, bool transpose) {
    int din = layer ? H : Inputs;
    if (TensorMath && !(Retry && transpose)) {
      int padded = fitting_mma::pitch(din);
      constexpr int planes = fitting_mma::planes(Products);
      const int previous =
          layer ? fitting_mma::pitch(desc) + (layer - 1) * H : 0;
      const __half* w = static_cast<const __half*>(mp.packed) +
                        2 * planes * H * previous +
                        (transpose ? planes * padded * H : 0);
      const bool initial = adjacent && !layer && !transpose;
      auto* operand = initial ? first_data : ah;
      const int stride = initial ? first_pitch : HStride;
      if constexpr (BM > dp_gpu::kSixProductRows && Products == 6) {
#pragma unroll
        for (int m = 0; m < 2; ++m)
          fitting_mma::multiply<16, true>(acc + m, operand + m * 16 * stride, w,
                                          stride, transpose ? H : padded,
                                          transpose ? padded : H, BM);
      } else {
        fitting_mma::multiply<BM, Products == 6, Groups && Products == 3,
                              Warps * kTile, !Groups || Products == 6>(
            acc, operand, w, stride, transpose ? H : padded,
            transpose ? padded : H);
      }
      const float scale = transpose ? 0x1p-10f : 0x1p-8f;
      each([&](int m, int n, int q, int, int) { acc[m][n][q] *= scale; });
    } else {
      const float* weight =
          Original && !layer ? mp.unscaled_weight : mp.w[layer];
      const bool initial = !layer && !transpose;
      const float* x = initial ? panel : scratch;
      const int ld = initial ? InputStride : FStride;
      each([&](int m, int n, int q, int r, int c) {
        const int output = transpose ? din : H;
        acc[m][n][q] = c >= output
                           ? 0.f
                           : fitting_mma::dot_fp32(
                                 x + r * ld, weight + (transpose ? c * H : c),
                                 transpose ? H : din, transpose ? 1 : H);
      });
    }
    // The last transpose writes into the old slope sheet. Its scratch
    // remains untouched until the barrier before the readout pullback.
    if ((!adjacent && !transpose) || layer) {
      __syncthreads();
    }
  };
  if constexpr (adjacent) {
    constexpr int lanes = P::NodeWidth;
    const int group = tid / lanes, part = tid % lanes;
    for (int r = group; r < BM; r += 2 * width / lanes) {
      dp_gpu::sync_group(deepmd_dpa4c::subwarp_mask<lanes>(lane - part));
#pragma unroll
      for (int c = 2 * part; c < fitting_mma::pitch(desc); c += 2 * lanes) {
        const auto* src = panel + r * InputStride + c;
        split_pair(c < desc ? src[0] : 0.f, c + 1 < desc ? src[1] : 0.f, r, c,
                   true, false);
      }
    }
    __syncthreads();
    publish(false);
  } else if constexpr (TensorMath) {
    Tile input;
    each([&](int m, int n, int q, int r, int c) {
      input[m][n][q] = c < desc ? panel[r * FStride + c] : 0.f;
    });
    store_input(input, false, true);
  }
  const int stripes = H / 16;
#pragma unroll Unroll
  for (int layer = 0; layer < L; ++layer) {
    matmul(layer, false);
    const float* bias = Original && !layer ? mp.unscaled_bias : mp.b[layer];
    const float* dt = Uniform ? nullptr : mp.dt[layer];
    const bool skip = layer && (Uniform || mp.residual[layer]);
#pragma unroll
    for (int m = 0; m < M; ++m) {
#pragma unroll
      for (int n = 0; n < 2; ++n) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          int c = column(n) + (q & 1), r = m * 16 + row + (q >> 1) * gap;
          // Fixed warp grids exactly cover H. Dynamic grids may also
          // carry columns reserved for a wider descriptor.
          if (!Warps && c >= H) {
            residual[m][n][q] = acc[m][n][q] = 0.f;
            continue;
          }
          const long type = !Original && layer == 0 && (Uniform || row0 + r < N)
                                ? checked_type(row0 + r)
                                : 0;
          float z = acc[m][n][q] +
                    (Uniform || bias ? __ldg(bias + type * H + c) : 0.f);
          // The final SiLU derivative can hide a nonfinite preactivation
          // when a force-only evaluation skips the energy head.
          if (Check &&
              (activation != kFittingSilu || (!energy && layer + 1 == L))) {
            forward |= flag(!isfinite(z), r);
          }
          const auto a = fitting_mma::activation(activation, z);
          const float scale = dt ? __ldg(dt + c) : 1.f;
          const int fragment = 8 * m + 4 * n + q;
          // Each lane can use the next slope slot for its residual
          // until the next activation supplies the corresponding slope.
          if (Uniform && layer && layer + 1 < L) {
            residual[m][n][q] = slope(layer, fragment);
          }
          // Round the activation before adding the skip, identically when
          // replaying the split forward in the adjoint-only recovery kernel.
          // An input-only VJP needs just the last activation's slope.
          // Preserve the finite-value check for learned residual scales.
          if (layer + 1 < L || energy || dt) {
            residual[m][n][q] =
                skip ? fmaf(a.x, scale, residual[m][n][q]) : a.x * scale;
          }
          if (layer == L - 1) {
            if (Check && !energy && dt) {
              forward |= flag(!isfinite(residual[m][n][q]), r);
            }
            acc[m][n][q] = pullback(__ldg(mp.w_head + c), scale, a.y, r);
          } else if (Uniform || row0 + r < N) {
            slope(layer, fragment) = a.y;
          }
        }
      }
    }
    if (layer + 1 < L) {
      store_input(residual, false);
      // Only this barrier retires all readers of the first operand.
      if (Uniform && layer + 2 < L) {
        each([&](int m, int n, int q, int, int) {
          slope(layer + 1, 8 * m + 4 * n + q) = residual[m][n][q];
        });
      }
    }
  }
  publish(false);
  // Head partials fit in the operand tile, dead until the first reverse dot.
  if (energy) {
    double* partial = reinterpret_cast<double*>(scratch);
#pragma unroll
    for (int m = 0; m < M; ++m) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        if (wid >= stripes) {
          continue;
        }
        double e = 0.;
#pragma unroll
        for (int n = 0; n < 2; ++n) {
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            e += double(residual[m][n][2 * i + j]) *
                 double(__ldg(mp.w_head + column(n) + j));
          }
        }
        fitting_mma::store_head<VoltaMath>(partial, m * 16 + row + i * gap,
                                           stripes, lane, wid, e);
      }
    }
    __syncthreads();
    if (tid < BM && (Uniform || row0 + tid < N) && (selected & (1u << tid))) {
      double e = 0.;
      for (int w = 0; w < stripes; ++w) {
        e += partial[tid * stripes + w];
      }
      e += (mp.b_head ? double(__ldg(mp.b_head)) : 0.0) +
           mp.atom_bias[checked_type(row0 + tid)];
      energy[row0 + tid] = e;
      if (Check && !isfinite(e)) {
        dp_gpu::atomic_or(retry, 1u << tid);
      }
      if (Original && mp.bad_force && seed[row0 + tid] != 0.0 && !isfinite(e)) {
        atomicExch(mp.bad_force, 1);
      }
    }
    __syncthreads();
  }
#pragma unroll Unroll
  for (int layer = L - 1; layer >= 0; --layer) {
    store_input(acc, true);
    matmul(layer, true);
    each([&](int m, int n, int q, int r, int c) {
      float g = acc[m][n][q];
      if (layer > 0) {
        if ((!Warps && c >= H) || (!Uniform && row0 + r >= N)) {
          acc[m][n][q] = 0.f;
          return;
        }
        if (Uniform || mp.residual[layer]) {
          g += layer == L - 1 ? __ldg(mp.w_head + c) : residual[m][n][q];
        }
        residual[m][n][q] = g;
        const float* dt = Uniform ? nullptr : mp.dt[layer - 1];
        const float deriv = slope(layer - 1, 8 * m + 4 * n + q);
        acc[m][n][q] = pullback(g, dt ? __ldg(dt + c) : 1.f, deriv, r);
      } else if (c < Inputs) {
        // A projected coordinate can enter several tensor contractions.
        // Apply its diagonal gain once, while the producer owns it.
        if constexpr (Groups && !Original) {
          g *= __ldg(mp.gain + c);
        }
        panel[r * FStride + c] = g;
        if constexpr (Check) {
          reverse |= flag(!isfinite(g), r);
        }
      }
    });
  }
  publish(true);
  __syncthreads();
  readout(std::true_type{});
  if constexpr (Check) {
    __syncthreads();
    // Every block owns its input state until both recovery paths finish.
    const unsigned valid = ~0u >> (32 - (Uniform ? BM : min(BM, N - row0)));
    const unsigned f = retry[0] & valid, b = retry[1] & valid & ~f;
    if (f | b) {
      PanelRetry<BM, Products, P>::run(N, atype, state_in, mp, atom_energy,
                                       gradient, seed, row0, f, b);
    }
  }
}

template <int BM, int Products, class P>
struct PanelRetry {
  // Replay only rejected rows. A reverse-only retry reconstructs the accepted
  // split forward slopes and never republishes energy.
  static __device__ __noinline__ void run(int n,
                                          const long* types,
                                          const float* state,
                                          const ModelParams& mp,
                                          double* atom,
                                          float* gradient,
                                          const double* seed,
                                          int row,
                                          unsigned fwd,
                                          unsigned rev) {
    if (fwd) {
      fitting_network<P, BM, 0, 0, true>(n, types, state, mp, atom, gradient,
                                         seed, row, fwd);
      __syncthreads();
    }
    if (rev) {
      fitting_network<P, BM, Products, 0, true>(n, types, state, mp, nullptr,
                                                gradient, seed, row, rev);
    }
  }
};

// The same warp budget used by descriptor scans bounds the register file.
// Unknown-width grids leave register allocation to the compiler.
template <class P, int BM, int Warps, int Products>
constexpr int resident_blocks() {
  if constexpr (Warps) {
    constexpr int budget =
        deepmd_dpa4c::edge_resident_blocks<P::C0, P::Degree, false, 0, true>();
    constexpr int blocks =
        2 * budget / (Warps * (BM / kTile) * fitting_mma::planes(Products));
    // The planner requires at least two simultaneous panels.
    return blocks < 2 ? 2 : blocks;
  }
  return 1;
}

template <class P, int BM, int Products, int Warps = 0, int Depth = 0>
__global__ void __launch_bounds__(Warps ? Warps* deepmd_dpa4c::kWarpSize
                                        : 2 * fitting_mma::kPanel,
                                  resident_blocks<P, BM, Warps, Products>())
    fused_readout_fitting_vjp(int n,
                              const long* types,
                              const float* state,
                              const __grid_constant__ ModelParams mp,
                              double* atom,
                              float* gradient,
                              const double* seed) {
  fitting_network<P, BM, Products, Warps, false, Depth>(
      n, types, state, mp, atom, gradient, seed, blockIdx.x * BM, ~0u);
}
}  // namespace dpa4c_fs
