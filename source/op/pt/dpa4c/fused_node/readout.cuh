// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
#include "../paired_adjoint.cuh"
#include "../readout_math.cuh"
#include "launch.h"

namespace dpa4c_fs {

// A lane owns one Cartesian vector or traceless tensor component. The
// eight lanes also partition the pairs of projected vectors and tensors.
// Higher-degree couplings and rectangular bases use the ordinary readout.
template <class P>
constexpr bool subwarp_projection =
    P::HighCount == 0 && P::SpinMomentWidth == 0 && P::C1 == P::C2 &&
    P::NodeWidth == 3 + 5 && P::K1 * P::K2 == P::NodeWidth;
using deepmd_dpa4c::kBis222Scale;
using deepmd_dpa4c::kInvSqrtFive;
using deepmd_dpa4c::kInvSqrtSix;
using deepmd_dpa4c::kInvSqrtTwo;
using deepmd_dpa4c::kSqrtThree;
using deepmd_dpa4c::kSqrtTwo;
using deepmd_dpa4c::Matrix3;
using deepmd_dpa4c::packed_to_stf;

// The checkpoint starts its dot with a multiply, preserving signed zero.
__device__ __forceinline__ void project_vector(const Matrix3& m,
                                               const float (&x)[3],
                                               float (&y)[3]) {
#pragma unroll
  for (int r = 0; r < 3; ++r) {
    const auto& a = m.value[r];
    y[r] = fmaf(a[2], x[2], fmaf(a[1], x[1], a[0] * x[0]));
  }
}

// The forward projection is also an input to the readout pullback.
struct alignas(16) Probes {
  float u[3][4];
  Matrix3 tensor[2];
  float v[8][3];
};

// The odd stride separates moment reads in adjacent groups.
template <class P>
struct ProjectionRow {
  float state[P::MomentWidth], adjoint[P::StateWidth], du[3][4], dt[5][2],
      padding;
};

// On the traceless subspace tr(A^2 B) = adj(A):B. Six cofactors cover
// all four independent cubic traces, including tr(A^3) = 3 det(A).
__device__ __forceinline__ float cubic_trace(const Matrix3& left,
                                             const Matrix3& right) {
  const auto& a = left.value;
  const auto& b = right.value;
  const float xx = fmaf(a[1][1], a[2][2], -a[1][2] * a[1][2]);
  const float yy = fmaf(a[2][2], a[0][0], -a[0][2] * a[0][2]);
  const float zz = fmaf(a[0][0], a[1][1], -a[0][1] * a[0][1]);
  const float xy = fmaf(a[0][2], a[1][2], -a[2][2] * a[0][1]);
  const float xz = fmaf(a[0][1], a[1][2], -a[1][1] * a[0][2]);
  const float yz = fmaf(a[0][1], a[0][2], -a[0][0] * a[1][2]);
  const float diag = fmaf(xx, b[0][0], fmaf(yy, b[1][1], zz * b[2][2]));
  const float side = fmaf(xy, b[0][1], fmaf(xz, b[0][2], yz * b[1][2]));
  return fmaf(2.f, side, diag);
}

template <class P, bool Folded = true>
struct Projection {
  static_assert(subwarp_projection<P>);

  __device__ __forceinline__ int gram_index(int a, int b) const {
    return static_cast<int>(deepmd_dpa4c::gram_pair_position(a, b, P::C1));
  }
  int lane;
  unsigned mask;
  long atom;
  const float* state;
  const ModelParams& mp;
  ProjectionRow<P>& s;
  Probes& probes;
  float* desc;

  __device__ __forceinline__ const float* alignment(bool tensor) const {
    return mp.alignment + (tensor ? 2 : 0) * P::C1 * P::C1;
  }

  __device__ __forceinline__ const float* probes_for(bool tensor) const {
    return Folded ? (tensor ? mp.tensor_probe : mp.vector_probe)
                  : alignment(tensor) + 4 * P::C1 * P::C1;
  }

  __device__ __forceinline__ void project_moments() {
    // Tensor rows use the storage reserved for their later cotangents.
    const bool tensor = lane >= 3;
    const float* weights = probes_for(tensor);
    float aligned[4] = {}, u[4] = {};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float x = __ldg(state + P::VectorOffset + P::C1 * lane + k);
      if constexpr (Folded) {
        aligned[k] = x;
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          aligned[j] =
              fmaf(x, __ldg(alignment(tensor) + 4 * k + j), aligned[j]);
        }
      }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float x = aligned[k];
      s.state[P::VectorOffset + P::C1 * lane + k] = x;
      if (weights) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (j < 2 || !tensor) {
            const int stride = tensor && Folded ? 2 : 4;
            u[j] = fmaf(x, __ldg(weights + stride * k + j), u[j]);
          }
        }
      } else {
        u[k] = x;
      }
    }
    float* target = tensor ? s.dt[lane - 3] : probes.u[lane];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (j < 2 || !tensor) {
        target[j] = u[j];
      }
    }
    dp_gpu::sync_group(mask);
    const int t = lane >> 2, c = lane & 3;
    float w[5];
#pragma unroll
    for (int d = 0; d < 5; ++d) {
      w[d] = s.dt[d][t];
    }
    Matrix3 m = packed_to_stf(w);
    if (!c) {
      probes.tensor[t] = m;
    }
    float x[3] = {probes.u[0][c], probes.u[1][c], probes.u[2][c]};
    project_vector(m, x, probes.v[lane]);
    dp_gpu::sync_group(mask);
  }

  __device__ __forceinline__ void forward(long type = 0) {
    auto emit = [&](int k, float raw) {
      if constexpr (!Folded) {
        raw -= __ldg(mp.mean + k);
      }
      desc[k] = raw * __ldg(mp.gain + k);
    };
#pragma unroll
    for (int k = lane; k < P::C0; k += P::NodeWidth) {
      emit(k, __ldg(state + k));
      if constexpr (!Folded) {
        emit(P::OutputType + k, __ldg(mp.embedding + type * P::C0 + k));
      }
    }
    if (lane < 2 && mp.divisors) {
      const auto value = mp.divisors[2 * atom + lane];
      desc[P::OutputDivisor + lane] =
          Folded ? value * __ldg(mp.gain + P::OutputDivisor + lane) : value;
    }
    project_moments();
    const float* v = probes.v[lane];
    emit(P::OutputQuartic + lane, v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    // Visit the ten unordered pairs in three rounds, keeping each
    // 112 contraction oriented from the smaller index to the larger.
    const int t = lane >> 2, col = lane & 3;
#pragma unroll
    for (int gap = 0; gap <= 2; ++gap) {
      if (gap < 2 || col < 2) {
        const int other = (col + gap) & 3;
        const int i = min(col, other), c = max(col, other);
        const int p = gram_index(i, c);
        const float scale = i == c ? 1.f : kSqrtTwo;
        const float* row = s.state + (t ? P::TensorOffset : P::VectorOffset);
        const int k = P::OutputGram1 + P::Gram1 * t + p;
        if constexpr (Folded) {
          desc[k] = deepmd_dpa4c::folded_gram<P::C1>(row, i, c, t,
                                                     __ldg(mp.gain + k));
        } else {
          emit(k, deepmd_dpa4c::gram_entry<P::C1>(row, i, c, t));
        }
        const float* y = probes.v[4 * t + c];
        const float dot =
            fmaf(probes.u[2][i], y[2],
                 fmaf(probes.u[0][i], y[0], probes.u[1][i] * y[1]));
        emit(P::OutputBis112 + P::K2 * p + t,
             scale * __fmul_rn(-kInvSqrtFive, dot));
      }
    }
    if (lane < 4) {
      const float scale = lane == 0 || lane == 3 ? 1.f : kSqrtThree;
      emit(P::OutputBis222 + lane,
           scale * kBis222Scale *
               cubic_trace(probes.tensor[lane >> 1], probes.tensor[lane & 1]));
    }
    dp_gpu::sync_group(mask);
  }

  template <bool Check>
  __device__ __forceinline__ bool backward(float* gradient, float seed) {
    auto grad = [&](int k) {
      return Folded ? desc[k] : desc[k] * __ldg(mp.gain + k);
    };
    const int i = lane & 3, t = lane >> 2;

    // One lane per (tensor, vector) pair. Fold half the off-diagonal
    // coefficient into G. With V = TU and Z = UG + VD, dU = 2TZ and
    // dT = STF((Z + VD)U^T), before adding the cubic traces.
    float z[3] = {};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float g = -kInvSqrtFive * (i == j ? 1.f : kInvSqrtTwo) *
                grad(P::OutputBis112 + P::K2 * gram_index(i, j) + t);
#pragma unroll
      for (int d = 0; d < 3; ++d) {
        z[d] = fmaf(g, probes.u[d][j], z[d]);
      }
    }
    Matrix3 outer;
    float du[3], dt[5];
#pragma unroll
    for (int d = 0; d < 3; ++d) {
      float q = probes.v[lane][d] * grad(P::OutputQuartic + lane);
      z[d] += q;
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        outer.value[d][j] = (z[d] + q) * probes.u[j][i];
      }
    }
    project_vector(probes.tensor[t], z, du);
    matrix_gradient_to_packed(outer, dt);
#pragma unroll
    for (int d = 0; d < 3; ++d) {
      du[d] += dp_gpu::group_shfl_xor(mask, du[d], 4);
      if (!t) {
        s.du[d][i] = 2.f * du[d];
      }
    }
#pragma unroll
    for (int d = 0; d < 5; ++d) {
      dt[d] += dp_gpu::group_shfl_xor(mask, dt[d], 1);
      dt[d] += dp_gpu::group_shfl_xor(mask, dt[d], 2);
    }

    // In the cubic pullback only the traceless projection is observable.
    // In each four-lane group, lanes 0..2 form one diagonal and the
    // opposite off-diagonal component of the associated quadratic form.
    const int k = i % 3, j = (k + 1) % 3, h = (k + 2) % 3;
    const float ga =
        kBis222Scale * (t ? kSqrtThree : 3.f) * grad(P::OutputBis222 + t);
    const float gab = kBis222Scale * kSqrtThree * grad(P::OutputBis222 + 1 + t);
    const float gb =
        kBis222Scale * (t ? 3.f : kSqrtThree) * grad(P::OutputBis222 + 2 + t);
    auto bilinear = [&](int row, int col, int a, int b) {
      const auto& x = probes.tensor[0].value;
      const auto& y = probes.tensor[1].value;
      float u = fmaf(ga, x[row][col], gab * y[row][col]);
      float v = fmaf(gab, x[row][col], gb * y[row][col]);
      return fmaf(u, x[a][b], v * y[a][b]);
    };
    float diag = bilinear(k, k, k, k) - bilinear(j, h, j, h);
    float off = bilinear(h, k, k, j) - bilinear(k, k, j, h);
    float yy = dp_gpu::group_shfl_xor(mask, diag, 1);
    float zz = dp_gpu::group_shfl_xor(mask, diag, 2);
    float xz = dp_gpu::group_shfl_xor(mask, off, 1);
    float xy = dp_gpu::group_shfl_xor(mask, off, 2);
    if (!i) {
      s.dt[0][t] = dt[0] + kSqrtTwo * xy;
      s.dt[1][t] = dt[1] + kSqrtTwo * off;
      s.dt[2][t] = dt[2] + kInvSqrtSix * (-diag - yy + 2.f * zz);
      s.dt[3][t] = dt[3] + kSqrtTwo * xz;
      s.dt[4][t] = dt[4] + kInvSqrtTwo * (diag - yy);
    }
    dp_gpu::sync_group(mask);
    bool finite = true;
    // Projection scratch is dead after the pullback. Share it across the
    // eight lanes when the edge scan consumes the transposed row.
    auto emit = [&](int c, float v) {
      const float scaled = seed == 0.f ? 0.f : v * seed;
      s.adjoint[c] = scaled;
      if constexpr (Check) {
        finite &= isfinite(v) && isfinite(scaled);
      }
    };

    // Each lane holds one row of the 3x4 vector or 5x4 tensor matrix.
    // Propagate the packed Gram and probe cotangents in the same basis.
    const bool tensor = lane >= 3;
    const float* input =
        (Folded ? state : s.state) + P::VectorOffset + P::C1 * lane;
    const float* probe = probes_for(tensor);
    const float* g = tensor ? s.dt[lane - 3] : s.du[lane];
    const int start = tensor ? P::OutputGram2 : P::OutputGram1;
    const float sn = state[P::MomentWidth], an = state[P::MomentWidth + 1];
    float values[4] = {};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float a =
            (c == p ? 2.f : kSqrtTwo) * grad(start + gram_index(c, p));
        values[c] = fmaf(a, input[p], values[c]);
      }
    }
    if (probe) {
      // All columns use the same number of projection coordinates.
      const int stride = tensor && Folded ? 2 : 4;
#pragma unroll
      for (int p = 0; p < 4; p += 2) {
        if (!tensor || p == 0) {
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const auto* w = probe + c * stride + p;
            values[c] =
                fmaf(__ldg(w + 1), g[p + 1], fmaf(__ldg(w), g[p], values[c]));
          }
        }
      }
    } else {
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        values[c] += g[c];
      }
    }
    // The cotangent of the angular divisor uses the inner product of
    // the normalized moments with their cotangents, both live here.
    float ad = 0.f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      ad = fmaf(values[c], input[c], ad);
      float dx = values[c];
      if constexpr (!Folded) {
        dx = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          dx = fmaf(values[j], __ldg(alignment(tensor) + 4 * c + j), dx);
        }
      }
      emit(P::VectorOffset + P::C1 * lane + c, dx * an);
    }
    float sd = 0.f;
#pragma unroll
    for (int k = lane; k < P::C0; k += P::NodeWidth) {
      const float ds = grad(k);
      emit(k, ds * sn);
      sd += ds * state[k];
    }
#pragma unroll
    for (int shift = 4; shift; shift /= 2) {
      sd += dp_gpu::group_shfl_xor(mask, sd, shift);
      ad += dp_gpu::group_shfl_xor(mask, ad, shift);
    }
    if (lane == 0) {
      auto divisor = [&](int k) {
        return Folded ? grad(k) * __ldg(mp.output_inv_std + k) : grad(k);
      };
      emit(P::MomentWidth, 0.5f * sn * (divisor(P::OutputDivisor) - sd * sn));
      emit(P::MomentWidth + 1,
           0.5f * an * (divisor(P::OutputDivisor + 1) - ad * an));
    }
    dp_gpu::sync_group(mask);
    if (mp.paired_adjoint) {
      if (lane < 4) {
        deepmd_dpa4c::store_paired(
            reinterpret_cast<float4*>(mp.paired_adjoint) +
                atom * (P::StateStride / 4),
            lane, s.adjoint, s.adjoint[P::MomentWidth],
            s.adjoint[P::MomentWidth + 1]);
      }
    } else {
#pragma unroll
      for (int base = 0; base < P::MomentWidth; base += P::NodeWidth) {
        const int k = base + lane;
        gradient[atom * P::StateStride + k] = s.adjoint[k];
      }
      if (lane < 2) {
        gradient[atom * P::StateStride + P::MomentWidth + lane] =
            s.adjoint[P::MomentWidth + lane];
      }
    }
    dp_gpu::sync_group(mask);
    return finite;
  }
};
}  // namespace dpa4c_fs
